"""Depth-triggered tracking recovery for the pipeline's FoundationPose tracker.

The pinned tracker re-registers only when the tracked mesh's mask IoU drops below a threshold.
A drifted or turned object often keeps a high IoU while its depth disagrees by several
centimetres, so the loss goes unnoticed. This module adds a second trigger: the median
|rendered - observed| depth inside the overlap, above the larger of a floor and a multiple of
the object's own residual over its first clean frames (a coarse mesh has a residual even when
the pose is right), with a cooldown between recoveries. On a trigger the fresh registration is
taken only if it fits the depth better than the tracked pose, within a tolerance resolved by
IoU. The decision is ``should_recover``, a plain function whose source is injected into the
tracker; ``patch_tracker`` rewrites the pinned method around it.
"""

from __future__ import annotations

import inspect
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class RecoveryParams:
    """Thresholds of the depth-triggered recovery (config/pipeline.yaml tracker_recovery)."""

    depth_floor_m: float
    baseline_frames: int
    baseline_factor: float
    cooldown_frames: int
    tie_tolerance_m: float
    min_depth_pixels: int


def should_recover(
    iou: float,
    residual_m: float,
    baseline: list[float],
    frames_since_recovery: int,
    iou_threshold: float,
    params: dict,
) -> bool:
    """Return whether this frame's tracked pose should be re-registered.

    ``baseline`` holds the object's residuals over its first clean frames (median used once it
    has five); ``params`` carries the RecoveryParams fields by name.
    """
    if frames_since_recovery < params["cooldown_frames"]:
        return False
    if iou < iou_threshold:
        return True
    reference = statistics.median(baseline) if len(baseline) >= 5 else 0.0
    return residual_m > max(params["depth_floor_m"], params["baseline_factor"] * reference)


ORIGINAL_BODY = """        pose = self.track_one(rgb, depth, intrinsics, iteration=iteration)
        iou = self._mask_iou(mask, intrinsics, pose)
        if iou < iou_thresh:
            logger.info(f"Tracking loss detected (IoU={iou:.3f} < {iou_thresh}) — re-registering")
            pose = self.register(rgb, depth, mask, intrinsics, iteration=recovery_iteration)
            return pose, True
        return pose, False
"""

PATCHED_BODY = """        pose = self.track_one(rgb, depth, intrinsics, iteration=iteration)
        iou, residual = self._v2d_mask_iou_and_depth(mask, depth, intrinsics, pose)
        state = self.__dict__.setdefault("_v2d_recovery", {"baseline": [], "frame": 0, "last": -10**6})
        state["frame"] += 1
        if len(state["baseline"]) < V2D_RECOVERY["baseline_frames"] and iou >= iou_thresh:
            state["baseline"].append(residual)
        since = state["frame"] - state["last"]
        if not should_recover(iou, residual, state["baseline"], since, iou_thresh, V2D_RECOVERY):
            return pose, False
        state["last"] = state["frame"]
        fresh = self.register(rgb, depth, mask, intrinsics, iteration=recovery_iteration)
        f_iou, f_residual = self._v2d_mask_iou_and_depth(mask, depth, intrinsics, fresh)
        tie = abs(f_residual - residual) <= V2D_RECOVERY["tie_tolerance_m"]
        better = f_iou > iou if tie else f_residual < residual
        logger.info(
            f"recovery: tracked IoU {iou:.2f} dz {residual:.3f}, registered IoU {f_iou:.2f} "
            f"dz {f_residual:.3f} -> {'registered' if better else 'tracked'}"
        )
        if not better:
            return pose, False
        self.reset_to_pose(fresh)
        return fresh, True

    def _v2d_mask_iou_and_depth(self, mask, depth, intrinsics, pose):
        \"\"\"Render the mesh at ``pose``; return mask IoU and the median depth residual (m).\"\"\"
        K = intrinsics.to_matrix()
        pose_mat = torch.as_tensor(pose.to_matrix()[None], device="cuda", dtype=torch.float)
        with torch.no_grad():
            _, rendered_depth, _ = nvdiffrast_render(
                K, intrinsics.height, intrinsics.width, pose_mat, glctx=self._glctx,
                mesh_tensors=self._est.mesh_tensors, get_normal=False,
            )
        rendered = rendered_depth[0].cpu().numpy()
        drawn = rendered > 0.001
        observed = mask.mask.astype(bool)
        iou = float((observed & drawn).sum()) / (float((observed | drawn).sum()) + 1e-6)
        both = observed & drawn & (depth.depth > 0.001)
        if both.sum() < V2D_RECOVERY["min_depth_pixels"]:
            return iou, 0.0
        return iou, float(np.median(np.abs(rendered[both] - depth.depth[both])))
"""

ANCHOR = "logger = logging.getLogger(__name__)\n"


def patch_tracker(source: str, params: RecoveryParams) -> str:
    """Return the pinned tracker source with the depth-triggered recovery in place.

    Raises ValueError when the pinned method or the logger anchor is not found exactly once,
    so a changed pin fails at build time instead of silently keeping the old behaviour.
    """
    for text, name in ((ORIGINAL_BODY, "track_one_with_recovery body"), (ANCHOR, "logger")):
        if source.count(text) != 1:
            raise ValueError(f"pinned tracker: {name} not found exactly once; review the patch")
    header = (
        ANCHOR
        + f"V2D_RECOVERY = {params.__dict__!r}\n\n\n"
        + "import statistics\n\n\n"
        + inspect.getsource(should_recover)
    )
    return source.replace(ORIGINAL_BODY, PATCHED_BODY).replace(ANCHOR, header)
