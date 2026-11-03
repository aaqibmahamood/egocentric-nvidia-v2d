"""Retarget options, the loader-to-retarget mesh path mapping and the object grounding folder."""

from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import trimesh

from v2d_t3.cli import ground_episodes
from v2d_t3.cli.ground_episodes import (
    LOADER_MOTION_DATA,
    MESH_PATHS,
    Grounding,
    ground_object,
    map_mesh_paths,
    retarget_flags,
)
from v2d_t3.config import CONFIG_DIR, ConfigError, load_paths, load_pipeline_config


def test_repo_config_smooths_without_surface_projection():
    """The shipped config smooths the MANO joints and leaves the metric hands unprojected."""
    assert retarget_flags(load_pipeline_config()) == ("--smooth_reference",)


def test_options_off_pass_no_flags():
    """An option switched off adds nothing to the retarget command."""
    cfg = replace(
        load_pipeline_config(), retarget_smooth_reference=False, retarget_surface_project=False
    )
    assert not retarget_flags(cfg)


def test_non_boolean_option_rejected(tmp_path):
    """A quoted "false" would read as true, so the loader refuses anything but a boolean."""
    text = (CONFIG_DIR / "pipeline.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "pipeline.yaml"
    bad.write_text(
        text.replace("retarget_surface_project: false", 'retarget_surface_project: "false"'),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="retarget_"):
        load_pipeline_config(bad)


def test_loader_mesh_paths_mapped_to_the_retarget_container(tmp_path):
    """The loader's /data mesh path becomes the run folder's path inside the retarget container."""
    folder = tmp_path / "sequence_id=ep000041_white_pot/robot_name=sharpa_wave"
    folder.mkdir(parents=True)
    table = pa.table({MESH_PATHS: [[f"{LOADER_MOTION_DATA}/ego_recon/processed/x.obj"]]})
    pq.write_table(table, folder / "a.parquet")
    run_c = "/workspace/e2e/public/episode_000041/white_pot"
    assert map_mesh_paths(tmp_path, run_c) == 1
    rows = pq.read_table(folder / "a.parquet").column(MESH_PATHS).to_pylist()
    assert rows == [[f"{run_c}/human_motion_data/ego_recon/processed/x.obj"]]


URDF = """<robot><link name="object"><inertial>
<origin xyz="0 0 0" rpy="0 0 0"/>
<mass value="0.3"/></inertial></link></robot>"""


def test_regrounding_starts_from_an_empty_folder(tmp_path, monkeypatch) -> None:
    """A mesh asset left by an earlier grounding is gone before the loader runs again."""
    paths = replace(load_paths(), outputs_root=tmp_path)
    final = paths.recon_episode("eval", 3) / "white_pot" / "result_final"
    final.mkdir(parents=True)
    (final / "result.npz").write_bytes(b"")
    run_dir = tmp_path / "ground/eval/episode_000003/white_pot"
    stale = run_dir / "human_motion_data/ego_recon/processed/ep000003_white_pot.obj"
    stale.parent.mkdir(parents=True)
    stale.write_text("old mesh", encoding="utf-8")
    seen = {}

    def fake_loader(_grounding, run, sequence):
        seen["stale_present"] = stale.exists()
        processed = run / "human_motion_data/ego_recon/processed"
        shell = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
        shell.apply_translation((0.0, 0.0, 0.05))
        shell.export(processed / f"{sequence}_visual.stl")
        (processed / f"{sequence}_rigid.urdf").write_text(URDF, encoding="utf-8")
        partition = processed / f"sequence_id={sequence}"
        (partition / "robot_name=sharpa_wave").mkdir(parents=True)
        (partition / "robot_name=sharpa_wave" / "x.parquet").write_bytes(b"")

    monkeypatch.setattr(ground_episodes, "load_on_host", fake_loader)
    monkeypatch.setattr(ground_episodes, "map_mesh_paths", lambda *args: None)
    monkeypatch.setattr(ground_episodes, "retarget_in_container", lambda *args: None)
    grounding = Grounding(paths, tmp_path, "latest", "0", 60, (), {})
    ground_object(grounding, "eval", 3, "white_pot")
    assert seen["stale_present"] is False
    urdf = (
        run_dir / "human_motion_data/ego_recon/processed/ep000003_white_pot_rigid.urdf"
    ).read_text()
    assert '<origin xyz="0.000000 0.000000 0.050000"' in urdf
