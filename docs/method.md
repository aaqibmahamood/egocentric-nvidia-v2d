# Method

## Pipeline

```
1 calibrate     factory intrinsics, undistorted colour frames
2 depth         metric depth from the stereo pair; monocular depth fills holes
3 gravity       table plane from stereo depth
4 reconstruct   masks, hands, mesh, object poses, camera trajectory    [NVIDIA pipeline]
5 mesh          multi-view mesh candidates, kept on a clear silhouette gain
6 priors        clean-up of each object track
7 ground        robot reference and object URDFs, all objects in one scene
8 train         one FlashSAC policy per episode                        [FlashCHORD]
9 evaluate      one rollout of the selected checkpoint with the pinned evaluator
```

## Changes from the NVIDIA baseline

| Stage | Change | Reason |
| --- | --- | --- |
| 1 | factory intrinsics and distortion | the calibration is provided |
| 2 | stereo metric depth | monocular scale is 8 to 20 percent off on this data |
| 3 | RANSAC table plane for gravity | the table is the gravity reference |
| 4 | prompts, boxes and left/right picks per object; one camera trajectory per episode | identical objects, two-object scenes |
| 5 | MV-SAM3D on two six-view sets, three seeds; silhouette and depth judge | single-view meshes get proportions wrong |
| 6 | flip repair, rotation interpolated where tracking is lost, symmetric spin removed, still objects held still | tracker drift and jitter |
| 7 | 20 fps references, objects merged on one table, hands moved down to the object they lift and held on an object while carrying it, wooden objects weighted by volume, centre of mass at the mesh centroid | the evaluator steps once per frame; reconstructed hands hover above or drift off the objects they hold, which removes the contact the policy is rewarded for |
| 8 | settings below | one GPU, about 3 hours per episode |

## Training

FlashCHORD `sharpa_flash_sac` with these changes (`config/train.yaml`):

| Setting | Recipe | Here |
| --- | --- | --- |
| steps, worlds | 250M, 4096 | 80M, 512 |
| contact reward | contact wrench | force closure; contact penalties 0 |
| object keypoint reward width | 0.1 | 0.2 |
| object termination in training | 10 cm, 0.5 rad | 15 cm, 0.7 rad |
| contact friction | 1.0 | 1.5 |
| wrist kp / kd | 25 / 6 | 50 / 8.5 |
| resets at frame 0 | 0.1 | 0.3 |

A checkpoint is saved every 4.2M steps and evaluated once. The three best are evaluated three
more times and the lowest mean MPPE is selected. Its first rollout with the pinned evaluator is
the submission.

Wooden objects use 700 kg/m3 (37 to 166 g); other objects keep the generated 0.3 kg and inertia.

## Scope

- The NVIDIA pipeline, FlashCHORD and the submission kit are called at pinned versions, never
  modified.
- Public scans and motion capture are used only to measure stages on the public split, never
  for scored episodes.
- Per-episode settings are limited to `config/episodes.yaml`: prompts, boxes, detection picks
  and the reference frame.
