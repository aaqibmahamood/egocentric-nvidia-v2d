# Conventions

Every stage obeys these. A unit test owns each conversion; nothing converts inline.

## Units

Metres, radians, seconds. Field and key names carry units when not obvious: `depth_m`, `baseline_m`, `fps_hz`, `threshold_cm`.

## Frames

| Frame | Definition |
| --- | --- |
| camera | OpenCV: +X right, +Y down, +Z forward, origin at the optical centre of undistorted cam a |
| world | right-handed, +Z up after gravity alignment; x and y centred on the episode's mean object position; table at the configured height |
| object body | the frame of the submitted mesh file; the simulator, the tracker and the submission use the same mesh file |

Transforms are named `<to>_T_<from>` and stored as 4 by 4 float64 matrices, so `world_T_camera @ camera_T_object = world_T_object`.

## Quaternions

| Where | Order |
| --- | --- |
| public parquets `observation.objects[].pose` | `[x, y, z, qw, qx, qy, qz]`, w first |
| processed reference parquet, MuJoCo, Newton | w first |
| evaluator output `achieved_quaternion_xyzw`, submission, SciPy | x, y, z, w |

One module converts; tests round-trip both orders.

## Rates

- Videos and public parquets: 20.25 fps, one parquet row per video frame.
- Processed reference parquet: written at 20.0 fps; FlashCHORD `sim.fps` 20; `task.motion_speed` 1.0. One evaluator step is one video frame; `reference_frame = step + start_frame`.

## Object identity

Objects are matched by name, never by index or position. The scored roster and slot order come from the kit's `data/track_3_evaluation_objects.json`. Two public episodes list objects in reversed per-frame order.

## Visibility

Public poses are all zeros when `visible` is false. Filter on the flag, never on the pose value.

## Symmetry

`beige_cup`, `blue_cup`: free about the central axis. `white_pot_lid`: identity and half-turn about the lid normal. All others: none.
