# Configuration

Each file has one typed loader in `src/v2d_t3/config.py` or `src/v2d_t3/training/train_config.py` that rejects
unknown keys, missing keys and out-of-range values, naming the file and the key. No required
value has a silent default.

## `config/paths.yaml`

| Key | Type | Meaning |
| --- | --- | --- |
| `dataset_root` | path | local copy of `nvidia/video_to_data_challenge` `track_3/` |
| `pipeline_root` | path | checkout of `nvidia-isaac/video_to_data` at the pinned commit |
| `mv_sam3d_root` | path | checkout of MV-SAM3D at `MV_SAM3D_PIN` |
| `kit_root` | path | unpacked submission kit |
| `outputs_root` | path | stage outputs |

Relative paths resolve against the repo root. `config/paths.local.yaml` (ignored) overrides
any key on one machine.

## `config/rig.yaml`

The stereo pair and its baseline come from the factory calibration file, not from config.

| Key | Type | Meaning |
| --- | --- | --- |
| `colour_camera` | str | camera whose undistorted image every stage uses |
| `undistort_focal_scale` | float in [0.5, 1.2] | factory focal times this for the undistorted image |
| `depth_window_m` | [float, float] | stereo depth kept and used for scale, 0 < lo < hi <= 10 |
| `scale_smoothing_frames` | odd int | temporal median window of the per-frame scale |
| `min_scale_anchors` | int > 0 | pixels a frame needs to set its own scale |
| `sgbm` | map | `num_disparities` (multiple of 16), `block_size` (odd), `uniqueness_ratio`, `speckle_window`, `speckle_range`, `disp12_max_diff` |
| `table_gravity` | map | `every_n_frames`, `max_depth_m`, `min_points`, `sample_points`, `ransac_threshold_m`, `min_inlier_fraction` in (0, 1), `distance_tolerance_m`, `seed` |

## `config/pipeline.yaml`

| Key | Type | Meaning |
| --- | --- | --- |
| `seed` | int | seed passed to reconstruction and SAM 3D |
| `hand_tracking` | `hamer` or `hawor` | the pipeline's hand tracker |
| `interp_max_gap_frames` | int | longest hand dropout interpolated |
| `distinct_box_max_iou` | float in (0, 1) | overlap above which two detections are one object |
| `mesh_selection` | map | stage 5, below |
| `scale_estimation` | map | v2d-estimate-scale, below |
| `tracker_recovery` | map | v2d-build-tracker-image, below |
| `hand_lift` | map | `clearance_m` (float >= 0) kept between a hand's lowest robot task frame and the table top out of contact; `smooth_frames` (odd int) for the lift, which ramps to zero over `smooth_frames` around contact frames |
| `hand_align` | map | `trigger_gap_m` (float > 0) the fingertip-to-object gap above which a hand is moved vertically to its object; `move_m` (float > 0) travel within `smooth_frames` frames that counts an object as moving; `max_shift_m` (float > 0) largest vertical move; `smooth_frames` (odd int) ramp before and after the object moves; `nearest_tips` (int >= 1) fingertips averaged for the gap; `surface_samples` (int >= 100) mesh points per object; `grasp_frames` (int >= 1) moving frames that form the grasp window; `table_margin_m` (float >= 0) how far below the table top the aligned hand's lowest task frame may go |
| `hand_attach` | map | while an object moves (travel over `move_m` or turn over `move_deg` within `smooth_frames`), its carrier, the hand whose `nearest_tips` fingertips are within `good_gap_m` at motion onset (median over `grasp_frames`), keeps its last grasp within `good_gap_m`, moved rigidly with the object, wherever it drifts farther; it ramps back over `smooth_frames` after each held run, and its contact slots on the object are filled from its nearest labelled frame; `surface_samples` mesh points per object; object motion is unchanged |
| `table_top_m` | float > 0 | height the merged scene is raised to put the table top at, clear of the simulator's ground plane |
| `reconstruction_timeout_s` | int > 0 | bound on one object's reconstruction |
| `step_timeout_s` | int > 0 | bound on every other pipeline or container step; a timed-out step's own pipeline (`v2d_*`) containers are stopped |
| `retarget_smooth_reference` | bool | Savitzky-Golay smoothing of MANO joints before the Sharpa IK |
| `retarget_surface_project` | bool | IK targets inside the object pushed out onto its surface; off for metric bundles |
| `solid_density_kg_m3` | map object name -> float in [100, 8000] | objects of one solid material: v2d-ground-episodes sets the grounded URDF's mass to density x the volume of the simulation mesh's closed outward parts (an inverted inner shell is not a hollow; an open mesh is refused); inertia (diag 1e-3 kg m^2) stays the generator's and every object's centre of mass is set at its mesh centroid; unlisted objects keep the generator's 0.3 kg |

`mesh_selection`:

| Key | Type | Meaning |
| --- | --- | --- |
| `views` | int > 0 | frames per MV-SAM3D run |
| `view_sets` | int > 0 | interleaved frame sets per object |
| `seeds` | non-empty list of int | one MV-SAM3D run per seed and set |
| `min_area_ratio` | float in (0, 1] | usable frame: mask at least this share of the median mask |
| `depth_margin_px` | int >= 0 | pointmap kept this far around the mask |
| `judge_frame_step` | int > 0 | judge every Nth tracked frame |
| `judge_face_budget` | int > 0 | faces and vertices each mesh is simplified to, as the packer does |
| `judge_placements` | int > 0 | alignment seeds per candidate; its scores are their mean, and a chosen candidate is written with its best-IoU placement |
| `judge_depth_gate_cm` | float >= 0 | drop candidates whose depth residual exceeds the best candidate's by more |
| `judge_min_iou_gain` | float >= 0 | silhouette IoU gain over the tracked mesh needed to replace it |

`tracker_recovery` (baked into the tracker image by v2d-build-tracker-image):

| Key | Type | Meaning |
| --- | --- | --- |
| `depth_floor_m` | float > 0 | re-register when the median depth residual exceeds this... |
| `baseline_frames`, `baseline_factor` | int > 0, float > 0 | ...or this factor times the object's median residual over its first clean frames, whichever is larger |
| `cooldown_frames` | int >= 0 | frames after a recovery before the next may fire |
| `tie_tolerance_m` | float > 0 | residuals this close are compared by mask IoU instead |
| `min_depth_pixels` | int > 0 | fewer overlapping depth pixels give no residual |

`scale_estimation` (v2d-estimate-scale):

| Key | Type | Meaning |
| --- | --- | --- |
| `frames` | int > 0 | clear frames searched per object |
| `min_area_ratio` | float in (0, 1] | clear frame: mask at least this share of the median mask |
| `hand_margin_px` | int >= 0 | clear frame: no hand mask within this many pixels |
| `oversize_ratio` | float >= 1 | re-size when the mesh's long axis exceeds this times the stereo-depth long axis... |
| `sink_trigger_m` | float > 0 | ...or when its frame-0 bottom lies more than this below the table in frame-0 stereo depth |
| `min_change` | float >= 0 | apply the new size only when it moves the old by this fraction |
| `search_lo`, `search_hi` | float, 0 < lo < hi | size search range relative to the generated mesh |
| `search_samples`, `search_levels` | int > 0 | size search grid and refinement levels |

## `config/priors.yaml`

| Key | Type | Meaning |
| --- | --- | --- |
| `flip_rate_deg_per_frame` | float > 0 | rotation rate above which a frame is a flip |
| `final_rotation_rate_deg_per_frame` | float > 0 | last stage-6 pass on `result_final`: frames turning faster than this (since the last kept frame) get rotations slerped from the frames around them, positions kept |
| `wrist_max_jump_m` | float > 0 | wrist travel per frame above which the hand frame is interpolated; a wrist turning faster than `flip_rate_deg_per_frame` is interpolated too |
| `hand_lowpass.hz`, `hand_lowpass.order` | float > 0, below half of `video_fps_hz`; int > 0 | zero-phase Butterworth low-pass of the wrist track and finger poses |
| `video_fps_hz` | float > 0 | video frame rate; one bundle frame per video frame |
| `hold_early_frames` | int > 0 | frames whose mean pose is the rest pose |
| `release_move_m`, `release_move_deg` | float > 0 | departure from the rest pose that counts as motion |
| `release_run_frames` | int > 0 | consecutive moving frames that end the rest-hold |
| `static_hand_clearance_m` | float > 0 | a static object's pose comes from frames with no wrist this near |
| `static_min_frames` | int > 0 | fewer clear frames than this: use every frame |
| `static_objects` | list of object names | held at their mean pose clear of the wrists for the whole episode |
| `track_min_iou` | float in (0, 1) | a frame whose tracked mesh silhouette overlaps the object mask (hand pixels left out) less than this has lost the object; its rotation is slerped from the frames around it |
| `symmetric_objects` | list of object names | solids of revolution; spin about the mesh's own symmetry axis is removed from the track |
| `base_completion.min_float_m` | float > 0 | an object whose frame-0 mesh bottom floats more than this above the frame-0 stereo table is missing its base... |
| `base_completion.max_stretch` | float in (0, 1] | ...and its mesh is stretched down to the table along world up, anchored at its top, unless that is more than this share of its height |
| `base_completion.stack_tolerance_m` | float > 0 | an object whose bottom is within this of another object's top, footprints overlapping, stands on it and is left as it is |

## `config/episodes.yaml`

`prompts` maps object names to detection prompts; `defaults` sets `reference_frame` and
`rest_hold`. Each entry of `episodes`:

| Key | Type | Meaning |
| --- | --- | --- |
| `episode_index` | int | dataset index, unique |
| `split` | `public` or `eval` | |
| `objects` | list of names | in roster slot order |
| `reference_frame` | int, optional | overrides the default |
| `rest_hold` | bool, optional | false when an object moves before any hand contact |
| `prompt_overrides` | map, optional | object name to prompt |
| `boxes` | map, optional | object name to `[x0, y0, x1, y1]` in the reference frame |
| `pick` | map, optional | object name to `left` or `right` among same-prompt detections |
| `notes` | str, optional | what was checked on the frame sheet |

## `config/train.yaml`

FlashCHORD overrides on `experiment=sharpa_flash_sac`; the curriculum boundaries are the
recipe's, scaled to the budget.

| Key | Type | Meaning |
| --- | --- | --- |
| `world_count` | int | parallel simulated worlds |
| `total_environment_steps` | int, multiple of `world_count` | training budget |
| `replay_capacity_per_world`, `replay_minimum_per_world` | int | replay buffer per world |
| `save_interval_environment_steps` | int | checkpoint spacing |
| `njmax`, `nconmax` | int | solver contact limits |
| `motion_speed` | float | reference playback speed; 1.0 is one evaluator step per frame |
| `seed` | int | reset seed |
| `contact.reward` | `force_closure` or `contact_wrench_support` | contact term |
| `contact.reward_weight` | float | its weight |
| `contact.missed_weight`, `contact.unintended_weight` | float <= 0 | contact penalties, set in every curriculum stage |
| `tracking.object_keypoints_var` | float > 0 | width of the object keypoint reward |
| `tracking.object_position_m`, `.object_orientation_rad`, `.wrist_position_m` | float > 0 | training cut-offs; the evaluator disables them |
| `tracking.termination_weight` | float <= 0 | penalty for a cut-off, set in every curriculum stage |
| `tracking.contact_friction` | float > 0 | contact friction of the scene, kept by the evaluator through the checkpoint config |
| `tracking.wrist_kp`, `tracking.wrist_kd` | float > 0 | wrist position gains; rotation gains and the 45 N limit stay the recipe's |
| `tracking.first_frame_reset_probability` | float in (0, 1] | share of resets at frame 0 once assistance is low, before the last stage |
| `selection.top_k`, `selection.repeats` | int >= 1, int >= 0 | the best `top_k` checkpoints by one evaluation are evaluated `repeats` more times; the lowest mean MPPE is kept |
| `retry.mppe_cm` | float | retrain once when the best mean MPPE is above this |
| `retry.budget_factor` | int | budget multiplier of the retry |
| `train_timeout_s`, `evaluate_timeout_s` | int > 0 | bounds enforced inside the container |

## `config/runs_eval.txt`

One `<episode> <run name>` per line, one line per scored episode. `scripts/gpu/train_queue.sh`
trains each run into `runs/study/<run name>` under FlashCHORD; `v2d-write-checkpoints` maps each
episode to its run's lowest mean-MPPE checkpoint. Read by `v2d_t3.cli.write_checkpoints`, which
rejects malformed lines, unknown or repeated episodes and missing ones.
