# egocentric-nvidia-v2d

Egocentric stereo video to a dexterous hand policy in simulation. Solo entry to Track 3 of the
[NVIDIA Video to Data (V2D) Challenge 2026](https://nvidia-isaac.github.io/video_to_data/v2d_challenge/).

<p align="center">
  <img src="docs/media/hero.gif" width="100%">
</p>
<p align="center"><sub>Left: the input video. Right: the trained policy in simulation, episode 28.</sub></p>

## Results

Hidden test set, as shown on the challenge leaderboard [1, 5].

| Team | Rank | ADD-AUC ↑ | SP-SR ↑ | MP-SR ↑ | RPE (cm) ↓ | MPPE (cm) ↓ | CD-O (cm) ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DexterousProcrastinator (Aaqib Mahamood) | 26 of 50 | 0.463 | 0.35 | 0.00 | 9.09 | 8.50 | 0.40 |

The winning entry reached an MPPE of 0.60 cm. Each metric has its own Kaggle leaderboard, listed
under [References](#references).

Against our own reconstructed motion, 10 of the 20 scored episodes stay within 6 cm. Most of the
gap to the top is reconstruction error. The policies for episodes 6, 28 and 35 pass the
multi-object test against our reconstruction but score zero against the hidden ground truth.

## Approach

<p align="center">
  <img src="docs/media/stage1_video.gif" width="49%">
  <img src="docs/media/stage2_masks.gif" width="49%">
  <br><sub>Left: input video. Right: object masks.</sub>
</p>

<p align="center">
  <img src="docs/media/stage3_hands.gif" width="49%">
  <img src="docs/media/stage4_meshes.gif" width="49%">
  <br><sub>Left: hand reconstruction. Right: object meshes.</sub>
</p>

<p align="center">
  <img src="docs/media/stage5_reference.gif" width="49%">
  <img src="docs/media/stage6_policy.gif" width="49%">
  <br><sub>Left: hand reference. Right: policy in simulation.</sub>
</p>

| Stage | What it does | Built on |
| --- | --- | --- |
| Depth | Metric depth from the stereo pair and a table plane for gravity | OpenCV SGBM, factory calibration |
| Reconstruction | Object masks, hand poses, object poses and the camera path | NVIDIA `video_to_data` [3]: Grounding DINO, SAM 2, HaMeR, FoundationPose, DROID-SLAM [7-11] |
| Meshes | Multi-view mesh candidates, kept only when the silhouette fit improves | SAM 3D Objects, MV-SAM3D [12] |
| Track clean-up | Pose flips repaired, tracking gaps filled, spin of symmetric objects removed | this repo |
| Grounding | Hand reference at 20 fps, hands held on carried objects, object mass and centre of mass | this repo |
| Training | One policy per episode, 80M steps, 512 parallel worlds | FlashCHORD, FlashSAC |
| Evaluation | One rollout of the selected checkpoint | official evaluator |

Each change to the NVIDIA baseline and the reason for it is in [docs/method.md](docs/method.md).
The two-page report is [docs/report.pdf](docs/report.pdf).

## Best episodes

The input video beside the policy. The number is the mean object error of the scored rollout
against our own reconstructed motion. The videos are new rollouts of the same policies.

<p align="center">
  <img src="docs/media/ep35.gif" width="100%">
  <br><sub>Episode 35, wooden spoon, 2.6 cm</sub>
</p>

<p align="center">
  <img src="docs/media/ep06.gif" width="100%">
  <br><sub>Episode 6, pot and spoon, 3.3 cm</sub>
</p>

<p align="center">
  <img src="docs/media/ep03.gif" width="100%">
  <br><sub>Episode 3, pot and spoon, 3.5 cm</sub>
</p>

<p align="center">
  <img src="docs/media/ep15.gif" width="100%">
  <br><sub>Episode 15, dish rack and spoon, 3.6 cm</sub>
</p>

<p align="center">
  <img src="docs/media/ep10.gif" width="100%">
  <br><sub>Episode 10, two cups, 4.7 cm</sub>
</p>

<p align="center">
  <img src="docs/media/ep38.gif" width="100%">
  <br><sub>Episode 38, dust pan, 5.5 cm</sub>
</p>

## Reconstructed meshes

Built from the video alone, without scans, and shown as they stand on the table in the first frame.

<p align="center">
  <img src="docs/media/mesh_ep28.gif" width="49%">
  <img src="docs/media/mesh_ep10.gif" width="49%">
  <br><sub>Left: dish rack and pot. Right: two cups.</sub>
</p>

<p align="center">
  <img src="docs/media/mesh_ep19.gif" width="49%">
  <img src="docs/media/mesh_ep03.gif" width="49%">
  <br><sub>Left: dust pan and sweeper. Right: pot and spoon.</sub>
</p>

<p align="center">
  <img src="docs/media/mesh_ep25.gif" width="49%">
  <img src="docs/media/mesh_ep01.gif" width="49%">
  <br><sub>Left: wooden pieces. Right: pot and lid.</sub>
</p>

## Lessons

- **Stereo depth sets the scale.** Monocular depth was 8 to 20 percent off in scale on this data.
- **Contact decides whether a carry succeeds.** Reconstructed hands hover above the objects they
  carry, so the policy never gets the contact it is rewarded for. Holding the hand on the
  carried object cut the error on episode 32 from 9.7 cm to 3.6 cm.
- **Thin objects need a longer training run.** On episode 32 (cup and spoon), 80M steps cut the
  error from 9.8 cm at 40M to 6.9 cm.
- **The start pose matters.** Episodes 19 and 30 fail because the hand starts in an unstable pose.
- **Reconstruction sets the ceiling.** No training change brought the weakest episodes under 6 cm.

## Layout

| Path | Contents |
| --- | --- |
| `src/v2d_t3/depth/` | Stereo calibration, metric depth and fusion with monocular depth |
| `src/v2d_t3/reconstruction/` | Pipeline inputs, tracker recovery, object scale and track clean-up |
| `src/v2d_t3/meshes/` | Mesh candidates, the silhouette judge and table support |
| `src/v2d_t3/grounding/` | Multi-object reference, hand alignment and attachment, object physics |
| `src/v2d_t3/training/` | FlashCHORD training client and training settings |
| `src/v2d_t3/scoring/` | Local proxy scorer and the submission kit adapter |
| `src/v2d_t3/cli/` | One module per `v2d-*` command |
| `config/` | All settings, one typed file per concern |
| `scripts/` | GPU machine setup, training queue and submission packing |
| `tests/` | Unit tests at the same paths as `src/`, and repository checks |

## Run it

Requirements: Linux, Docker with the NVIDIA Container Toolkit, a GPU with compute capability 8.0
to 9.0 for reconstruction, driver 580 or newer for training, the gated SAM 3D weights and the
MANO hand model.

```bash
make fetch          # pinned pipeline, MV-SAM3D, submission kit, dataset
make setup          # virtual environment
make lint test

export HF_TOKEN=... ACCEPT_NVIDIA_MODEL_EULA=1 MANO_DIR=/path/to/mano
make gpu-setup      # images, weights and environments, once per machine
make smoke          # reconstruction and training smoke tests
```

Reproduce the submission:

```bash
make reproduce COMMIT_URL=<this repository's commit URL>
```

`make reproduce` runs `make reconstruct`, `make train` and `make submission` in order, each on
the split given by `SPLIT` (default `eval`). Every step is a `v2d-*` command, listed by
`make help`.

Training takes about 3 hours per episode on one GPU. Settings are documented in
[docs/configuration.md](docs/configuration.md).

Other scripts: `scripts/gpu/sync.sh` copies the repository to a GPU machine and pulls outputs
back, and `scripts/gpu/recipe_study.sh` runs the training-budget study on NVIDIA's sample reference.

## References

**Challenge**

1. [Video to Data (V2D) Challenge 2026](https://nvidia-isaac.github.io/video_to_data/v2d_challenge/), NVIDIA
2. [V2D Challenge dataset](https://huggingface.co/datasets/nvidia/video_to_data_challenge), NVIDIA, Hugging Face
3. [video_to_data baseline pipeline](https://github.com/nvidia-isaac/video_to_data), NVIDIA
4. [V2D Challenge winners](https://nvidia-isaac.github.io/video_to_data/v2d_challenge/#winners), NVIDIA

**Submission**

5. Kaggle Track 3 leaderboards, team DexterousProcrastinator:
   [ADD-AUC](https://www.kaggle.com/competitions/v2d-challenge-track3-auc/leaderboard),
   [SP-SR](https://www.kaggle.com/competitions/v2d-challenge-track3-sp-sr/leaderboard),
   [MP-SR](https://www.kaggle.com/competitions/v2d-challenge-track3-mp-sr/leaderboard),
   [RPE](https://www.kaggle.com/competitions/v2d-challenge-track3-rpe/leaderboard),
   [MPPE](https://www.kaggle.com/competitions/v2d-challenge-track3-mppe/leaderboard),
   [CD-O](https://www.kaggle.com/competitions/v2d-challenge-track3-cd-o/leaderboard)
6. [Technical report](docs/report.pdf)

**Models and tools**

7. [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
8. [SAM 2](https://github.com/facebookresearch/sam2)
9. [HaMeR](https://github.com/geopavlakos/hamer)
10. [FoundationPose](https://github.com/NVlabs/FoundationPose)
11. [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM)
12. [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) and [MV-SAM3D](https://github.com/devinli123/MV-SAM3D)

The [MANO hand model](https://mano.is.tue.mpg.de/) is licensed separately.

## Next

This challenge was a first pass at learning dexterous robot policies from egocentric human video.
The next version, `egocentric2policy-v2` (not public yet), builds on these lessons with a more
robust pipeline, more datasets and new approaches, for simulation and real robots. The first
datasets beyond V2D:

1. [HOT3D: Hand and Object Tracking in 3D from Egocentric Multi-View Videos](https://arxiv.org/abs/2411.19167)
2. [ARCTIC: A Dataset for Dexterous Bimanual Hand-Object Manipulation](https://arxiv.org/abs/2204.13662)
3. [DexYCB: A Benchmark for Capturing Hand Grasping of Objects](https://arxiv.org/abs/2104.04631)
4. [OakInk2: A Dataset of Bimanual Hands-Object Manipulation in Complex Task Completion](https://arxiv.org/abs/2403.19417)
5. [TACO: Benchmarking Generalizable Bimanual Tool-ACtion-Object Understanding](https://arxiv.org/abs/2401.08399)
6. [GigaHands: A Massive Annotated Dataset of Bimanual Hand Activities](https://arxiv.org/abs/2412.04244)
7. [EgoDex: Learning Dexterous Manipulation from Large-Scale Egocentric Video](https://arxiv.org/abs/2505.11709)

## Licence

Apache 2.0. Third-party code, models and data keep their own licences and are not redistributed.
