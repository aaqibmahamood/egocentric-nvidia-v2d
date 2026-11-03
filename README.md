# v2d-2026-track3

Egocentric video to a floating Sharpa Wave hand policy, for Track 3 of the NVIDIA Video to Data
Challenge 2026.

Each scored episode is reconstructed into object meshes and a hand reference motion, one
FlashSAC policy is trained per episode in FlashCHORD, and the policy is rolled out with the
challenge's pinned evaluator. NVIDIA's `video_to_data` pipeline is used unmodified at a pinned
commit. [docs/method.md](docs/method.md) lists what this code changes and why.

## Requirements

- Linux, Python 3.11+, Docker with the NVIDIA Container Toolkit, Git LFS.
- Reconstruction: GPU with compute capability 8.0 to 9.0, driver 550+.
- Training and evaluation: driver 580+, about 8 GB of GPU memory.
- SAM 3D weights (gated on Hugging Face) and the MANO hand model, licensed separately.

## Setup

```
make fetch          # pinned pipeline, MV-SAM3D, submission kit (sha256 checked), dataset
make setup          # .venv with this package and the kit's requirements
make lint test

export HF_TOKEN=... ACCEPT_NVIDIA_MODEL_EULA=1 MANO_DIR=/path/to/mano
bash scripts/gpu/setup.sh     # once per GPU machine: images, weights, environments
bash scripts/gpu/smoke.sh     # reconstruction and training smoke tests
```

Pins are in the `Makefile`; paths in `config/paths.yaml`, overridden per machine in the
untracked `config/paths.local.yaml`. `KIT_SHA256` is the kit that packs and uploads the
submission; later kits on the challenge page add only container tools. Settings are documented
in [docs/configuration.md](docs/configuration.md).

## Reproduce the submission

```
v2d-prepare-episodes --split eval
v2d-build-tracker-image
v2d-run-reconstruction --split eval
v2d-estimate-scale --split eval
v2d-run-reconstruction --split eval        # re-track at the corrected scale
v2d-build-mesh-candidates --split eval
v2d-select-meshes --split eval
v2d-postprocess-bundles --split eval
v2d-ground-episodes --split eval
bash scripts/gpu/train_queue.sh config/runs_eval.txt
v2d-write-checkpoints --split eval
bash scripts/pack_submission.sh eval       # check, evaluate, collect meshes, pack, dry run
```

`scripts/pack_submission.sh` needs `COMMIT_URL` set to this repository's commit URL. The upload
is a separate step with the kit's `submit/v2d_submit.py`. Training takes about 3 hours per
episode on one GPU.

Other scripts: `scripts/gpu/sync.sh` copies the repo to a GPU machine and pulls outputs back;
`scripts/gpu/recipe_study.sh` runs the training-budget study on NVIDIA's sample reference.

## Results

| AUC | SP-SR | MP-SR | RPE (cm) | MPPE (cm) | CD-O (cm) |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Hidden test set, from the challenge leaderboard.

## Licence

Apache 2.0. Third-party code, models and data keep their own licences and are not
redistributed.
