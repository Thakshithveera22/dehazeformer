# Data and weights

These files are not stored in the repo because of size or because they belong to other authors. They stay in the folders below on your own machine (the folders are listed in `.gitignore`).

## Datasets

- O-HAZE: 45 outdoor hazy and haze free image pairs. Download from the official O-HAZE page.
- I-HAZE: 30 indoor hazy and haze free image pairs. Download from the official I-HAZE page.
- Put them in `dip_final_v2/data/ohaze` and `dip_final_v2/data/ihaze`.

## Pretrained weights

- Download the official DehazeFormer checkpoints from the upstream DehazeFormer project (arXiv 2204.03883).
- Put them in `dip_final_v2/ckpt/outdoor/`.
- The main experiments use the B model. The saved run log also lists the M, S and T models, which were used for the smaller comparisons.
- No model was trained for this project.

## Demo app

The demo reads its own folder layout (`O-HAZE/hazy`, `O-HAZE/GT` and the same for `I-HAZE`). See `demo/README.md`.
