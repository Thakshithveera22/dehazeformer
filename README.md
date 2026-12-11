# Single-Image Dehazing with DehazeFormer

Individual final project for Digital Image Processing (Fall 2026) by Veera Neerukonda.

The project builds on the official pretrained DehazeFormer models and tests simple image processing stages around them on real hazy photos from O-HAZE (45 outdoor pairs) and I-HAZE (30 indoor pairs). The stages tested are white balance, contrast stretching and an adaptive CLAHE-on-lightness step. Results are compared with the ground truth photos.

No model was trained for this project. The DehazeFormer weights are the released pretrained checkpoints.

## Main results (O-HAZE, 45 outdoor pairs)

Numbers come from `dip_final_v2/results/story_check.md`. Each is the PSNR change in dB, with a 95% confidence interval.

| Comparison | PSNR change | Images improved |
|---|---|---|
| DehazeFormer + proposed stage vs DehazeFormer | +0.362 (+0.254 to +0.472) | 40 of 45 |
| White balance + DehazeFormer vs DehazeFormer | +1.305 | 43 of 45 |
| White balance + DehazeFormer + proposed stage vs white balance + DehazeFormer | +0.476 | 42 of 45 |

The adaptive setting did not clearly beat the best fixed setting held out from the data (+0.032 dB, interval from -0.048 to +0.136).

More tables, figures and image galleries are in `dip_final_v2/results/`.

## Pipeline

1. Input hazy photo
2. White balance
3. DehazeFormer-B (pretrained, outdoor weights)
4. Adaptive lightness (contrast) stage
5. Final image, compared with the ground truth photo

## Metrics

- PSNR: higher means the result is closer to the ground truth.
- SSIM: higher means structure and texture are closer to the ground truth.
- CIEDE2000: lower means the colors are closer to the ground truth.

## Repo layout

| Path | Contents |
|---|---|
| `docs/` | Project report (`DIP_Project_Report.pdf`, includes the AI use statement), a version with more figures, and project notes |
| `slides/` | Presentation decks. Earlier versions are in `slides/drafts/` |
| `demo/` | Flask demo app that shows every pipeline step. `demo/colab/` has a Colab version |
| `dip_final_v2/results/` | Tables, figures, galleries, run log (`stage_log.md`) and claim checks (`story_check.md`) |
| `dip_final_v2/DehazeFormer_repo/` | Upstream DehazeFormer code used to run the pretrained models |
| `DATA.md` | Where to get the datasets and weights, and where to put them |
| `REFERENCES.md` | Papers and datasets used |
| `requirements.txt` | Python packages |

## Run the demo

    pip install -r requirements.txt
    cd demo
    python app.py

Then open http://127.0.0.1:5000 in a browser. The demo needs the weights and the dataset, and its folder locations are set with environment variables. See `demo/README.md` and `DATA.md`.

## Not in this repo

The datasets, pretrained weights, render cache and large archives are too big for GitHub. `DATA.md` explains how to get them.

## AI use

AI tools helped with coding and with drafting the report text and slides. The full AI use statement is in the project report (Section 17).

## Credits and license

- DehazeFormer: Song et al., "Vision Transformers for Single Image Dehazing" (arXiv 2204.03883). The code in `dip_final_v2/DehazeFormer_repo/` is from the upstream project and keeps its own license.
- The O-HAZE and I-HAZE datasets belong to their original authors.
- Original code and text in this repo are under the MIT license (see `LICENSE`).
