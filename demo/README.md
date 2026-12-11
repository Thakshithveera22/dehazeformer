# Haze Removal Demo (simple website)

Pick a hazy photo and see every step of the pipeline, then the final image next to the ground truth.

Steps shown, in order: input, white balance, DehazeFormer-B, haze left map, brightness before and after the contrast boost, final result, ground truth, and a score table (PSNR, SSIM, CIEDE2000).

## Run it (Windows, from the demo folder)

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.

## What it needs

Three locations, each set with an environment variable (the defaults in `pipeline.py` point at the original project layout, so set all three):

| Variable | What to point it at |
|---|---|
| `DF_CODE_DIR` | The DehazeFormer code folder, `dip_final_v2/DehazeFormer_repo` in this repo |
| `DF_CKPT` | The official outdoor weights file `dehazeformer-b.pth` (not trained here, see DATA.md) |
| `DF_DATA` | A folder with `O-HAZE/` and `I-HAZE/`, each holding `hazy/` and `GT/` image folders |

On Windows PowerShell, for example:

    $env:DF_CODE_DIR = "..\dip_final_v2\DehazeFormer_repo"
    $env:DF_CKPT = "C:\path\to\dehazeformer-b.pth"
    $env:DF_DATA = "C:\path\to\dataset"
    python app.py

A Colab version is in `colab/`.

## Use your own photo

Choose "Upload my own", pick a hazy image, and optionally a ground truth image. Scores appear only when a ground truth is given.

## Notes

- Images are shrunk so the long side is 800 px, the same as the project tests, so scores match the slides. Scene 17 gives 9.88, 10.12, 13.48 and 13.92 dB.
- A CPU run takes about 20 to 60 seconds per photo. A GPU is used automatically if PyTorch can see one.
- Files: pipeline.py (the steps and scores), app.py (the web server), templates and static (the page).
