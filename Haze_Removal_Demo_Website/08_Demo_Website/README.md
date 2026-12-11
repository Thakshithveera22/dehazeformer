# Haze Removal Demo (simple website)

Pick a hazy photo and see every step of the pipeline, then the final image next to the ground truth.

Steps shown, in order: input, white balance, DehazeFormer-B, haze left map, brightness before and after the contrast boost, final result, ground truth, and a score table (PSNR, SSIM, CIEDE2000).

## Run it (Windows, from this folder)

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.

## What it needs

This folder sits inside DIP_Final_Project and uses these existing folders:

- 02_Base_Paper_DehazeFormer/official_implementation (model code)
- 03_Pretrained_Checkpoints/dehazeformer-b.pth (official outdoor weights, not trained)
- 04_Dataset (O-HAZE and I-HAZE, for the sample list)

If your folders are elsewhere, set DF_CODE_DIR, DF_CKPT or DF_DATA before running.

## Use your own photo

Choose "Upload my own", pick a hazy image, and optionally a ground truth image. Scores appear only when a ground truth is given.

## Notes

- Images are shrunk so the long side is 800 px, the same as the project tests, so scores match the slides. Scene 17 gives 9.88, 10.12, 13.48 and 13.92 dB.
- A CPU run takes about 20 to 60 seconds per photo. A GPU is used automatically if PyTorch can see one.
- Files: pipeline.py (the steps and scores), app.py (the web server), templates and static (the page).
