# Story check: does the saved run contradict the earlier deck?

- **Old claim 1: the gain of the stage is small (+0.34 dB)**
  - DF+proposed vs DF, PSNR: +0.362 [95% CI +0.254, +0.472], p_Holm=3.9e-06, improved 40/45
  - verdict: **SHOWN (significant after Holm, gain > 0)**
- **Old claim 2: 'adaptive' (alpha=r) is not shown to matter, a constant alpha does as well**
  - DF+proposed vs held-out constant alpha, PSNR: +0.032 [95% CI -0.048, +0.136], p_Holm=1, improved 17/45
  - verdict: **NOT SHOWN (not significant)**
- **New: white balance before the network helps**
  - WB+DF vs DF, PSNR: +1.305 [95% CI +0.973, +1.641], p_Holm=6.1e-08, improved 43/45
  - verdict: **SHOWN (significant after Holm, gain > 0)**
- **New: the stage still adds something on top of WB+DF**
  - WB+DF+proposed vs WB+DF, PSNR: +0.476 [95% CI +0.347, +0.606], p_Holm=1.06e-06, improved 42/45
  - verdict: **SHOWN (significant after Holm, gain > 0)**
- **New: adaptive beats a held-out constant alpha on top of WB+DF**
  - WB+DF+proposed vs WB+DF+const-alpha, PSNR: +0.039 [95% CI -0.061, +0.175], p_Holm=1, improved 21/45
  - verdict: **NOT SHOWN (not significant)**
- **Old claim 3: colour cast is not fixed because the stage is lightness-only**
  - see Experiment 4 (CIEDE2000 and saturation ratio of the chroma steps)
  - verdict: **see tables/exp4_colour_summary.csv**
