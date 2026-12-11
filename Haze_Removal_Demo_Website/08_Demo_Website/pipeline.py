"""Dehazing pipeline used by the demo website.

Same steps and constants as the project notebook (05_My_Code/source_by_cell):
  1. Shades of Gray white balance (p = 6, gains clipped to 2/3 .. 3/2)
  2. DehazeFormer-B, official outdoor weights, frozen (not trained)
  3. Dark channel: r = mean of the 15x15 dark channel of the network output
  4. CLAHE on CIELAB lightness only (clip 2.0, 8x8 tiles), blended with strength r:
         L' = (1 - r) * L + r * L_clahe        (a*, b* untouched)
Metrics: PSNR, SSIM (11x11 Gaussian), CIEDE2000, all on 8 bit images.
"""
import glob, importlib, os, re, sys, threading

import cv2
import numpy as np
import torch

F32 = np.float32
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, ".."))

# ---- locations (override with environment variables if your folders differ) ----
CODE_DIR = os.environ.get("DF_CODE_DIR", os.path.join(PROJECT, "02_Base_Paper_DehazeFormer", "official_implementation"))
CKPT = os.environ.get("DF_CKPT", os.path.join(PROJECT, "03_Pretrained_Checkpoints", "dehazeformer-b.pth"))
DATA_DIR = os.environ.get("DF_DATA", os.path.join(PROJECT, "04_Dataset"))

# ---- project constants ----
LONG_SIDE = 800
WB_P, WB_GAIN_MIN, WB_GAIN_MAX = 6, 2 / 3, 3 / 2
DC_WINDOW, CLIP, GRID = 15, 2.0, 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- image helpers
def read_rgb(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        bgr = cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imread(path_or_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not read this image")
    return bgr[..., ::-1].astype(F32) / 255.0


def resize_long(img, L=LONG_SIDE):
    h, w = img.shape[:2]
    s = L / max(h, w)
    if s >= 1:                      # never upscale
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def q8(x):
    return (np.round(np.clip(x, 0, 1) * 255) / 255).astype(F32)


def rgb2lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=F32), cv2.COLOR_RGB2LAB)


def lab2rgb(lab):
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, dtype=F32), cv2.COLOR_LAB2RGB), 0, 1)


def lab_std(rgb):
    from skimage.color import rgb2lab as sk
    return sk(np.ascontiguousarray(rgb, dtype=np.float64)).astype(F32)


# ---------------------------------------------------------------- metrics (copied from the project)
def psnr(x, y):
    mse = float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-10 else float(10 * np.log10(1.0 / mse))


_G = cv2.getGaussianKernel(11, 1.5).astype(np.float64)


def _gf(img):
    return cv2.sepFilter2D(img, -1, _G, _G, borderType=cv2.BORDER_REFLECT)[5:-5, 5:-5]


def ssim(x, g):
    x = x.astype(np.float64); g = g.astype(np.float64)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, mg = _gf(x), _gf(g)
    vx, vg = _gf(x * x) - mx * mx, _gf(g * g) - mg * mg
    cov = _gf(x * g) - mx * mg
    s = ((2 * mx * mg + C1) * (2 * cov + C2)) / ((mx ** 2 + mg ** 2 + C1) * (vx + vg + C2))
    return float(s.mean())


def ciede2000(lab1, lab2, kL=1.0, kC=1.0, kH=1.0):
    """Sharma, Wu, Dalal (2005)."""
    L1, a1, b1 = [lab1[..., i].astype(np.float64) for i in range(3)]
    L2, a2, b2 = [lab2[..., i].astype(np.float64) for i in range(3)]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360; h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    h1p = np.where((b1 == 0) & (a1p == 0), 0, h1p); h2p = np.where((b2 == 0) & (a2p == 0), 0, h2p)
    dL, dC = L2 - L1, C2p - C1p; cc = C1p * C2p
    dh = h2p - h1p; dh = np.where(dh > 180, dh - 360, dh); dh = np.where(dh < -180, dh + 360, dh); dh = np.where(cc == 0, 0, dh)
    dH = 2 * np.sqrt(cc) * np.sin(np.radians(dh / 2))
    Lb, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hb = np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)); hb = np.where(cc == 0, hs, hb)
    T = (1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb)) + 0.32 * np.cos(np.radians(3 * hb + 6))
         - 0.20 * np.cos(np.radians(4 * hb - 63)))
    dth = 30 * np.exp(-(((hb - 275) / 25) ** 2)); RC = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    SL = 1 + 0.015 * (Lb - 50) ** 2 / np.sqrt(20 + (Lb - 50) ** 2); SC = 1 + 0.045 * Cbp; SH = 1 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2 * dth)) * RC
    return np.sqrt((dL / (kL * SL)) ** 2 + (dC / (kC * SC)) ** 2 + (dH / (kH * SH)) ** 2 + RT * (dC / (kC * SC)) * (dH / (kH * SH)))


def scores(x, gt):
    x, gt = q8(x), q8(gt)
    return dict(psnr=psnr(x, gt), ssim=ssim(x, gt),
                ciede2000=float(ciede2000(lab_std(x), lab_std(gt)).mean()))


# ---------------------------------------------------------------- the stages
def shades_of_gray(rgb):
    e = np.mean(rgb.astype(np.float64) ** WB_P, axis=(0, 1)) ** (1.0 / WB_P)
    g = np.clip(e.mean() / np.maximum(e, 1e-6), WB_GAIN_MIN, WB_GAIN_MAX)
    return np.clip(rgb * g.astype(F32), 0, 1).astype(F32), g


def dark_channel(rgb, k=DC_WINDOW):
    return cv2.erode(rgb.min(axis=2), np.ones((k, k), np.uint8))


def clahe_L(L):
    L8 = np.clip(np.round(L * 2.55), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=CLIP, tileGridSize=(GRID, GRID)).apply(L8).astype(F32) / 2.55


def contrast_boost(D):
    """Returns final image, r, lightness before, lightness after (both 0..100)."""
    dc = dark_channel(D)
    r = float(dc.mean())
    lab = rgb2lab(D)
    Lc = clahe_L(lab[..., 0])
    out = lab.copy()
    out[..., 0] = (1 - r) * lab[..., 0] + r * Lc
    return lab2rgb(out), r, dc, lab[..., 0], out[..., 0]


# ---------------------------------------------------------------- network
_net, _lock = None, threading.Lock()


def get_net():
    global _net
    with _lock:
        if _net is None:
            if CODE_DIR not in sys.path:
                sys.path.insert(0, CODE_DIR)
            mod = importlib.import_module("models.dehazeformer")
            net = mod.dehazeformer_b()
            ck = torch.load(CKPT, map_location="cpu", weights_only=True)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            if all(k.startswith("module.") for k in sd):
                sd = {k[7:]: v for k, v in sd.items()}
            net.load_state_dict(sd, strict=True)
            _net = net.to(DEVICE).eval()
        return _net


@torch.no_grad()
def run_network(rgb):
    net = get_net()
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]).to(DEVICE) * 2 - 1
    y = net(x).clamp(-1, 1) * 0.5 + 0.5
    return y[0].permute(1, 2, 0).float().cpu().numpy()


# ---------------------------------------------------------------- samples
def list_samples():
    out = []
    for name, tag in (("O-HAZE", "ohaze"), ("I-HAZE", "ihaze")):
        hz = sorted(glob.glob(os.path.join(DATA_DIR, name, "hazy", "*")))
        for p in hz:
            stem = os.path.splitext(os.path.basename(p))[0]
            key = re.sub(r"_?hazy$", "", stem, flags=re.I)
            gts = [g for g in glob.glob(os.path.join(DATA_DIR, name, "GT", "*"))
                   if re.sub(r"_?gt$", "", os.path.splitext(os.path.basename(g))[0], flags=re.I).lower() == key.lower()]
            if gts:
                out.append(dict(id=f"{tag}/{key}", label=f"{name} {key}", hazy=p, gt=gts[0]))
    key = lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s["id"])]
    return sorted(out, key=key)


# ---------------------------------------------------------------- full run (generator of stages)
def haze_map_image(dc):
    v = np.clip(dc / 0.8, 0, 1)
    xs = [0, 0.5, 1]
    cols = np.array([[0, 0, 0], [153, 52, 41], [253, 183, 25]], np.float32) / 255
    return np.stack([np.interp(v, xs, cols[:, i]) for i in range(3)], -1).astype(F32)


def gray_image(L):
    g = np.clip(L / 100.0, 0, 1).astype(F32)
    return np.stack([g, g, g], -1)


def process(hazy_rgb, gt_rgb=None):
    """Yields dicts: {'kind':'image', ...} for every stage, then {'kind':'scores',...}."""
    x0 = q8(resize_long(hazy_rgb))          # the project stores the resized photo as an 8 bit image
    gt = None
    if gt_rgb is not None:
        h, w = x0.shape[:2]
        gt = gt_rgb if gt_rgb.shape[:2] == (h, w) else cv2.resize(gt_rgb, (w, h), interpolation=cv2.INTER_AREA)
        gt = q8(gt)
    yield dict(kind="meta", width=x0.shape[1], height=x0.shape[0], device=DEVICE)
    yield dict(kind="image", id="input", img=x0)

    x1, g = shades_of_gray(x0)
    yield dict(kind="image", id="wb", img=x1, info=dict(gains=[round(float(v), 3) for v in g]))

    D = run_network(x1)
    yield dict(kind="image", id="network", img=D)

    final, r, dc, Lb, La = contrast_boost(D)
    yield dict(kind="image", id="hazemap", img=haze_map_image(dc), info=dict(r=round(r, 3)))
    yield dict(kind="image", id="light_before", img=gray_image(Lb))
    yield dict(kind="image", id="light_after", img=gray_image(La), info=dict(r=round(r, 3)))
    yield dict(kind="image", id="final", img=final)

    if gt is not None:
        yield dict(kind="image", id="gt", img=gt)
        rows = [("Hazy input", x0), ("After white balance", x1), ("After DehazeFormer", D), ("Final result", final)]
        yield dict(kind="scores", rows=[dict(name=n, **scores(a, gt)) for n, a in rows])
