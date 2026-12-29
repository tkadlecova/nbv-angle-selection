"""Validation of VSR on measured projections of a physical test object.

Standalone: needs only numpy, scipy, scikit-image, matplotlib, tifffile,
torch and astra-toolbox, plus the trained VSR checkpoints. The visibility
index, the network and the coarse FBP are copied here unchanged from the
training code, so the results are directly comparable with the paper.

The network was trained on simulated 2-D parallel-beam profiles. This script
takes a real cone-beam CT scan (one projection per rotation step, here a
Zeiss METROTOM 1500 scan of the printed cylinder with voids and copper plates)
and asks three questions:

  Q1  Do the measured inputs look like the simulated ones?
      (measured profiles vs profiles of a digital twin of the same slice)
  Q2  Does the visibility index V behave on measured data as in simulation?
      (V computed on measured profiles vs V computed on the twin)
  Q3  Does VSR, fed with a measured scout, still choose good angles?
      (efficiency against the exhaustive optimum, for every scout angle,
       compared with the fixed protocols and with VSR fed the twin's scout)

Pipeline for every selected detector row (one 2-D slice):
  1. read that row from every projection, flat/dark or air normalisation,
     line integrals L = -ln(I / I0)
  2. fan-to-parallel rebinning; the centre of rotation, the rotation sense
     and (if not given) the source-detector distance are estimated from the
     consistency p(theta + 180, s) = p(theta, -s); SOD = SDD / M
  3. resampling to the simulation grid: 512 detector bins, object filling
     the same fraction of the field of view as the simulated parts
  4. FBP reconstruction from all measured angles, segmentation into air,
     polymer, metal and voids -> digital twin
  5. V matrices (defects x 36 angles): V_twin (twin projections, as in the
     paper) and V_meas (measured profiles, footprints from the twin)
  6. for every one of the 36 scout angles: exhaustive optimum, fixed
     protocols and VSR one-shot. VSR gets the RAW scout: the single fan-beam
     projection taken at that angle, divided by the magnification and
     centred on its own shadow, with no rebinning and no other projection.
     For comparison VSR also runs on the rebinned profile and on the twin.

The rebinning of step 2 is used only to build the reference (twin, V
matrices, optimum), which needs the full scan anyway.

Only the central detector row is an exact fan-beam slice; rows further from
it are tilted by the cone angle, which the script reports.

Typical use (one line):

    python real_data_validation.py --proj "Q:\\scan\\projections" --rows 1024
        --row-avg 5 --mag 2 --sdd 1000 --expect-voids 3
        --models <repo>/checkpoints/seq_ens1.pt <repo>/checkpoints/seq_ens2.pt
                 <repo>/checkpoints/seq_ens3.pt --out real_val

Without --sdd the source-detector distance is estimated from the data.
Plumbing test without measured data (synthetic scan, true V known):

    python real_data_validation.py --selftest --out real_val_selftest
"""
import argparse
import glob
import itertools
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import astra
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.ndimage import (map_coordinates, label, binary_fill_holes,
                           binary_opening, distance_transform_edt)
from skimage.filters import threshold_multiotsu

ACTION_SIZE = 36
IMAGE_SIZE  = 512
PROJ_LEN    = 512
MAX_CTX     = 3
ANGLES_RANGE = np.linspace(0, np.pi, ACTION_SIZE, endpoint=False)
ANGLES_DEG   = np.linspace(0, 180, ACTION_SIZE, endpoint=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------- visibility index (as in the paper)

def generate_sinogram_transmission(phantom, angles):
    """Transmission exp(-L / max L), normalised per call by the maximum line integral."""
    N         = phantom.shape[0]
    proj_geom = astra.create_proj_geom('parallel', 1.0, N, angles)
    vol_geom  = astra.create_vol_geom(N, N)
    proj_id   = astra.create_projector('strip', proj_geom, vol_geom)
    sino_id, sino = astra.create_sino(phantom, proj_id)
    trans     = np.exp(-sino / (np.max(sino) + 1e-6))
    astra.data2d.delete(sino_id)
    astra.projector.delete(proj_id)
    return trans.astype(np.float32)


def generate_sinogram_raw(mask, angles):
    """Raw line integrals, no normalisation."""
    N         = mask.shape[0]
    proj_geom = astra.create_proj_geom('parallel', 1.0, N, angles)
    vol_geom  = astra.create_vol_geom(N, N)
    proj_id   = astra.create_projector('strip', proj_geom, vol_geom)
    sino_id, sino = astra.create_sino(mask, proj_id)
    astra.data2d.delete(sino_id)
    astra.projector.delete(proj_id)
    return sino.astype(np.float32)


NOISE_FLOOR = 0.005
CNR_CLIP    = 50.0


def _defect_visibility_single(projection, defect_sino, metal_binary,
                                  dist_map, all_defect_sinos, defect_id):
    """V(d, a) = CNR * mu_d * P_metal * P_dist * P_unique, scaled by 100."""
    if defect_sino.sum() < 1e-6:
        return 0.0
    defect_region = defect_sino > 0.01
    if not defect_region.any():
        return 0.0
    bg_region = ~defect_region & ~metal_binary
    if bg_region.sum() < 5:
        return 0.0

    signal    = projection[defect_region].mean()
    noise_std = max(float(projection[bg_region].std()), NOISE_FLOOR)
    CNR       = min(abs(1.0 - signal) / noise_std, CNR_CLIP)

    mu_d      = defect_sino[defect_region].mean()
    P_metal   = 1.0 - float(metal_binary[defect_region].mean())
    dist_vals = dist_map[defect_region]
    P_dist    = float(np.clip(dist_vals.mean() / 50.0, 0, 1))

    # halve the score for every other defect covering > 50 % of this footprint
    P_unique = 1.0
    for other_id, other_sino in all_defect_sinos.items():
        if other_id == defect_id:
            continue
        other_region = other_sino > 0.01
        overlap      = (defect_region & other_region).sum()
        if overlap > 0.5 * defect_region.sum():
            P_unique *= 0.5

    return float(CNR * mu_d * P_metal * P_dist * P_unique) * 100.0


def compute_visibility_per_defect(phantom, defect_mask, metal_map, angle_idx):
    """Return {defect_id: V} for one projection angle."""
    angle = ANGLES_RANGE[angle_idx]
    proj  = generate_sinogram_transmission(phantom, [angle])[0]

    metal_proj   = generate_sinogram_transmission(
        metal_map.astype(np.float32), [angle]
    )[0]
    metal_binary = (metal_proj < 1)
    dist_map     = distance_transform_edt(~metal_binary)

    defect_ids = np.unique(defect_mask)
    defect_ids = defect_ids[defect_ids > 0]

    all_sinos = {}
    for d_id in defect_ids:
        binary = (defect_mask == d_id).astype(np.float32)
        all_sinos[int(d_id)] = generate_sinogram_raw(binary, [angle])[0]

    result = {}
    for d_id in defect_ids:
        d_id = int(d_id)
        result[d_id] = _defect_visibility_single(
            proj, all_sinos[d_id], metal_binary, dist_map,
            all_sinos, d_id
        )
    return result



def visibility_matrix(phantom, defect_mask, metal_map):
    """V matrix (n_defects x 36); rows ordered by sorted defect id."""
    ids = sorted(int(d) for d in np.unique(defect_mask) if d > 0)
    V = np.zeros((len(ids), ACTION_SIZE), dtype=np.float32)
    for a in range(ACTION_SIZE):
        per = compute_visibility_per_defect(phantom, defect_mask, metal_map, a)
        for i, d in enumerate(ids):
            V[i, a] = float(per[d])
    return V


# --------------------------------------- VSR network (as in the paper)

ANGLES   = np.linspace(0, np.pi, ACTION_SIZE, endpoint=False)
FBP_SIZE = 64

def fbp_coarse(projs, angle_idx, size=FBP_SIZE):
    """Coarse 64x64 filtered back-projection from the acquired projections."""
    k, L  = projs.shape
    att   = -np.log(np.clip(projs.astype(np.float32), 1e-3, 1.0))
    ramp  = 2.0 * np.abs(np.fft.rfftfreq(L)).astype(np.float32)
    filt  = np.fft.irfft(np.fft.rfft(att, axis=1) * ramp[None], n=L, axis=1)
    xs    = np.linspace(-1, 1, size, dtype=np.float32)
    X, Y  = np.meshgrid(xs, xs, indexing="xy")
    det   = np.arange(L, dtype=np.float32)
    img   = np.zeros((size, size), dtype=np.float32)
    for p, ai in zip(filt, angle_idx):
        th = ANGLES[int(ai)]
        t  = (X * np.cos(th) + Y * np.sin(th) + 1.0) * 0.5 * (L - 1)
        img += np.interp(t.ravel(), det, p).reshape(size, size)
    img /= max(k, 1)
    return ((img - img.mean()) / (img.std() + 1e-6)).astype(np.float32)



def angle_feats(idx):
    """Sinusoidal angle encoding; padded entries (-1) map to zeros."""
    theta = idx.clamp(min=0).float() * (np.pi / ACTION_SIZE)
    f = torch.stack([torch.sin(theta), torch.cos(theta),
                     torch.sin(2 * theta), torch.cos(2 * theta)], dim=-1)
    return f * (idx >= 0).unsqueeze(-1).float()


class SetVisibilityRanker(nn.Module):
    """Context encoder (1-D CNN on projections + 2-D CNN on coarse FBP)
    and a permutation-invariant set-scoring head."""

    def __init__(self, emb=64, ctx_dim=256, hidden=256, geo_ch=1, d_apf=32,
                 use_apf=False):
        super().__init__()
        self.geo_ch  = geo_ch
        self.d_apf   = d_apf
        self.use_apf = use_apf

        # rotation grids for the optional pseudo-projection features (ablation only);
        # kept as a buffer so that existing checkpoints load unchanged
        th = torch.tensor(ANGLES, dtype=torch.float32)
        rot = torch.zeros(ACTION_SIZE, 2, 3)
        rot[:, 0, 0] =  torch.cos(th); rot[:, 0, 1] = -torch.sin(th)
        rot[:, 1, 0] =  torch.sin(th); rot[:, 1, 1] =  torch.cos(th)
        grids = F.affine_grid(rot, size=(ACTION_SIZE, 1, FBP_SIZE, FBP_SIZE),
                              align_corners=False)
        self.register_buffer("rot_grids", grids)

        self.apf_enc = nn.Sequential(
            nn.Linear(geo_ch * FBP_SIZE, 64), nn.ReLU(),
            nn.Linear(64, d_apf),
        ) if use_apf else None
        self.proj_enc = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(),
            nn.Linear(1024, 128), nn.ReLU(),
        )
        self.geo_enc = nn.Sequential(
            nn.Conv2d(geo_ch, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.ctx_mix = nn.Sequential(
            nn.Linear((128 + 4) * 2 + 128, ctx_dim), nn.LayerNorm(ctx_dim), nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(ctx_dim, ctx_dim), nn.LayerNorm(ctx_dim), nn.ReLU(),
        )
        self.angle_emb = nn.Embedding(ACTION_SIZE, emb)
        d_ang = emb + 4 + (d_apf if use_apf else 0)
        self.head = nn.Sequential(
            nn.Linear(ctx_dim + 2 * d_ang, hidden), nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def pseudo_projections(self, geo):
        B, C, H, W = geo.shape
        g = geo.unsqueeze(1).expand(B, ACTION_SIZE, C, H, W)
        g = g.reshape(B * ACTION_SIZE, C, H, W)
        grids = self.rot_grids.repeat(B, 1, 1, 1)
        rot = F.grid_sample(g, grids, align_corners=False, padding_mode="zeros")
        prof = rot.sum(dim=2)
        prof = prof.reshape(B, ACTION_SIZE, C * W)
        return self.apf_enc(prof)

    def encode_ctx(self, ctx_p, ctx_a, geo):
        """Masked mean/max pooling over acquired projections + FBP branch."""
        B, C, L = ctx_p.shape
        e = self.proj_enc(ctx_p.reshape(B * C, 1, L)).reshape(B, C, -1)
        e = torch.cat([e, angle_feats(ctx_a)], dim=-1)
        mask = (ctx_a >= 0).unsqueeze(-1).float()
        e    = e * mask
        mean = e.sum(1) / mask.sum(1).clamp(min=1)
        mx   = (e + (mask - 1) * 1e9).max(1).values
        f    = self.geo_enc(geo)
        ctx_vec = self.ctx_mix(torch.cat([mean, mx, f], dim=-1))
        apf     = self.pseudo_projections(geo) if self.use_apf else None
        return ctx_vec, apf

    def score_sets(self, ctx_vec, apf, cand):
        """Score candidate sets (B, M, k); angle index -1 is padding."""
        B, M, _ = cand.shape
        valid = (cand >= 0).unsqueeze(-1).float()
        idx   = cand.clamp(min=0)
        emb   = self.angle_emb(idx)
        parts = [emb, angle_feats(cand)]
        if apf is not None:
            parts.append(apf[torch.arange(B, device=cand.device)[:, None, None], idx])
        emb   = torch.cat(parts, dim=-1) * valid
        s_sum = emb.sum(2)
        s_max = (emb + (valid - 1) * 1e9).max(2).values
        set_r = torch.cat([s_sum, s_max], dim=-1)
        ctx_e = ctx_vec.unsqueeze(1).expand(-1, M, -1)
        return self.head(torch.cat([ctx_e, set_r], dim=-1)).squeeze(-1)

    def forward(self, ctx_p, ctx_a, geo, cand):
        ctx_vec, apf = self.encode_ctx(ctx_p, ctx_a, geo)
        return self.score_sets(ctx_vec, apf, cand)



def make_ctx(sino, angles):
    projs = sino[list(angles)].astype(np.float32)
    geo = fbp_coarse(projs, list(angles))[None]
    ctx_p = np.zeros((MAX_CTX, PROJ_LEN), dtype=np.float32)
    ctx_a = np.full(MAX_CTX, -1, dtype=np.int64)
    ctx_p[:len(angles)] = projs
    ctx_a[:len(angles)] = list(angles)
    return (torch.tensor(ctx_p[None]).to(device),
            torch.tensor(ctx_a[None]).to(device),
            torch.tensor(geo[None]).to(device))


@torch.no_grad()
def ranker_one_shot(models, sino, scout):
    """Best set of 3 angles; ensemble = mean of z-normalised scores."""
    ctx_p, ctx_a, geo = make_ctx(sino, [scout])
    pool = [a for a in range(ACTION_SIZE) if a != scout]
    combos = np.array(list(itertools.combinations(pool, 3)))
    cand = torch.tensor(combos[None]).to(device)
    acc = np.zeros(len(combos))
    for m in models:
        ctx_vec, apf = m.encode_ctx(ctx_p, ctx_a, geo)
        pred = m.score_sets(ctx_vec, apf, cand)[0].cpu().numpy()
        acc += (pred - pred.mean()) / (pred.std() + 1e-9)
    return tuple(int(a) for a in combos[int(acc.argmax())])


def load_vsr(paths):
    if not paths:
        return None
    models = []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        if ck.get("geom_input", "fbp") == "gt":
            raise ValueError(f"{p}: oracle-geometry checkpoint, not usable on measured data")
        sd = ck["model_state_dict"]
        m = SetVisibilityRanker(use_apf=ck.get("use_apf", any("apf_enc" in k for k in sd)))
        m.load_state_dict(sd)
        models.append(m.to(device).eval())
        print(f"  loaded {p}")
    return models


def select_all_scouts(models, trans36):
    if models is None:
        return None
    return {sc: ranker_one_shot(models, trans36, sc) for sc in range(ACTION_SIZE)}


N_PAR = 720                     # parallel angles over [0, 180) used for FBP
FIXED = {"+45/90/135": (9, 18, 27),     # the paper's fixed reference
         "+60/120/150": (12, 24, 30),
         "+30/90/150": (6, 18, 30)}
REF = "+45/90/135"



# ---------------------------------------------------------------- 1. reading

def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def list_projection_files(path):
    if os.path.isdir(path):
        files = []
        for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
            files += glob.glob(os.path.join(path, ext))
        if not files:                       # Zeiss raw export: correctedXXX.uint16
            for ext in ("*.uint16", "*.UINT16", "*.raw"):
                files += glob.glob(os.path.join(path, ext))
        files = sorted(set(files), key=_natural_key)
        if not files:
            raise FileNotFoundError(f"no .tif/.tiff or .uint16 files in {path}")
        return files
    return [path]


RAW_SHAPE = None   # (rows, cols) of headerless .uint16 files; None = square, from file size


def _raw_memmap(f):
    """Headerless little-endian uint16 image (Zeiss 'correctedXXX.uint16')."""
    n = os.path.getsize(f) // 2
    if RAW_SHAPE is not None:
        shape = RAW_SHAPE
    else:
        side = int(round(np.sqrt(n)))
        if side * side != n:
            raise ValueError(f"{f}: {n} pixels is not a square image, give --raw-shape ROWS COLS")
        shape = (side, side)
    if shape[0] * shape[1] != n:
        raise ValueError(f"{f}: {n} pixels does not match --raw-shape {shape}")
    return np.memmap(f, dtype="<u2", mode="r", shape=shape)


def _is_raw(f):
    return f.lower().endswith((".uint16", ".raw"))


def read_rows(path, rows, row_avg, flip_lr=False):
    """Return {row: array (n_proj, n_cols)} with `row_avg` rows averaged
    around each requested row. Accepts a folder of single-image TIFFs,
    a multi-page TIFF or a .npy stack (n_proj, n_rows, n_cols)."""
    import tifffile
    h = row_avg // 2
    out = {r: [] for r in rows}

    def take(img):
        for r in rows:
            out[r].append(img[max(r - h, 0): r + h + 1].astype(np.float64).mean(0))

    if path.endswith(".npy"):
        stack = np.load(path, mmap_mode="r")
        for img in stack:
            take(np.asarray(img))
    else:
        files = list_projection_files(path)
        if len(files) == 1:
            with tifffile.TiffFile(files[0]) as tf:
                for page in tf.pages:
                    take(page.asarray())
        else:
            for i, f in enumerate(files):
                take(_raw_memmap(f) if _is_raw(f) else tifffile.imread(f))
                if (i + 1) % 200 == 0:
                    print(f"  read {i + 1}/{len(files)} projections")
    res = {r: np.stack(v) for r, v in out.items()}
    if flip_lr:
        res = {r: v[:, ::-1] for r, v in res.items()}
    return res


def read_image(path):
    import tifffile
    if not path:
        return None
    if _is_raw(path):
        return np.asarray(_raw_memmap(path), dtype=np.float64)
    return tifffile.imread(path).astype(np.float64)


def to_line_integrals(I, row, row_avg, flat=None, dark=None, air_cols=40,
                      already_normalised=False):
    """L = -ln(I / I0). I0 from a flat image, or per projection from air
    columns at both detector edges (the object must not reach them)."""
    h = row_avg // 2
    if already_normalised:
        T = I
    else:
        d = 0.0 if dark is None else dark[max(row - h, 0): row + h + 1].mean(0)
        if flat is not None:
            f = flat[max(row - h, 0): row + h + 1].mean(0)
            T = (I - d) / np.maximum(f - d, 1e-6)
        else:
            air = np.concatenate([I[:, :air_cols], I[:, -air_cols:]], axis=1)
            I0 = np.median(air, axis=1, keepdims=True)
            T = (I - d) / np.maximum(I0 - d, 1e-6)
    return -np.log(np.clip(T, 1e-4, None))


# ------------------------------------------------------- 2. fan -> parallel

def rebin(L_fan, betas, pitch, sod, sdd, c0, sigma, thetas, s_grid, s_shift=None):
    """Parallel sinogram p(theta, s) from fan data L_fan(beta, u).
    theta = beta + sigma * gamma,  s = SOD sin(gamma),  u = SDD tan(gamma).
    s_shift(theta) moves the sampling window with the object (re-centring)."""
    n_b, n_u = L_fan.shape
    T, S = np.meshgrid(thetas, s_grid, indexing="ij")
    if s_shift is not None:
        S = S + np.asarray(s_shift)[:, None]
    gamma = np.arcsin(np.clip(S / sod, -1, 1))
    beta = np.mod(T - sigma * gamma - betas[0], 2 * np.pi)
    step = (betas[-1] - betas[0]) / (n_b - 1)
    bi = beta / step
    ui = c0 + sdd * np.tan(gamma) / pitch
    padded = np.vstack([L_fan, L_fan[:1]])          # periodic in beta
    bi = np.mod(bi, n_b)
    return map_coordinates(padded, [bi, ui], order=1, mode="constant", cval=0.0)


def mirror_error(L_fan, betas, pitch, sod, sdd, c0, sigma, s_max, n_s=256, n_t=180):
    """Mismatch between p(theta, s) and p(theta + pi, -s)."""
    s = np.linspace(-s_max, s_max, n_s)
    th = np.linspace(0, np.pi, n_t, endpoint=False)
    a = rebin(L_fan, betas, pitch, sod, sdd, c0, sigma, th, s)
    b = rebin(L_fan, betas, pitch, sod, sdd, c0, sigma, th + np.pi, -s)
    return float(np.mean((a - b) ** 2) / (np.mean(a ** 2) + 1e-12))


def estimate_geometry(L_fan, betas, pitch, sod, sdd, search_px=40):
    """Centre of rotation c0 (detector column) and the sign sigma."""
    n_u = L_fan.shape[1]
    s_max = 0.95 * sod * np.sin(np.arctan(0.5 * n_u * pitch / sdd))
    best = None
    for sigma in (+1, -1):
        cs = np.arange((n_u - 1) / 2 - search_px, (n_u - 1) / 2 + search_px + 1, 2.0)
        errs = [mirror_error(L_fan, betas, pitch, sod, sdd, c, sigma, s_max,
                             n_s=128, n_t=90) for c in cs]
        c = cs[int(np.argmin(errs))]
        fine = np.arange(c - 2, c + 2.01, 0.1)
        errs = [mirror_error(L_fan, betas, pitch, sod, sdd, cf, sigma, s_max)
                for cf in fine]
        i = int(np.argmin(errs))
        if best is None or errs[i] < best[2]:
            best = (fine[i], sigma, errs[i])
    return best


def estimate_sdd(L_fan, betas, pitch, mag, c0, sigma, lo=400.0, hi=2000.0):
    """Source-detector distance from the mirror consistency, SOD = SDD / M."""
    n_u = L_fan.shape[1]

    def err(sdd):
        sod = sdd / mag
        s_max = 0.95 * sod * np.sin(np.arctan(0.5 * n_u * pitch / sdd))
        return mirror_error(L_fan, betas, pitch, sod, sdd, c0, sigma, s_max)

    grid = np.arange(lo, hi + 1, 50.0)
    e = [err(g) for g in grid]
    g0 = grid[int(np.argmin(e))]
    fine = np.arange(max(lo, g0 - 50), min(hi, g0 + 50) + 1, 5.0)
    e = [err(g) for g in fine]
    return float(fine[int(np.argmin(e))]), float(np.min(e))


def resolve_geometry(L_fan, betas, a):
    """SDD, SOD, centre of rotation and sign for one slice."""
    sdd = a.sdd
    if a.c0 is not None and a.sigma is not None:
        c0, sigma, err = a.c0, a.sigma, float("nan")
    else:
        g = sdd or 1000.0
        c0, sigma, err = estimate_geometry(L_fan, betas, a.pitch, g / a.mag, g)
    if sdd is None:
        sdd, err = estimate_sdd(L_fan, betas, a.pitch, a.mag, c0, sigma)
        print(f"  SDD estimated from the data: {sdd:.0f} mm (give --sdd if known)")
        if a.c0 is None or a.sigma is None:
            c0, sigma, err = estimate_geometry(L_fan, betas, a.pitch, sdd / a.mag, sdd)
    return sdd, sdd / a.mag, c0, sigma, err


# ------------------------------------------- 3.-4. simulation grid and twin

def object_circle(L_fan, betas, pitch, sod, sdd, c0, sigma, n_sigma=6.0):
    """Outline of the object from the sinogram support. For every parallel
    angle the support [lo, hi] gives a centre (lo + hi) / 2, which follows
    x0 cos(theta) + y0 sin(theta) for an object off the rotation axis, and a
    width, which is constant (2R) for a cylinder."""
    n_u = L_fan.shape[1]
    s_max = sod * np.sin(np.arctan(0.5 * n_u * pitch / sdd))
    s = np.linspace(-s_max, s_max, 2048)
    th = np.linspace(0, np.pi, 360, endpoint=False)
    p = rebin(L_fan, betas, pitch, sod, sdd, c0, sigma, th, s)
    lo, hi, ok = np.zeros(len(th)), np.zeros(len(th)), np.zeros(len(th), bool)
    for i, row in enumerate(p):
        idx = support(row, n_sigma)
        if len(idx) > 5:
            lo[i], hi[i], ok[i] = s[idx[0]], s[idx[-1]], True
    c = 0.5 * (lo + hi)
    A = np.c_[np.cos(th), np.sin(th)][ok]
    (x0, y0), *_ = np.linalg.lstsq(A, c[ok], rcond=None)
    resid = c[ok] - A @ np.array([x0, y0])
    width = (hi - lo)[ok]
    if (lo[ok].min() < s[100]) or (hi[ok].max() > s[-100]):
        print("  WARNING: the object reaches the edge of the detector at some angles")
    return dict(x0=float(x0), y0=float(y0), R=float(np.median(width) / 2),
                width_spread=float(width.std()), centre_rms=float(resid.std()))


def support(row, n_sigma=6.0, frac=0.1):
    """Columns inside the object's shadow. The threshold is set relative to
    the polymer level of the shadow, so that detector glare and scatter
    around the object (low but non-zero L outside it) are not counted."""
    edge = np.r_[row[5:80], row[-80:-5]]
    noise = np.median(edge) + n_sigma * edge.std()
    inside = row[row > noise]
    if len(inside) < 6:
        return np.array([], int)
    thr = max(noise, frac * np.median(inside))
    idx = np.flatnonzero(row > thr)
    # the largest contiguous run (ignores isolated hot pixels)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1)
    return max(runs, key=len)


def raw_profiles(L_fan, betas, pitch, sod, sdd, s_grid):
    """One unprocessed fan-beam projection per candidate angle, as a scout
    would be on the line: the projection taken at source angle theta_a,
    moved to the object plane (u -> s, i.e. divided by the magnification)
    and centred on its own shadow. No other projection is used."""
    n_b, n_u = L_fan.shape
    step = (betas[-1] - betas[0]) / (n_b - 1)
    out, idx = [], []
    for th in ANGLES_RANGE:
        j = int(round(np.mod(th - betas[0], 2 * np.pi) / step)) % n_b
        row = L_fan[j]
        inside = support(row)
        cc = 0.5 * (inside[0] + inside[-1]) if len(inside) > 5 else (n_u - 1) / 2
        col = cc + sdd * np.tan(np.arcsin(np.clip(s_grid / sod, -1, 1))) / pitch
        out.append(np.interp(col, np.arange(n_u), row, left=0.0, right=0.0))
        idx.append(j)
    return np.array(out), idx


def body_radius(rec_mar):
    """Equivalent radius and centre offset [px] of the object in the
    artefact-reduced reconstruction (threshold at half the polymer level)."""
    from scipy.ndimage import gaussian_filter
    n = rec_mar.shape[0]
    yy, xx = np.mgrid[:n, :n]
    rr = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2)
    im = gaussian_filter(rec_mar, 2)
    lvl = np.median(im[rr < 0.2 * n])
    lab, _ = label(binary_fill_holes(im > 0.5 * lvl))
    c = lab[n // 2, n // 2]
    m = lab == c if c else lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    m = binary_fill_holes(m)
    cx, cy = float(xx[m].mean()), float(yy[m].mean())
    return float(np.sqrt(m.sum() / np.pi)), (cx, cy)


def body_ellipse(rec_mar, centre):
    """Ellipse fitted to the body of the artefact-reduced reconstruction by
    second moments (a uniform ellipse has variance a^2/4 along its axis), so
    that metal streaks at the outline do not change the body mask."""
    from scipy.ndimage import gaussian_filter
    n = rec_mar.shape[0]
    yy, xx = np.mgrid[:n, :n]
    im = gaussian_filter(rec_mar, 2)
    rr = np.hypot(xx - centre[0], yy - centre[1])
    lvl = np.median(im[rr < 0.15 * n])
    lab, _ = label(binary_fill_holes(im > 0.5 * lvl))
    c = lab[int(round(centre[1])), int(round(centre[0]))]
    m = binary_fill_holes(lab == c) if c else binary_fill_holes(im > 0.5 * lvl)
    y, x = np.nonzero(m)
    cx, cy = x.mean(), y.mean()
    w, v = np.linalg.eigh(np.cov(np.vstack([x - cx, y - cy])))
    a_ax, b_ax = 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0])      # semi-axes [px]
    u = (xx - cx) * v[0, 1] + (yy - cy) * v[1, 1]
    t = (xx - cx) * v[0, 0] + (yy - cy) * v[1, 0]
    mask = (u / a_ax) ** 2 + (t / b_ax) ** 2 <= 1
    ang = np.degrees(np.arctan2(-v[1, 1], v[0, 1])) % 180   # same convention as insert angles
    return dict(mask=mask, a=float(a_ax), b=float(b_ax), angle=float(ang),
                centre=(float(cx), float(cy)))


def shift_of(circle, thetas):
    return circle["x0"] * np.cos(thetas) + circle["y0"] * np.sin(thetas)


def fp_parallel(img, thetas):
    n = img.shape[0]
    pg = astra.create_proj_geom("parallel", 1.0, n, thetas)
    vg = astra.create_vol_geom(n, n)
    pid = astra.create_projector("linear", pg, vg)
    sid, sino = astra.create_sino(img.astype(np.float32), pid)
    astra.data2d.delete(sid); astra.projector.delete(pid)
    return sino


def li_mar(P, thetas, metal, dilate=2):
    """Linear-interpolation metal artefact reduction: the metal trace in the
    sinogram is replaced by interpolation from its neighbours."""
    from scipy.ndimage import binary_dilation
    trace = fp_parallel(metal.astype(np.float32), thetas) > 1e-3
    trace = binary_dilation(trace, structure=np.ones((1, 2 * dilate + 1), bool))
    Q = P.copy()
    x = np.arange(P.shape[1])
    for i in range(P.shape[0]):
        m = trace[i]
        if m.any() and (~m).sum() > 2:
            Q[i, m] = np.interp(x[m], x[~m], P[i, ~m])
    return Q


def fbp_parallel(sino, thetas):
    n = sino.shape[1]
    pg = astra.create_proj_geom("parallel", 1.0, n, thetas)
    vg = astra.create_vol_geom(n, n)
    pid = astra.create_projector("linear", pg, vg)
    sid = astra.data2d.create("-sino", pg, sino.astype(np.float32))
    rid = astra.data2d.create("-vol", vg)
    cfg = astra.astra_dict("FBP")
    cfg.update(ProjectorId=pid, ProjectionDataId=sid, ReconstructionDataId=rid)
    cfg["option"] = {"FilterType": "Ram-Lak"}
    aid = astra.algorithm.create(cfg)
    astra.algorithm.run(aid)
    rec = astra.data2d.get(rid)
    for f, i in ((astra.algorithm.delete, aid), (astra.data2d.delete, sid),
                 (astra.data2d.delete, rid), (astra.projector.delete, pid)):
        f(i)
    return rec


def insert_angles(metal, min_px=30):
    """Long-axis angle of each metal component, in the convention of
    design_phantoms.py: the long axis points along (row, col) = (-sin a, cos a),
    so 0 deg = horizontal and 90 deg = vertical in the displayed slice; a
    vertical plate whose top leans left has a > 90 (rot = a - 90 > 0)."""
    lab, k = label(metal)
    out = []
    for l in range(1, k + 1):
        r, c = np.nonzero(lab == l)
        if len(r) < min_px:
            continue
        w, v = np.linalg.eigh(np.cov(np.vstack([r, c])))
        dr, dc = v[:, 1]
        ang = np.degrees(np.arctan2(-dr, dc)) % 180
        proj = (r - r.mean()) * dr + (c - c.mean()) * dc
        out.append((ang, proj.max() - proj.min(), c.mean(), r.mean()))
    return out


def segment(rec, rec_mar, R_px, metal_thr=None, metal_min=30, void_frac=0.7,
            void_xy=None, void_min=20, void_max=4000, margin=4, smooth=1.0,
            bg_size=121, expect=None, centre=None, body_mask=None, seed_r=20,
            void_round=False, void_shape="disk", min_depth=0.15, max_aspect=3.0,
            seed_reach=25.0, void_window=45):
    """Body = fitted disk (immune to metal streaks); metal = bright components
    of the plain FBP inside the body; voids = dark regions of the
    artefact-reduced FBP, away from the body edge and from the metal."""
    from scipy.ndimage import gaussian_filter, binary_dilation
    n = rec.shape[0]
    yy, xx = np.mgrid[:n, :n]
    cx, cy = centre if centre is not None else ((n - 1) / 2, (n - 1) / 2)
    rr = np.hypot(xx - cx, yy - cy)
    if body_mask is None:
        body = rr <= R_px
        inner = rr <= R_px - margin
    else:
        from scipy.ndimage import binary_erosion
        body = body_mask
        inner = binary_erosion(body_mask, iterations=margin)

    if metal_thr is None:
        metal_thr = threshold_multiotsu(rec[body], classes=3)[1]
    lab, k = label(body & (rec > metal_thr))
    metal = np.zeros_like(body)
    for l in range(1, k + 1):
        if (lab == l).sum() >= metal_min:
            metal |= lab == l
    metal = binary_fill_holes(metal)
    near_metal = binary_dilation(metal, iterations=3)

    # Voids are judged against the LOCAL polymer level and must be round:
    # metal streaks are long and thin, and artefact reduction leaves slow
    # shading. Candidates come from the artefact-reduced FBP (drop of
    # 1 - void_frac) and from the plain FBP (stricter drop of 0.5), because
    # the interpolation of the metal trace can also blur voids near the metal.
    from scipy.ndimage import median_filter
    from skimage.measure import regionprops

    sm = lambda im: gaussian_filter(im, smooth) if smooth else im
    lvl_of = lambda im: float(np.median(im[inner & ~near_metal]))
    poly_level = lvl_of(sm(rec_mar))

    # relative darkness against the local polymer level, at two window sizes
    # (a small window misses large voids, a large one merges streaks)
    def local_level(im, lvl, size):
        """Median background on a 4x coarser grid (fast), back to full size."""
        from scipy.ndimage import zoom
        small = median_filter(np.where(body, im, lvl)[::4, ::4], size=max(3, size // 4))
        return zoom(small, 4, order=1)[:n, :n]

    def contrast(im, size):
        im = sm(im)
        lvl = lvl_of(im)
        return (local_level(im, lvl, size) - im) / lvl

    sizes = sorted({45, int(bg_size)})
    con = {(nm, z): contrast(im, z) for nm, im in (("mar", rec_mar), ("fbp", rec))
           for z in sizes}
    drop = {"mar": 1 - void_frac, "fbp": 0.5}
    lab, _ = label(np.any([inner & ~near_metal & (c > drop[nm])
                           for (nm, z), c in con.items()], axis=0))

    comps = []
    if void_xy and void_round:
        # Round voids located in the PLAIN FBP: artefact reduction smears voids
        # that lie on metal streaks, the plain reconstruction keeps their shape.
        # Centre = darkest point of the smoothed local contrast near the seed;
        # radius = given, or the half-depth radius of the radial contrast profile
        # (for a blurred disk the half-maximum falls at the true edge).
        wkey = min(sizes, key=lambda z: abs(z - void_window))
        if void_window not in sizes:
            for nm_, im_ in (("mar", rec_mar), ("fbp", rec)):
                con[(nm_, void_window)] = contrast(im_, void_window)
            wkey = void_window
        cf = gaussian_filter(con[("fbp", wkey)], 1.0)
        # a void is dark in BOTH images; the dark undershoot next to the metal
        # in the plain FBP is removed by artefact reduction, so it is excluded
        mar_dark = gaussian_filter(con[("mar", wkey)], 1.0) > 0.1
        voids = np.zeros((n, n), np.int32)
        for i, seed in enumerate(void_xy, 1):
            x, y = seed[0], seed[1]
            win = (np.hypot(xx - x, yy - y) <= 8) & ~near_metal
            j = np.argmax(np.where(win, cf, -np.inf))
            vy, vx = divmod(j, n)
            vx0, vy0 = vx, vy                       # the region stays near this point
            d0 = np.hypot(xx - vx0, yy - vy0)
            # first the region that is dark in both images; if the artefact
            # reduction has filled the void in (it lies on a strong streak),
            # fall back to the plain FBP alone, closer to the seed
            ks = seed_reach / 25.0                  # 1 for the default reach
            for use_mar, reach in ((True, seed_reach), (False, 15 * ks)):
                vx, vy = vx0, vy0
                r = float("nan")
                reg = None
                for _ in range(3):
                    d = np.hypot(xx - vx, yy - vy)
                    base = np.median(cf[(d >= 18 * ks) & (d < 26 * ks) & ~near_metal])
                    peak = cf[vy, vx]
                    half = ((cf - base > 0.5 * (peak - base)) & (d0 <= reach) & ~near_metal)
                    if use_mar:
                        half &= mar_dark
                    lab_h, _ = label(half)
                    kk = lab_h[vy0, vx0] if lab_h[vy0, vx0] else lab_h[vy, vx]
                    if kk == 0:
                        break
                    reg_new = lab_h == kk
                    if reg is not None and (reg_new == reg).all():
                        break
                    reg = reg_new
                    ys_, xs_ = np.nonzero(reg)
                    vx, vy = int(round(xs_.mean())), int(round(ys_.mean()))
                    r = float(np.sqrt(reg.sum() / np.pi))
                if np.isfinite(r) and r >= 2 and cf[vy, vx] < min_depth:
                    r = float("nan")             # too shallow: noise, not a void
                if np.isfinite(r) and r >= 2:
                    if not use_mar:
                        print(f"  note: void seed ({x:.0f}, {y:.0f}) is not dark after artefact "
                              f"reduction; region taken from the plain FBP alone (<= {reach} px)")
                    break
            if len(seed) > 2:
                r = seed[2]
            if not np.isfinite(r) or r < 2:
                print(f"  WARNING: void seed ({x:.0f}, {y:.0f}): no void found in the plain FBP "
                      f"(depth < {min_depth:.2f} of the polymer level or too small); skipped")
                continue
            if void_shape == "region" and reg is not None and len(seed) <= 2:
                # the measured half-depth region itself (irregular printed voids)
                vm = binary_fill_holes(reg) & inner & ~metal
                ys_, xs_ = np.nonzero(vm)
                ev = np.linalg.eigvalsh(np.cov(np.vstack([xs_, ys_]))) if len(xs_) > 3 else [1, 1]
                asp = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
                shape_txt = f", shape: measured region, aspect {asp:.2f}"
                if asp > max_aspect:
                    # a region this elongated follows a metal streak through the
                    # void; keep its centre and area, but as a disk
                    # the void is the largest disk inscribed in the region; the
                    # streak is thinner than the void, so it does not enlarge it
                    from scipy.ndimage import distance_transform_edt
                    dt = distance_transform_edt(binary_fill_holes(reg))
                    jj = np.argmax(dt)
                    vy, vx = divmod(jj, n)
                    r = float(dt[vy, vx]) + 0.5
                    vm = (np.hypot(xx - vx, yy - vy) <= r) & inner & ~metal
                    shape_txt = (f", shape: inscribed disk (measured region had aspect {asp:.2f} "
                                 f"> {max_aspect:g}, i.e. it followed a streak)")
            else:
                vm = (np.hypot(xx - vx, yy - vy) <= r) & inner & ~metal
                shape_txt = ", shape: disk"
            voids[vm] = i
            print(f"  void {i}: centre ({vx}, {vy}), radius {r:.1f} px{shape_txt}, "
                  f"({'given' if len(seed) > 2 else 'half-depth area in plain FBP'}), "
                  f"depth {cf[vy, vx]:.2f} of the polymer level")
        return dict(metal=metal, polymer=body & ~metal & (voids == 0), support=body,
                    voids=voids, poly_level=poly_level, metal_thr=float(metal_thr))
    if void_xy:
        for (x, y, *_) in void_xy:
            l = lab[int(round(y)), int(round(x))]
            if l == 0:
                print(f"  WARNING: void seed ({x:.0f}, {y:.0f}) is not in a dark region; "
                      f"try a higher --void-frac")
                continue
            # a seed only claims the dark region close to it, so that a void
            # lying on a metal streak does not take the whole streak with it
            comps.append((lab == l) & (np.hypot(xx - x, yy - y) <= seed_r))
    else:
        for (nm, z), c in con.items():
            d = binary_opening(inner & ~near_metal & (c > drop[nm]), iterations=1)
            l2, _ = label(d)
            for rp in regionprops(l2):
                m = l2 == rp.label
                # a void stays dark after metal artefact reduction, a streak does not
                mar_dark = max(con[("mar", z)][m].mean() for z in sizes)
                if (void_min <= rp.area <= void_max and rp.solidity > 0.85
                        and rp.eccentricity < 0.8 and mar_dark > 0.5 * drop["mar"]):
                    for i, cm in enumerate(comps):
                        if (cm & m).any():
                            comps[i] = cm | m
                            break
                    else:
                        comps.append(m)
        # with a known number of voids keep the darkest ones in both images
        if expect and len(comps) > expect:
            score = [max(con[("mar", z)][m].mean() for z in sizes) +
                     max(con[("fbp", z)][m].mean() for z in sizes) for m in comps]
            keep = np.argsort(score)[::-1][:expect]
            print(f"  {len(comps)} void candidates, kept the {expect} darkest "
                  f"(scores {', '.join(f'{x:.2f}' for x in sorted(score, reverse=True))})")
            comps = [comps[i] for i in sorted(keep)]

    # each void grown to its half-depth contour in the artefact-reduced FBP,
    # so that its size does not depend on the detection threshold
    im = sm(rec_mar)
    local = local_level(im, poly_level, bg_size)
    voids = np.zeros((n, n), np.int32)
    for i, m in enumerate(comps, 1):
        roi = binary_dilation(m, iterations=8) & inner & ~metal
        depth = local[m].mean() - im[m].min()
        grown = roi & (im < local - 0.5 * depth)
        gl, _ = label(grown)
        ids = np.unique(gl[m & grown])
        ids = ids[ids > 0]
        if len(ids) and void_xy:
            # seeded void: keep only the half-depth region, so that streak
            # pixels inside the seed radius are not counted as void
            voids[binary_fill_holes(np.isin(gl, ids))] = i
        else:
            voids[binary_fill_holes(np.isin(gl, ids) | m) if len(ids) else m] = i
    return dict(metal=metal, polymer=body & ~metal & (voids == 0), support=body,
                voids=voids, poly_level=poly_level, metal_thr=float(metal_thr))


def make_twin(seg, mu_poly=0.5, metal_ratio=48.5):
    mu = np.zeros(seg["support"].shape, np.float32)
    mu[seg["support"]] = mu_poly
    mu[seg["metal"]] = mu_poly * metal_ratio
    mu[seg["voids"] > 0] = 0.0
    return mu


# ------------------------------------------------------------ 5. V matrices

def per_projection_transmission(L36):
    """Same normalisation as the simulated network inputs: exp(-L / max L)."""
    return np.exp(-L36 / (L36.max(axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def v_measured(trans36, defect_mask, metal_map):
    """V(d, a) on measured profiles; footprints and metal shadow from the twin."""
    ids = sorted(int(d) for d in np.unique(defect_mask) if d > 0)
    V = np.zeros((len(ids), ACTION_SIZE), np.float32)
    for a in range(ACTION_SIZE):
        ang = ANGLES_RANGE[a]
        mp = generate_sinogram_transmission(metal_map.astype(np.float32), [ang])[0]
        metal_binary = mp < 1
        dist_map = distance_transform_edt(~metal_binary)
        sinos = {d: generate_sinogram_raw((defect_mask == d).astype(np.float32),
                                          [ang])[0] for d in ids}
        for i, d in enumerate(ids):
            V[i, a] = _defect_visibility_single(trans36[a], sinos[d], metal_binary,
                                                dist_map, sinos, d)
    return V


# -------------------------------------------------------------- 6. scoring

def score_sets(D, scout, sets):
    base = D[:, [scout]].max(axis=1, keepdims=True)
    best = np.maximum(D[:, sets].max(axis=2), base)
    return 0.7 * best.min(axis=0) + 0.3 * best.mean(axis=0)


def evaluate_scouts(V, sels):
    """Efficiency of every method for each scout, against the optimum of V."""
    rows = []
    for sc in range(ACTION_SIZE):
        rem = [a for a in range(ACTION_SIZE) if a != sc]
        combos = np.array(list(itertools.combinations(rem, 3)))
        S = score_sets(V, sc, combos)
        opt = float(S.max())
        if opt <= 0:
            continue
        r = {"scout_deg": float(ANGLES_DEG[sc]), "optimum": opt,
             "random_mean": float(S.mean() / opt),
             "optimum_set_deg": [float(ANGLES_DEG[a]) for a in combos[int(S.argmax())]]}
        for name, off in FIXED.items():
            t = np.array([[(sc + o) % ACTION_SIZE for o in off]])
            r[name] = float(score_sets(V, sc, t)[0] / opt)
        for tag, sel in sels.items():
            if sel is not None:
                t = np.array([sorted(sel[sc])])
                r[tag] = float(score_sets(V, sc, t)[0] / opt)
                r[tag + " set_deg"] = [float(ANGLES_DEG[a]) for a in sorted(sel[sc])]
        rows.append(r)
    return rows


def summarise(rows, methods):
    out = {}
    ref = np.array([r[REF] for r in rows])
    for m in methods:
        if m not in rows[0]:
            continue
        e = np.array([r[m] for r in rows])
        d = e - ref
        res = {"mean": float(e.mean()), "median": float(np.median(e)),
               "min": float(e.min()), "share_ge_95pct": float((e >= 0.95).mean())}
        if m != REF:
            rng = np.random.default_rng(0)
            bs = rng.choice(d, size=(10000, len(d))).mean(1)
            res["delta_vs_ref"] = float(d.mean())
            res["delta_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["wins_vs_ref"] = int((d > 1e-9).sum())
            res["losses_vs_ref"] = int((d < -1e-9).sum())
            res["p_wilcoxon_greater"] = (float(stats.wilcoxon(e, ref, alternative="greater").pvalue)
                                         if np.any(d != 0) else float("nan"))
        out[m] = res
    return out


# ----------------------------------------------------------------- figures

def fig_slice(rec, rec_mar, seg, twin, path):
    fig, ax = plt.subplots(1, 4, figsize=(15, 4))
    ax[0].imshow(rec, cmap="gray"); ax[0].set_title("FBP of measured slice")
    lo, hi = np.percentile(rec_mar[seg["support"]], [1, 99])
    ax[1].imshow(rec_mar, cmap="gray", vmin=lo, vmax=hi)
    ax[1].set_title("FBP after metal artefact reduction")
    ov = np.zeros(rec.shape + (3,))
    ov[seg["polymer"]] = (0.75, 0.8, 0.9)
    ov[seg["metal"]] = (0.15, 0.15, 0.2)
    ov[seg["voids"] > 0] = (0.85, 0.25, 0.2)
    ax[2].imshow(ov); ax[2].set_title(f"segmentation ({seg['voids'].max()} voids)")
    for d in range(1, seg["voids"].max() + 1):
        yy, xx = np.nonzero(seg["voids"] == d)
        ax[2].text(xx.mean() + 14, yy.mean(), f"{d} ({xx.mean():.0f},{yy.mean():.0f})",
                   color="crimson", fontsize=8)
    ax[3].imshow(twin, cmap="gray"); ax[3].set_title("digital twin")
    for a in ax:
        a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_inputs(tr_real, tr_twin, corr, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].imshow(tr_real, aspect="auto", cmap="gray"); ax[0].set_title("measured raw scouts, 36 x 512")
    ax[1].imshow(tr_twin, aspect="auto", cmap="gray"); ax[1].set_title("twin, 36 x 512")
    for a in ax[:2]:
        a.set_xlabel("detector bin"); a.set_ylabel("angle index")
    ax[2].plot(ANGLES_DEG, corr, "o-", ms=3)
    ax[2].set_xlabel("angle [deg]"); ax[2].set_ylabel("Pearson r, measured vs twin")
    ax[2].set_ylim(min(0.9, corr.min() - 0.01), 1.0); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_vmats(Vt, Vm, rho, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.45 * len(Vt) + 2.4),
                           gridspec_kw={"wspace": 0.4})
    vmax = np.log10(1 + max(Vt.max(), Vm.max()))
    for a, V, t in ((ax[0], Vt, "V on twin projections"), (ax[1], Vm, "V on measured profiles")):
        im = a.imshow(np.log10(1 + V), aspect="auto", cmap="viridis", vmin=0, vmax=vmax,
                      extent=[-2.5, 177.5, len(V) + 0.5, 0.5])
        a.set_xlabel("angle [deg]"); a.set_title(t)
        a.set_yticks(range(1, len(V) + 1))
    ax[0].set_ylabel("defect")
    ax[1].set_yticklabels([f"{i + 1}  rho={r:+.2f}" for i, r in enumerate(rho)])
    fig.colorbar(im, ax=ax, shrink=0.8, label="log10(1 + V)")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_scouts(rows, methods, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = [r["scout_deg"] for r in rows]
    for m in methods:
        if m in rows[0]:
            ax.plot(x, [100 * r[m] for r in rows], "o-", ms=3, label=m)
    ax.set_xlabel("scout angle [deg]"); ax.set_ylabel("efficiency [% of optimum]")
    ax.set_ylim(0, 102); ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# -------------------------------------------------------------- main loop

def process_slice(L_fan, betas, a, models, tag, outdir, true_V=None):
    print(f"\n=== slice {tag} ===")
    sdd, sod, c0, sigma, err = resolve_geometry(L_fan, betas, a)
    print(f"  SDD {sdd:.0f} mm, SOD {sod:.0f} mm (M = {a.mag:g}); centre of rotation: column {c0:.1f} (detector centre "
          f"{(L_fan.shape[1] - 1) / 2:.1f}), sigma = {sigma:+d}, "
          f"mirror mismatch = {err:.4f}")

    circ = object_circle(L_fan, betas, a.pitch, sod, sdd, c0, sigma)
    D_obj = 2 * circ["R"]
    print(f"  object outline from the sinogram: diameter {D_obj:.2f} mm "
          f"(width spread {circ['width_spread']:.2f} mm), "
          f"{np.hypot(circ['x0'], circ['y0']):.2f} mm off the rotation axis "
          f"-> re-centred (fit residual {circ['centre_rms']:.3f} mm)")

    # The sinogram outline only sets the first guess. Diameter and centre are
    # then refined from the artefact-reduced reconstruction, which is not
    # disturbed by metal shadows or detector glare at the object edge: the
    # reconstructed body is projected back and its centre in every projection
    # gives the remaining shift.
    th_fine = np.linspace(0, np.pi, N_PAR, endpoint=False)
    step = N_PAR // ACTION_SIZE
    shift = shift_of(circ, th_fine)
    n = IMAGE_SIZE
    yy, xx = np.mgrid[:n, :n]
    for it in range(6):
        k = (a.px_um / 1000.0 if a.px_um else D_obj / (a.fill * n))   # mm per simulation pixel
        s_grid = (np.arange(n) - (n - 1) / 2) * k
        P = rebin(L_fan, betas, a.pitch, sod, sdd, c0, sigma, th_fine, s_grid, shift) * k
        rec = fbp_parallel(P, th_fine)
        seg0 = segment(rec, rec, 0.5 * n - 2, a.metal_thr, a.metal_min,
                       a.void_frac, None, a.void_min, a.void_max)
        rec_mar = fbp_parallel(li_mar(P, th_fine, seg0["metal"]), th_fine)
        R_img, centre = body_radius(rec_mar)
        off = np.hypot(centre[0] - (n - 1) / 2, centre[1] - (n - 1) / 2)
        D_new = 2 * R_img * k
        print(f"  pass {it + 1}: diameter {D_new:.2f} mm, body centre {off:.1f} px "
              f"from the grid centre")
        if off < 1.0 and (a.px_um or abs(D_new - D_obj) < 0.01 * D_obj):
            break
        disk_m = np.hypot(xx - centre[0], yy - centre[1]) <= R_img
        pr = fp_parallel(disk_m.astype(np.float32), th_fine)
        c_px = (pr * np.arange(n)).sum(1) / np.maximum(pr.sum(1), 1e-6) - (n - 1) / 2
        shift = shift + c_px * k
        D_obj = D_new
    R_px = D_obj / 2 / k
    L36 = P[::step]                                 # exactly ANGLES_RANGE
    print(f"  object diameter {D_obj:.2f} mm, {k * 1000:.1f} um per simulation pixel, "
          f"fill {2 * R_px / IMAGE_SIZE:.2f}")
    body_mask = None
    if a.body == "ellipse":
        el = body_ellipse(rec_mar, centre)
        body_mask = el["mask"]
        print(f"  elliptical body: axes {2 * el['a'] * k:.2f} x {2 * el['b'] * k:.2f} mm "
              f"({el['a']:.0f} x {el['b']:.0f} px semi-axes), long axis at {el['angle']:.1f} deg")
    seg = segment(rec, rec_mar, R_px, a.metal_thr, a.metal_min, a.void_frac,
                  a.void_xy, a.void_min, a.void_max, bg_size=a.bg_size,
                  expect=a.expect_voids, centre=centre, body_mask=body_mask,
                  seed_r=a.seed_r, void_round=a.void_round, void_shape=a.void_shape,
                  min_depth=a.min_depth, max_aspect=a.max_aspect,
                  seed_reach=a.seed_reach, void_window=a.void_window)
    n_def = int(seg["voids"].max())
    mu_meas = (np.median(rec[seg["metal"]]) / seg["poly_level"]
               if seg["metal"].any() else float("nan"))
    print(f"  metal threshold {seg['metal_thr']:.4f}, metal {seg['metal'].mean() * 100:.2f} % "
          f"of pixels; {n_def} voids at (x, y) = "
          + ", ".join(f"({np.nonzero(seg['voids'] == d)[1].mean():.0f}, "
                      f"{np.nonzero(seg['voids'] == d)[0].mean():.0f})"
                      for d in range(1, n_def + 1))
          + f"; metal/polymer in FBP {mu_meas:.1f}")
    for k, (ang, length, cx_, cy_) in enumerate(insert_angles(seg["metal"]), 1):
        dev = (ang + 45) % 90 - 45
        print(f"  insert {k}: angle {ang:.1f} deg (convention of design_phantoms.py --rots: "
              f"0 = horizontal, 90 = vertical), {dev:+.1f} deg from the nearest axis, "
              f"length {length:.0f} px, centre ({cx_:.0f}, {cy_:.0f})")
    fig_slice(rec, rec_mar, seg, make_twin(seg, metal_ratio=mu_meas if np.isfinite(mu_meas) else 48.5),
              os.path.join(outdir, f"{tag}_slice.png"))
    if n_def == 0:
        print("  no voids found: give --void-xy seeds or change thresholds")
        return None
    if a.expect_voids and n_def != a.expect_voids:
        print(f"  WARNING: expected {a.expect_voids} voids, found {n_def}")
    # by default the twin uses the metal/polymer ratio seen in the measured
    # FBP, so that its profiles are comparable with the measured ones
    ratio = a.metal_ratio or (mu_meas if np.isfinite(mu_meas) else 48.5)
    twin = make_twin(seg, metal_ratio=ratio)

    # Q1: inputs. The network gets the RAW scout projection (one fan-beam
    # projection, no rebinning); the rebinned profiles are kept as a check.
    L36_raw, raw_idx = raw_profiles(L_fan, betas, a.pitch, sod, sdd, s_grid)
    tr_raw = per_projection_transmission(L36_raw * k)
    tr_real = per_projection_transmission(L36)
    corr_raw = np.array([np.corrcoef(tr_raw[i], tr_real[i])[0, 1] for i in range(ACTION_SIZE)])
    print(f"  raw scout vs rebinned profile:             r = {corr_raw.min():.4f}..{corr_raw.max():.4f}, "
          f"median {np.median(corr_raw):.4f}")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax_, i in zip(axs, np.argsort(corr_raw)[:3]):
        ax_.plot(tr_raw[i], label="raw scout"); ax_.plot(tr_real[i], label="rebinned", alpha=.7)
        ax_.set_title(f"{ANGLES_DEG[i]:.0f} deg, r = {corr_raw[i]:.3f}"); ax_.set_xlabel("bin")
    axs[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{tag}_raw_vs_rebinned.png"), dpi=130); plt.close(fig)
    tr_twin = np.stack([generate_sinogram_transmission(twin, [ANGLES_RANGE[i]])[0]
                        for i in range(ACTION_SIZE)])
    L_rec = np.stack([generate_sinogram_raw(rec.astype(np.float32), [ANGLES_RANGE[i]])[0]
                      for i in range(ACTION_SIZE)])
    corr_in = np.array([np.corrcoef(tr_raw[i], tr_twin[i])[0, 1] for i in range(ACTION_SIZE)])
    corr_align = np.array([np.corrcoef(L36[i], L_rec[i])[0, 1] for i in range(ACTION_SIZE)])
    print(f"  alignment (measured L vs reprojected FBP): r = {corr_align.min():.4f}..{corr_align.max():.4f}")
    print(f"  Q1 inputs (raw scout vs twin profile):     r = {corr_in.min():.4f}..{corr_in.max():.4f}, "
          f"median {np.median(corr_in):.4f}")

    # Q2: visibility
    metal_map = seg["metal"]
    V_twin = visibility_matrix(twin, seg["voids"], metal_map)
    V_meas = v_measured(tr_real, seg["voids"], metal_map)
    rho = np.array([stats.spearmanr(V_twin[i], V_meas[i])[0] if V_twin[i].std() > 0 else np.nan
                    for i in range(n_def)])
    print("  Q2 V per defect (Spearman V_meas vs V_twin over 36 angles): "
          + ", ".join(f"{r:+.2f}" for r in rho))
    print("     best angle per defect, twin / measured: "
          + ", ".join(f"{ANGLES_DEG[V_twin[i].argmax()]:.0f}/{ANGLES_DEG[V_meas[i].argmax()]:.0f}"
                      for i in range(n_def)))

    # Q3: selections
    sels = {}
    if models is not None:
        sels["VSR (raw scout)"] = select_all_scouts(models, tr_raw)
        sels["VSR (rebinned scout)"] = select_all_scouts(models, tr_real)
        sels["VSR (twin scout)"] = select_all_scouts(models, tr_twin)
        base = sels["VSR (raw scout)"]
        for other in ("VSR (rebinned scout)", "VSR (twin scout)"):
            o = sels[other]
            same = np.mean([set(base[x]) == set(o[x]) for x in range(ACTION_SIZE)])
            shared = np.mean([len(set(base[x]) & set(o[x])) for x in range(ACTION_SIZE)])
            print(f"  raw scout vs {other[5:-1]}: identical set for {same * 100:.0f} % of "
                  f"scouts, {shared:.2f} of 3 angles shared")

    methods = [*sels, *FIXED, "random_mean"]
    gts = {"V_meas": V_meas, "V_twin": V_twin}
    if true_V is not None:
        gts["V_true"] = true_V
    results = {}
    for gname, V in gts.items():
        rows = evaluate_scouts(V, sels)
        summ = summarise(rows, methods)
        results[gname] = {"per_scout": rows, "summary": summ}
        print(f"  Q3 efficiency against the optimum of {gname} (mean over {len(rows)} scouts):")
        for m, s in summ.items():
            extra = ""
            if "delta_vs_ref" in s:
                extra = (f"  vs {REF}: {s['delta_vs_ref'] * 100:+.1f} pp "
                         f"[{s['delta_ci95'][0] * 100:+.1f}, {s['delta_ci95'][1] * 100:+.1f}], "
                         f"wins {s['wins_vs_ref']}/{len(rows)}, p = {s['p_wilcoxon_greater']:.2g}")
            print(f"    {m:<22} {s['mean'] * 100:5.1f} %{extra}")
        fig_scouts(rows, methods[:-1], os.path.join(outdir, f"{tag}_efficiency_{gname}.png"))

    fig_inputs(tr_raw, tr_twin, corr_in, os.path.join(outdir, f"{tag}_inputs.png"))
    fig_vmats(V_twin, V_meas, rho, os.path.join(outdir, f"{tag}_vmatrix.png"))
    np.savez_compressed(os.path.join(outdir, f"{tag}_arrays.npz"),
                        rec=rec, rec_mar=rec_mar, twin=twin, voids=seg["voids"], metal=metal_map,
                        L36=L36, L36_raw=L36_raw, raw_proj_index=np.array(raw_idx),
                        tr_raw=tr_raw, tr_rebinned=tr_real, tr_twin=tr_twin,
                        V_twin=V_twin, V_meas=V_meas,
                        **{"sel_" + m.split("(")[1].split()[0]:
                           np.array([sels[m][x] for x in range(ACTION_SIZE)]) for m in sels})
    return {"geometry": {"sdd_mm": float(sdd), "sod_mm": float(sod), "c0": float(c0), "sigma": int(sigma), "mirror_mismatch": err,
                         "object_diameter_mm": D_obj, "mm_per_px": k,
                         "object_offset_mm": [circ["x0"], circ["y0"]]},
            "segmentation": {"n_voids": n_def, "metal_fraction": float(metal_map.mean()),
                             "metal_polymer_ratio_fbp": float(mu_meas),
                             "twin_metal_ratio": float(ratio)},
            "Q1_input_corr": {"min": float(corr_in.min()), "median": float(np.median(corr_in))},
            "raw_vs_rebinned_corr": {"min": float(corr_raw.min()),
                                     "median": float(np.median(corr_raw))},
            "alignment_corr_min": float(corr_align.min()),
            "Q2_spearman_per_defect": [float(r) for r in rho],
            "Q3": {g: r["summary"] for g, r in results.items()}}


def run(a):
    os.makedirs(a.out, exist_ok=True)
    models = load_vsr(a.models)
    if models is None:
        print("No --models given: the VSR rows are skipped, Q1 and Q2 still run.")

    print("Reading projections ...")
    raw = read_rows(a.proj, a.rows, a.row_avg, a.flip_lr)
    flat, dark = read_image(a.flat), read_image(a.dark)
    n_proj = len(next(iter(raw.values())))
    span = np.radians(a.scan_range)
    full = abs(a.scan_range - 360) < 1e-6
    betas = np.radians(a.angle_start) + a.direction * np.arange(n_proj) * span / (
        n_proj if full else n_proj - 1)
    if a.direction < 0:
        print("  note: direction -1 only mirrors the slice; the sign search absorbs it")
    if not full:
        raise SystemExit("fan-to-parallel rebinning needs a full 360 deg scan")
    print(f"  {n_proj} projections over {a.scan_range} deg, rows {a.rows}")

    centre_row = (a.n_rows - 1) / 2 if a.n_rows else None
    summary = {"args": {k: v for k, v in vars(a).items()}}
    for r in a.rows:
        if centre_row is not None:
            off = abs(r - centre_row) * a.pitch
            msg = (f"cone angle {np.degrees(np.arctan(off / a.sdd)):.2f} deg" if a.sdd
                   else f"{off:.1f} mm from the central row")
            warn = a.sdd and np.degrees(np.arctan(off / a.sdd)) > 1
            print(f"  row {r}: {msg}" +
                  ("  (WARNING: not a true slice, keep below ~1 deg)" if warn else ""))
        L_fan = to_line_integrals(raw[r], r, a.row_avg, flat, dark, a.air_cols,
                                  a.already_normalised)
        res = process_slice(L_fan, betas, a, models, f"row{r}", a.out)
        if res:
            summary[f"row{r}"] = res
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved figures, arrays and summary.json to {a.out}")


# --------------------------------------------------------------- self-test

def synthetic_phantom(seed=3):
    """Polymer body, two metal bars and three voids on the 512 grid."""
    from skimage.draw import disk, ellipse, polygon
    rng = np.random.default_rng(seed)
    mu = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
    voids = np.zeros_like(mu, np.int32)
    c = IMAGE_SIZE // 2
    rr, cc = disk((c, c), 190, shape=mu.shape)
    mu[rr, cc] = 0.5
    for (x, y, ang, w, h) in ((210, 300, 20, 18, 150), (330, 200, 100, 14, 120)):
        t = np.radians(ang)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        cor = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ R.T
        pr, pc = polygon(cor[:, 0] + x, cor[:, 1] + y, shape=mu.shape)
        mu[pr, pc] = 0.5 * 48.5
    for i, (x, y, r) in enumerate(((160, 190, 12), (300, 330, 9), (250, 140, 14)), 1):
        rr, cc = disk((x, y), r, shape=mu.shape)
        mu[rr, cc] = 0.0
        voids[rr, cc] = i
    return mu, voids


def selftest(a):
    """Synthetic fan-beam scan (M = 2, SDD 1000 mm, shifted rotation axis,
    object off the axis, strong metal) of a phantom with a known V matrix: checks rebinning, geometry estimation,
    reconstruction, segmentation and both V matrices."""
    os.makedirs(a.out, exist_ok=True)
    mu, voids = synthetic_phantom()
    metal = mu > 1.5
    true_V = visibility_matrix(mu, voids, metal)

    px = 0.1                                       # mm per phantom pixel
    # polymer 0.04 /mm, metal 30x (strong streaks), object 6 mm off the axis
    mu_phys = np.where(metal, 1.2, np.where(mu > 0, 0.04, 0.0)).astype(np.float32) * px
    mu_phys = np.roll(mu_phys, (40, -45), axis=(0, 1))
    sdd_true, mag, pitch, n_u, n_b = 1000.0, 2.0, 0.2, 1024, 720
    sod = sdd_true / mag
    cor_shift = 3.5                                # detector columns
    vg = astra.create_vol_geom(IMAGE_SIZE, IMAGE_SIZE)
    betas = np.linspace(0, 2 * np.pi, n_b, endpoint=False)
    pg = astra.create_proj_geom("fanflat", pitch / px, n_u, betas, sod / px,
                                (sdd_true - sod) / px)
    pg = astra.geom_postalignment(pg, cor_shift)
    pid = astra.create_projector("line_fanflat", pg, vg)
    sid, L = astra.create_sino(mu_phys, pid)
    astra.data2d.delete(sid); astra.projector.delete(pid)
    I = np.random.default_rng(1).poisson(5e4 * np.exp(-L)).astype(np.float64)

    if not a.models:
        ck = os.path.join(a.out, "random_init_vsr.pt")
        torch.manual_seed(0)
        torch.save({"model_state_dict": SetVisibilityRanker().state_dict(),
                    "geom_input": "fbp"}, ck)
        a.models = [ck]
        print("Self-test with an untrained network (plumbing only).")
    models = load_vsr(a.models)

    a.mag, a.pitch, a.expect_voids = mag, pitch, 3
    if a.sdd is None:
        print(f"true SDD {sdd_true:.0f} mm; the script estimates it (pass --sdd to fix it)")
    rows_body = np.flatnonzero((mu > 0).any(1))
    a.fill = (rows_body[-1] - rows_body[0] + 1) / IMAGE_SIZE
    L_fan = to_line_integrals(I, 0, 1, air_cols=a.air_cols)
    print(f"true centre of rotation: column {(n_u - 1) / 2 - cor_shift:.1f}")
    res = process_slice(L_fan, betas, a, models, "selftest", a.out, true_V=true_V)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    z = np.load(os.path.join(a.out, "selftest_arrays.npz"))
    for name in ("V_twin", "V_meas"):
        r = [max(stats.spearmanr(t, v)[0] for v in z[name]) for t in true_V]
        print(f"self-test: Spearman of each true V row with its best-matching "
              f"{name} row: " + ", ".join(f"{x:+.3f}" for x in r))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--proj", help="folder of TIFF or raw .uint16 projections (e.g. Zeiss "
                   "correctedXXX.uint16), multi-page TIFF or .npy stack")
    p.add_argument("--raw-shape", nargs=2, type=int, metavar=("ROWS", "COLS"),
                   help="size of headerless .uint16 images (default: square, from file size)")
    p.add_argument("--rows", type=int, nargs="+", help="detector row(s) through the voids")
    p.add_argument("--n-rows", type=int, default=2048,
                   help="number of detector rows (for the cone-angle check)")
    p.add_argument("--row-avg", type=int, default=5, help="rows averaged per slice")
    p.add_argument("--flip-lr", action="store_true", help="mirror detector columns")
    p.add_argument("--flat", help="flat-field image (TIFF)")
    p.add_argument("--dark", help="dark image (TIFF)")
    p.add_argument("--air-cols", type=int, default=40,
                   help="edge columns used as I0 when no flat is given")
    p.add_argument("--already-normalised", action="store_true",
                   help="projections are already I/I0")
    p.add_argument("--mag", type=float, default=2.0,
                   help="geometric magnification M = SDD / SOD")
    p.add_argument("--sdd", type=float, default=None,
                   help="source-detector distance [mm]; estimated from the data if omitted")
    p.add_argument("--pitch", type=float, default=0.2, help="detector pixel pitch [mm]")
    p.add_argument("--scan-range", type=float, default=360.0)
    p.add_argument("--angle-start", type=float, default=0.0)
    p.add_argument("--direction", type=int, default=1, choices=(1, -1))
    p.add_argument("--c0", type=float, default=None,
                   help="centre-of-rotation column (otherwise estimated)")
    p.add_argument("--sigma", type=int, default=None, choices=(1, -1))
    p.add_argument("--fill", type=float, default=0.80,
                   help="fraction of the 512 bins covered by the object "
                        "(simulated parts: 0.59-0.90)")
    p.add_argument("--body", choices=["disk", "ellipse"], default="disk",
                   help="body model: disk (cylinders) or ellipse fitted to the reconstruction")
    p.add_argument("--px-um", type=float, default=None,
                   help="fixed size of a simulation pixel [um] instead of --fill; "
                        "72.6 = scale of design_phantoms.py")
    p.add_argument("--metal-thr", type=float, default=None,
                   help="metal threshold in the FBP (default: multi-Otsu inside the body)")
    p.add_argument("--metal-min", type=int, default=30, help="min metal component [px]")
    p.add_argument("--void-frac", type=float, default=0.7,
                   help="void = darker than this fraction of the polymer level "
                        "in the artefact-reduced FBP")
    p.add_argument("--void-xy", type=lambda s: [tuple(map(float, t.split(",")))
                                                for t in s.split(";")],
                   default=None, help='void seeds in slice pixels, e.g. "200,310;256,180"; '
                   'with --void-round also "x,y,r" with a given radius')
    p.add_argument("--void-shape", choices=["disk", "region"], default="disk",
                   help="with --void-round: a disk of the measured radius, or the measured "
                        "half-depth region itself (for irregular voids)")
    p.add_argument("--seed-reach", type=float, default=25.0,
                   help="with --void-round: a seeded void extends at most this far from its "
                        "centre [px]; raise it (e.g. 45) for voids larger than ~2 mm")
    p.add_argument("--void-window", type=int, default=45,
                   help="with --void-round: window [px] of the local polymer level; must be "
                        "well over the void diameter (e.g. 121 for 3-5 mm voids)")
    p.add_argument("--max-aspect", type=float, default=3.0,
                   help="with --void-shape region: a region more elongated than this "
                        "follows a streak and is replaced by a disk of the same area")
    p.add_argument("--min-depth", type=float, default=0.15,
                   help="a seeded void must be at least this much darker than the local "
                        "polymer level in the plain FBP (fraction of the polymer level)")
    p.add_argument("--void-round", action="store_true",
                   help="seeded voids as disks located in the plain FBP (centre and "
                        "half-depth radius), not grown in the artefact-reduced FBP")
    p.add_argument("--seed-r", type=float, default=20,
                   help="a --void-xy seed claims dark pixels only within this radius [px]")
    p.add_argument("--bg-size", type=int, default=121,
                   help="window [px] of the local polymer level; must be > 2x the "
                        "largest void diameter")
    p.add_argument("--void-min", type=int, default=60, help="min void area [px]")
    p.add_argument("--void-max", type=int, default=4000, help="max void area [px]")
    p.add_argument("--expect-voids", type=int, default=None)
    p.add_argument("--metal-ratio", type=float, default=None,
                   help="metal/polymer attenuation in the twin (default: the "
                        "ratio measured in the FBP; training range was 40-57)")
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--out", default="real_val")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.raw_shape:
        RAW_SHAPE = tuple(args.raw_shape)
    if args.selftest:
        selftest(args)
    else:
        for req in ("proj", "rows"):
            if getattr(args, req) is None:
                p.error(f"--{req.replace('_', '-')} is required")
        run(args)
