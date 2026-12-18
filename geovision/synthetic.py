"""Synthetic Sentinel-2-like scene pair (offline demo / tests).

NOT real data. It simulates a Bengaluru-style urban fringe: a city core in the south-west that grows
between two dry seasons, a new tech-park block, a cleared patch, a lake, plus several noisy scenes with
random clouds per window so the masking + median compositing code is exercised for real.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from .constants import VEG, BUILT, WATER, BARE
from .preprocess import median_composite

# reflectance per class: B2, B3, B4, B8, B11, B12
SPECTRA = {
    VEG:   [0.04, 0.07, 0.04, 0.38, 0.18, 0.08],
    BUILT: [0.12, 0.13, 0.15, 0.21, 0.27, 0.23],
    WATER: [0.06, 0.07, 0.05, 0.03, 0.01, 0.01],
    BARE:  [0.14, 0.17, 0.20, 0.27, 0.36, 0.30],
}


def _smooth(rng, n, sigma):
    f = gaussian_filter(rng.normal(size=(n, n)), sigma)
    return (f - f.mean()) / f.std()


def make_truth(n=256, seed=7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    n1, n2 = _smooth(rng, n, 25), _smooth(rng, n, 12)
    t1 = np.full((n, n), VEG, np.uint8)
    t1[n1 > 1.0] = BARE
    t1[(yy > 150) & (yy < 190) & (xx > 100) & (xx < 140)] = BARE            # patch that regrows
    d = np.hypot(yy - n, xx)                                                  # distance from SW corner
    t1[((yy % 40 < 2) | (xx % 40 < 2)) & (d < 140)] = BUILT                  # road grid
    t1[d + 10 * n2 < 70] = BUILT                                              # city core
    lake = np.hypot(yy - 70, xx - 60) + 5 * n2 < 22
    t1[lake] = WATER
    t2 = t1.copy()
    t2[(d + 22 * n2 < 108) & (t1 != WATER)] = BUILT                          # city sprawls outwards
    t2[(yy > 55) & (yy < 100) & (xx > 150) & (xx < 215)] = BUILT             # new tech park
    t2[(yy > 150) & (yy < 190) & (xx > 100) & (xx < 140)] = VEG              # regrowth
    t2[(yy > 130) & (yy < 175) & (xx > 170) & (xx < 220)] = BARE             # clearing
    t2[lake] = WATER
    return t1, t2


def render_scene(truth, rng, cloud_frac=0.08):
    n = truth.shape[0]
    bands = np.zeros((6, n, n), np.float32)
    for c, spec in SPECTRA.items():
        m = truth == c
        for b in range(6):
            bands[b][m] = spec[b]
    bands *= (1 + 0.15 * _smooth(rng, n, 3))[None]
    bands *= rng.uniform(0.96, 1.04)                                          # scene gain
    bands += rng.normal(0, 0.015, bands.shape).astype(np.float32)
    scl = np.full((n, n), 4, np.uint8)
    cl = gaussian_filter(rng.normal(size=(n, n)), 14)
    cl = cl > np.quantile(cl, 1 - cloud_frac)
    bands[:, cl] = 0.35 + rng.normal(0, 0.02, (6, int(cl.sum())))
    scl[cl] = 9
    return np.clip(bands, 0.001, 1), scl


def make_demo(n=256, n_scenes=4, seed=7, pixel_size=10.0):
    t1, t2 = make_truth(n, seed)
    rng = np.random.default_rng(seed + 1)
    c1 = median_composite([render_scene(t1, rng) for _ in range(n_scenes)], pixel_size,
                          "Jan-Mar (before)", 2019, meta={"source": "synthetic"})
    c2 = median_composite([render_scene(t2, rng) for _ in range(n_scenes)], pixel_size,
                          "Jan-Mar (after)", 2025, meta={"source": "synthetic"})
    return c1, c2, t1, t2
