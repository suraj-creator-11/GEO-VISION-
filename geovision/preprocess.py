"""Cloud masking and median compositing (mirrors the Earth Engine recipe in the review deck)."""
import warnings
import numpy as np
from .constants import SCL_INVALID, BANDS
from .data_model import Composite


def scl_valid(scl):
    return ~np.isin(scl, SCL_INVALID)


def median_composite(scenes, pixel_size, label="", year=0, min_obs=1, meta=None):
    """scenes: list of (bands(6,H,W), scl(H,W)). Returns Composite (median of clear observations)."""
    stack = np.stack([np.where(scl_valid(s)[None], b, np.nan) for b, s in scenes]).astype(np.float32)
    n_obs = np.sum(~np.isnan(stack[:, 2]), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    valid = n_obs >= min_obs
    med[:, ~valid] = np.nan
    return Composite(med.astype(np.float32), valid, pixel_size, label, year, n_obs, meta or {})


def quality_report(comp):
    return {
        "valid_pixel_pct": round(float(comp.valid.mean() * 100), 2),
        "mean_clear_observations": round(float(comp.n_obs.mean()), 2) if comp.n_obs is not None else None,
        "band_stats": {n: {"min": round(float(np.nanmin(b)), 4), "mean": round(float(np.nanmean(b)), 4),
                           "max": round(float(np.nanmax(b)), 4)} for n, b in zip(BANDS, comp.bands)},
    }
