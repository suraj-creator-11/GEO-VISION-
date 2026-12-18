"""Spectral indices (inputs are reflectance 0-1, band stack in constants.BANDS order)."""
import numpy as np
from .constants import BIDX


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def band(stack, name):
    return stack[BIDX[name]]


def ndvi(stack):
    """(NIR - Red) / (NIR + Red)"""
    return _nd(band(stack, "B8"), band(stack, "B4"))


def ndbi(stack):
    """(SWIR1 - NIR) / (SWIR1 + NIR)"""
    return _nd(band(stack, "B11"), band(stack, "B8"))


def nbr(stack):
    """(NIR - SWIR2) / (NIR + SWIR2)"""
    return _nd(band(stack, "B8"), band(stack, "B12"))


def all_indices(stack):
    return {"ndvi": ndvi(stack), "ndbi": ndbi(stack), "nbr": nbr(stack)}


def feature_stack(stack):
    """Per-pixel feature vector from the review deck: B4, B8, B11, B12, NDVI, NDBI, NBR -> (H, W, 7)."""
    idx = all_indices(stack)
    f = [band(stack, "B4"), band(stack, "B8"), band(stack, "B11"), band(stack, "B12"),
         idx["ndvi"], idx["ndbi"], idx["nbr"]]
    return np.stack(f, axis=-1).astype(np.float32)
