"""Loading / saving composites. GeoTIFF support needs `rasterio` (optional)."""
import numpy as np
from .constants import DW_TO_GV
from .data_model import Composite


def save_npz(path, comp):
    np.savez_compressed(path, bands=comp.bands, valid=comp.valid, pixel_size=comp.pixel_size,
                        label=comp.label, year=comp.year)


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return Composite(z["bands"], z["valid"], float(z["pixel_size"]), str(z["label"]), int(z["year"]))


def load_geotiff(path, year=0, label=""):
    """6-band GeoTIFF (B2,B3,B4,B8,B11,B12 as 0-1 reflectance, NaN/0-filled where masked)."""
    try:
        import rasterio
    except ImportError as e:
        raise ImportError("GeoTIFF input needs rasterio: pip install rasterio") from e
    with rasterio.open(path) as ds:
        arr = ds.read().astype(np.float32)
        px = abs(ds.transform.a)
    if arr.shape[0] < 6:
        raise ValueError(f"{path}: expected 6 bands (B2,B3,B4,B8,B11,B12), got {arr.shape[0]}")
    arr = arr[:6]
    if np.nanmax(arr) > 1.5:                      # DN (0-10000) -> reflectance
        arr = arr / 10000.0
    valid = np.all(np.isfinite(arr), axis=0) & (arr.sum(axis=0) > 0)
    arr[:, ~valid] = np.nan
    return Composite(arr, valid, float(px), label or str(year), year, valid.astype(np.int16), {"source": str(path)})


def load_labels_geotiff(path, dynamic_world=True):
    """Single-band label raster. Dynamic World codes are mapped to GeoVision classes."""
    import rasterio
    with rasterio.open(path) as ds:
        lab = ds.read(1)
    if dynamic_world:
        out = np.full(lab.shape, 255, np.uint8)
        for k, v in DW_TO_GV.items():
            out[lab == k] = v
        return out
    return lab.astype(np.uint8)
