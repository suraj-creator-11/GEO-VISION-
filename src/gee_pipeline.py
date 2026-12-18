"""
Google Earth Engine Pipeline (src/gee_pipeline.py):
Sentinel-2 L2A retrieval, SCL cloud/shadow/cirrus masking, median compositing,
spectral index calculation, raw pixel sampling, and rule-based change detection.
"""

from datetime import datetime, timezone
import ee
import pandas as pd
from src.config import OPTICAL_BANDS, FEATURE_BANDS


def mask_s2_scl_and_scale(image: ee.Image) -> ee.Image:
    """
    Mask clouds, cloud shadows, cirrus, and saturated/no-data pixels via Sentinel-2 SCL band,
    then scale optical reflectance bands by 1/10000.
    """
    scl = image.select("SCL")
    valid_mask = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
    )
    optical = image.select(OPTICAL_BANDS).divide(10000.0)
    return optical.updateMask(valid_mask).copyProperties(
        image, ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE"]
    )


def add_spectral_indices(image: ee.Image) -> ee.Image:
    """Compute NDVI, NDBI, and NBR bands and attach them to the composite image."""
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = image.normalizedDifference(["B11", "B8"]).rename("NDBI")
    nbr = image.normalizedDifference(["B8", "B12"]).rename("NBR")
    return image.addBands([ndvi, ndbi, nbr])


def _scl_observation_audit(raw_col: ee.ImageCollection, roi: ee.Geometry) -> dict:
    """Count clean vs masked (cloud, shadow, cirrus, saturated) pixel observations across scenes."""
    def _tag_obs(img: ee.Image) -> ee.Image:
        scl = img.select("SCL")
        return ee.Image.cat(
            [
                scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).rename("clean_valid"),
                scl.eq(8).Or(scl.eq(9)).rename("clouds"),
                scl.eq(3).rename("cloud_shadow"),
                scl.eq(10).rename("cirrus"),
                scl.eq(0).Or(scl.eq(1)).rename("nodata_saturated"),
            ]
        ).toFloat()

    counts = (
        raw_col.map(_tag_obs)
        .sum()
        .reduceRegion(reducer=ee.Reducer.sum(), geometry=roi, scale=40, maxPixels=1e8)
        .getInfo()
    )
    return {
        "Clean Valid": int(counts.get("clean_valid") or 0),
        "Clouds (Med/High)": int(counts.get("clouds") or 0),
        "Cloud Shadows": int(counts.get("cloud_shadow") or 0),
        "Thin Cirrus": int(counts.get("cirrus") or 0),
        "No-Data / Saturated": int(counts.get("nodata_saturated") or 0),
    }


def build_period_composite(
    roi: ee.Geometry,
    start_date: str,
    end_date: str,
    max_cloud_pct: float = 20.0,
) -> dict:
    """
    Retrieve Sentinel-2 L2A Harmonized scenes, log Kept vs Dropped scenes,
    mask clouds via SCL, build median composite, and compute spectral indices.
    """
    raw_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    total_scenes = raw_col.size().getInfo()
    if total_scenes == 0:
        raise ValueError(f"No Sentinel-2 L2A scenes found between {start_date} and {end_date}.")

    all_times = raw_col.aggregate_array("system:time_start").getInfo()
    all_clouds = raw_col.aggregate_array("CLOUDY_PIXEL_PERCENTAGE").getInfo()
    scene_records = []
    for t, c in zip(all_times, all_clouds):
        dt = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        c_val = round(float(c), 2)
        status = f"Kept (<= {max_cloud_pct}%)" if c_val <= max_cloud_pct else f"Dropped (> {max_cloud_pct}%)"
        scene_records.append({"Date": dt, "Cloud %": c_val, "IDA Filter Status": status})
    scenes_df = pd.DataFrame(scene_records).sort_values("Date").reset_index(drop=True)

    filtered_col = raw_col.filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
    kept_scenes = filtered_col.size().getInfo()

    if kept_scenes == 0:
        raise ValueError(
            f"All {total_scenes} Sentinel-2 scenes between {start_date} and {end_date} exceeded "
            f"{max_cloud_pct}% cloud cover. Increase Max Scene Cloud Cover % or widen dates."
        )

    scl_audit = _scl_observation_audit(filtered_col, roi)
    masked_col = filtered_col.map(mask_s2_scl_and_scale)
    composite = masked_col.median().clip(roi)
    composite = add_spectral_indices(composite)

    total_px_dict = (
        ee.Image.constant(1)
        .clip(roi)
        .reduceRegion(reducer=ee.Reducer.count(), geometry=roi, scale=20, maxPixels=1e8)
        .getInfo()
    )
    valid_px_dict = (
        composite.select("B4")
        .reduceRegion(reducer=ee.Reducer.count(), geometry=roi, scale=20, maxPixels=1e8)
        .getInfo()
    )
    total_px = total_px_dict.get("constant", 0) or 1
    valid_px = valid_px_dict.get("B4", 0) or 0

    return {
        "composite": composite,
        "total_scenes": total_scenes,
        "kept_scenes": kept_scenes,
        "dropped_scenes": total_scenes - kept_scenes,
        "scenes_df": scenes_df,
        "scl_audit": scl_audit,
        "valid_pixels": valid_px,
        "total_pixels": total_px,
        "valid_pixel_pct": round(100.0 * valid_px / total_px, 2),
    }


def compute_band_and_index_stats(composite: ee.Image, roi: ee.Geometry) -> pd.DataFrame:
    """Compute min, max, and mean for optical bands and spectral indices across the ROI."""
    reducer = ee.Reducer.minMax().combine(ee.Reducer.mean(), sharedInputs=True)
    stats = (
        composite.select(FEATURE_BANDS)
        .reduceRegion(reducer=reducer, geometry=roi, scale=20, maxPixels=1e8)
        .getInfo()
    )
    return pd.DataFrame(
        [
            {
                "Band / Index": b,
                "Min": round(float(stats.get(f"{b}_min") or 0.0), 4),
                "Mean": round(float(stats.get(f"{b}_mean") or 0.0), 4),
                "Max": round(float(stats.get(f"{b}_max") or 0.0), 4),
            }
            for b in FEATURE_BANDS
        ]
    )


def sample_raw_pixels(
    before_img: ee.Image,
    after_img: ee.Image,
    roi: ee.Geometry,
    num_pixels: int = 2500,
) -> pd.DataFrame:
    """Sample raw pixel feature vectors from Before & After composites for IDA cleaning & EDA."""
    b_prefixed = before_img.select(FEATURE_BANDS).rename([f"{b}_before" for b in FEATURE_BANDS])
    a_prefixed = after_img.select(FEATURE_BANDS).rename([f"{b}_after" for b in FEATURE_BANDS])
    stacked = b_prefixed.addBands(a_prefixed)
    fc = stacked.sample(region=roi, scale=20, numPixels=num_pixels, seed=42, geometries=False)
    features = fc.getInfo().get("features", [])
    return pd.DataFrame([f["properties"] for f in features])


def compute_change_layers_and_stats(
    before_img: ee.Image,
    after_img: ee.Image,
    roi: ee.Geometry,
    ndvi_thresh: float = 0.20,
    ndbi_thresh: float = 0.10,
    nbr_thresh: float = 0.15,
) -> dict:
    """Compute index differences (After - Before) and rule-based baseline change areas."""
    d_ndvi = after_img.select("NDVI").subtract(before_img.select("NDVI")).rename("dNDVI")
    d_ndbi = after_img.select("NDBI").subtract(before_img.select("NDBI")).rename("dNDBI")
    d_nbr = after_img.select("NBR").subtract(before_img.select("NBR")).rename("dNBR")

    veg_loss = d_ndvi.lt(-ndvi_thresh).rename("veg_loss")
    veg_gain = d_ndvi.gt(ndvi_thresh).rename("veg_gain")
    veg_stable = d_ndvi.abs().lte(ndvi_thresh).rename("veg_stable")
    built_growth = d_ndvi.lt(-ndvi_thresh).And(d_ndbi.gt(ndbi_thresh)).rename("built_growth")
    burn_scar = d_nbr.lt(-nbr_thresh).rename("burn_scar")

    pixel_ha = ee.Image.pixelArea().divide(10000.0)
    total_area_img = pixel_ha.updateMask(d_ndvi.mask()).rename("total_ha")

    area_stack = ee.Image.cat(
        [
            total_area_img,
            pixel_ha.updateMask(veg_loss).rename("veg_loss_ha"),
            pixel_ha.updateMask(veg_gain).rename("veg_gain_ha"),
            pixel_ha.updateMask(veg_stable).rename("veg_stable_ha"),
            pixel_ha.updateMask(built_growth).rename("built_growth_ha"),
            pixel_ha.updateMask(burn_scar).rename("burn_scar_ha"),
        ]
    )

    sums = area_stack.reduceRegion(
        reducer=ee.Reducer.sum(), geometry=roi, scale=20, maxPixels=1e9
    ).getInfo()

    total_ha = max(float(sums.get("total_ha") or 0.0), 1e-6)
    baseline_stats = {
        "total_valid_ha": round(total_ha, 2),
        "veg_loss_ha": round(float(sums.get("veg_loss_ha") or 0.0), 2),
        "veg_gain_ha": round(float(sums.get("veg_gain_ha") or 0.0), 2),
        "veg_stable_ha": round(float(sums.get("veg_stable_ha") or 0.0), 2),
        "built_growth_ha": round(float(sums.get("built_growth_ha") or 0.0), 2),
        "burn_scar_ha": round(float(sums.get("burn_scar_ha") or 0.0), 2),
    }
    for k in ["veg_loss", "veg_gain", "veg_stable", "built_growth", "burn_scar"]:
        baseline_stats[f"{k}_pct"] = round(100.0 * baseline_stats[f"{k}_ha"] / total_ha, 2)

    return {
        "dNDVI": d_ndvi,
        "dNDBI": d_ndbi,
        "dNBR": d_nbr,
        "veg_loss_mask": veg_loss.selfMask(),
        "veg_gain_mask": veg_gain.selfMask(),
        "built_growth_mask": built_growth.selfMask(),
        "burn_scar_mask": burn_scar.selfMask(),
        "baseline_stats": baseline_stats,
    }