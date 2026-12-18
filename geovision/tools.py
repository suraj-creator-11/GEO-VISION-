"""Executable analysis operations. The agent plans over these; each declares what it needs."""
import numpy as np
from . import analytics as an
from . import classifier as clf
from .constants import VEG, BUILT, CLASS_NAMES
from .indices import all_indices
from .preprocess import quality_report

TOOLS = {}


def tool(name, requires=(), doc=""):
    def deco(fn):
        TOOLS[name] = {"fn": fn, "requires": tuple(requires), "doc": doc}
        return fn
    return deco


@tool("data_quality", doc="Valid-pixel share and band statistics for both composites")
def data_quality(ctx):
    ctx.evidence["data_quality"] = {"before": quality_report(ctx.c1), "after": quality_report(ctx.c2)}
    h, w = ctx.c1.shape
    ctx.evidence["meta"] = {
        "location": ctx.location, "year_before": ctx.c1.year, "year_after": ctx.c2.year,
        "pixel_size_m": ctx.px, "image_size_px": [h, w],
        "area_analysed_ha": round(an.ha(ctx.valid.sum(), ctx.px), 2),
        "data_source": ctx.c1.meta.get("source", "sentinel-2"),
    }


@tool("compute_indices", doc="NDVI, NDBI, NBR for both dates")
def compute_indices(ctx):
    ctx.arrays["idx1"], ctx.arrays["idx2"] = all_indices(ctx.c1.bands), all_indices(ctx.c2.bands)


@tool("vegetation_analysis", ("compute_indices",), "NDVI differencing")
def vegetation_analysis(ctx):
    i1, i2 = ctx.arrays["idx1"]["ndvi"], ctx.arrays["idx2"]["ndvi"]
    ctx.arrays["d_ndvi"] = i2 - i1
    ctx.evidence["ndvi"] = an.index_stats(i1, i2, ctx.valid, ctx.ndvi_thr)


@tool("builtup_analysis", ("compute_indices",), "NDBI differencing")
def builtup_analysis(ctx):
    i1, i2 = ctx.arrays["idx1"]["ndbi"], ctx.arrays["idx2"]["ndbi"]
    ctx.arrays["d_ndbi"] = i2 - i1
    ctx.evidence["ndbi"] = an.index_stats(i1, i2, ctx.valid, ctx.ndbi_thr)


@tool("burn_analysis", ("compute_indices",), "dNBR disturbance")
def burn_analysis(ctx):
    n1, n2 = ctx.arrays["idx1"]["nbr"], ctx.arrays["idx2"]["nbr"]
    ctx.evidence["nbr"] = an.burn_stats(n1, n2, ctx.valid, ctx.px)
    ctx.evidence["nbr"]["mean_before"] = round(float(np.nanmean(n1[ctx.valid])), 4)
    ctx.evidence["nbr"]["mean_after"] = round(float(np.nanmean(n2[ctx.valid])), 4)


@tool("classify_landcover", ("compute_indices",), "Random Forest land cover on both dates")
def classify_landcover(ctx):
    if ctx.ref1 is None:
        raise RuntimeError("No reference labels available: cannot train the Random Forest.")
    rf, test = clf.train_rf(ctx.c1, ctx.ref1, seed=ctx.seed)
    ctx.arrays["rf"], ctx.arrays["test_mask"] = rf, test
    ctx.arrays["map1"], ctx.arrays["map2"] = clf.predict_map(rf, ctx.c1), clf.predict_map(rf, ctx.c2)
    ev = {"train_area": "left half of the image", "test_area": "right half (held out, never seen in training)",
          "date_before": clf.evaluate(ctx.arrays["map1"], ctx.ref1, test)}
    if ctx.ref2 is not None:
        ev["date_after"] = clf.evaluate(ctx.arrays["map2"], ctx.ref2, test)
    ctx.evidence["classifier"] = ev


@tool("change_detection", ("classify_landcover", "vegetation_analysis", "builtup_analysis"),
      "Built-up gain / vegetation loss maps: RF post-classification vs index-differencing baseline")
def change_detection(ctx):
    m1, m2, v = ctx.arrays["map1"], ctx.arrays["map2"], ctx.valid
    rf_built = v & (m1 != BUILT) & (m2 == BUILT) & (m1 < 4) & (m2 < 4)
    rf_vloss = v & (m1 == VEG) & (m2 != VEG) & (m2 < 4)
    dn, db = ctx.arrays["d_ndvi"], ctx.arrays["d_ndbi"]
    with np.errstate(invalid="ignore"):
        base_built = v & (db > ctx.ndbi_thr) & (dn < -0.1)
        base_vloss = v & (dn < -ctx.ndvi_thr)
    ctx.arrays.update(rf_built=rf_built, rf_vloss=rf_vloss, base_built=base_built, base_vloss=base_vloss,
                      both=rf_built & rf_vloss)
    ctx.evidence["change_maps"] = {
        "built_up_gain_ha_rf": round(an.ha(rf_built.sum(), ctx.px), 2),
        "vegetation_loss_ha_rf": round(an.ha(rf_vloss.sum(), ctx.px), 2),
        "built_up_gain_ha_baseline": round(an.ha(base_built.sum(), ctx.px), 2),
        "vegetation_loss_ha_baseline": round(an.ha(base_vloss.sum(), ctx.px), 2),
        "vegetation_to_builtup_ha_rf": round(an.ha((v & (m1 == VEG) & (m2 == BUILT)).sum(), ctx.px), 2),
    }


@tool("area_statistics", ("classify_landcover",), "Class areas, percent change, transitions")
def area_statistics(ctx):
    m1, m2 = ctx.arrays["map1"], ctx.arrays["map2"]
    ctx.evidence["land_cover"] = an.class_change(m1, m2, ctx.valid, ctx.px)
    ctx.evidence["transitions_ha"] = an.transitions(m1, m2, ctx.valid, ctx.px, min_ha=0.5)


@tool("spatial_analysis", ("classify_landcover",), "Where did change happen? (3x3 zone ranking)")
def spatial_analysis(ctx):
    ctx.evidence["hotspots"] = an.zone_stats(ctx.arrays["map1"], ctx.arrays["map2"], ctx.valid, ctx.px)


@tool("evaluate_change", ("change_detection",), "Score change maps against reference labels (if available)")
def evaluate_change(ctx):
    if ctx.ref1 is None or ctx.ref2 is None:
        return
    r1, r2, test = ctx.ref1, ctx.ref2, ctx.arrays["test_mask"] & ctx.valid
    ref_built = (r1 != BUILT) & (r2 == BUILT) & (r1 < 4) & (r2 < 4)
    ref_vloss = (r1 == VEG) & (r2 != VEG) & (r2 < 4)
    ctx.arrays["ref_built"], ctx.arrays["ref_vloss"] = ref_built, ref_vloss
    ctx.evidence["change_detection_scores"] = {
        "evaluated_on": "held-out right half",
        "built_up_gain": {"random_forest": clf.binary_scores(ctx.arrays["rf_built"], ref_built, test),
                          "index_baseline": clf.binary_scores(ctx.arrays["base_built"], ref_built, test)},
        "vegetation_loss": {"random_forest": clf.binary_scores(ctx.arrays["rf_vloss"], ref_vloss, test),
                            "index_baseline": clf.binary_scores(ctx.arrays["base_vloss"], ref_vloss, test)},
    }


@tool("visualize", ("classify_landcover",), "Maps and charts")
def visualize(ctx):
    from . import viz
    ctx.figures.update(viz.make_all(ctx))
