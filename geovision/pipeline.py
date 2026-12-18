"""Convenience constructors for contexts."""
import os
from .context import Context
from .synthetic import make_demo


def demo_context(out_dir="outputs", seed=7):
    c1, c2, t1, t2 = make_demo(seed=seed)
    return Context(c1, c2, t1, t2, location="Synthetic Bengaluru-style urban fringe (demo data)", out_dir=out_dir)


def real_context(data_dir, year_before=None, year_after=None, location=None, out_dir="outputs"):
    """Expects before.tif, after.tif; optional before_labels.tif / after_labels.tif and meta.json
    (written by scripts/download_stac.py or scripts/download_gee.py)."""
    import json
    from .io import load_geotiff, load_labels_geotiff
    j = lambda n: os.path.join(data_dir, n)
    if not os.path.exists(j("before.tif")) or not os.path.exists(j("after.tif")):
        raise FileNotFoundError(f"{data_dir}/before.tif and after.tif not found. Run scripts/download_stac.py first.")
    meta = json.load(open(j("meta.json"))) if os.path.exists(j("meta.json")) else {}
    yb, ya = meta.get("year_before", year_before or 0), meta.get("year_after", year_after or 0)
    dw = meta.get("labels", "dynamic_world") == "dynamic_world"
    c1, c2 = load_geotiff(j("before.tif"), yb), load_geotiff(j("after.tif"), ya)
    lab = lambda n: load_labels_geotiff(j(n), dynamic_world=dw) if os.path.exists(j(n)) else None
    return Context(c1, c2, lab("before_labels.tif"), lab("after_labels.tif"),
                   location=location or meta.get("location", "study area"), out_dir=out_dir)
