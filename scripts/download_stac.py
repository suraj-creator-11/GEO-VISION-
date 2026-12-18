"""Download REAL Sentinel-2 L2A data + ESA WorldCover labels with NO account (public AWS Earth Search STAC).

    pip install requests rasterio numpy scipy
    python scripts/download_stac.py --config configs/bengaluru.json
    python -m geovision.cli --mode real

Writes data/real/before.tif, after.tif (6-band reflectance, NaN = masked), before_labels.tif (GeoVision classes
from ESA WorldCover, same year as the 'before' window) and meta.json.
Needs internet. Written against the Earth Search v1 API; the pure helpers are unit-tested, the network calls are not.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geovision.preprocess import median_composite  # noqa: E402

STAC = "https://earth-search.aws.element84.com/v1/search"
ASSETS = ["blue", "green", "red", "nir", "swir16", "swir22"]          # = B2, B3, B4, B8, B11, B12
WC_TO_GV = {10: 0, 20: 0, 30: 0, 40: 0, 50: 1, 60: 3, 70: 3, 80: 2, 90: 0, 95: 0, 100: 0}  # -> veg/built/bare/water


def reflectance_offset(props):
    """Processing baseline >= 4.00 adds a +1000 DN offset unless Earth Search already removed it."""
    try:
        base = float(props.get("s2:processing_baseline", "0"))
    except ValueError:
        base = 0.0
    return 1000.0 if base >= 4.0 and not props.get("earthsearch:boa_offset_applied", False) else 0.0


def map_worldcover(arr):
    out = np.full(arr.shape, 255, np.uint8)
    for k, v in WC_TO_GV.items():
        out[arr == k] = v
    return out


def grid(bbox, crs, res=10.0):
    from rasterio.warp import transform_bounds
    from rasterio.transform import from_origin
    l, b, r, t = transform_bounds("EPSG:4326", crs, *bbox)
    w, h = int(round((r - l) / res)), int(round((t - b) / res))
    return from_origin(l, t, res, res), w, h


def search(requests, collection, bbox, datetime=None, query=None, limit=100):
    body = {"collections": [collection], "bbox": bbox, "limit": limit}
    if datetime: body["datetime"] = datetime
    if query: body["query"] = query
    r = requests.post(STAC, json=body, timeout=60); r.raise_for_status()
    return r.json()["features"]


def read_aligned(href, crs, transform, w, h, resampling):
    import rasterio
    from rasterio.vrt import WarpedVRT
    with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                                               resampling=resampling) as vrt:
        return vrt.read(1)


def build_composite(requests, cfg, window, label):
    import rasterio
    from rasterio.enums import Resampling
    transform, w, h = grid(cfg["bbox"], cfg["crs"])
    items = search(requests, "sentinel-2-l2a", cfg["bbox"], f"{window['start']}/{window['end']}",
                   {"eo:cloud_cover": {"lt": cfg["max_cloud_pct"]}})
    items.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100))
    items = items[: cfg.get("max_scenes_per_window", 8)]
    if not items:
        raise SystemExit(f"No Sentinel-2 scenes found for {label} {window}. Widen the window or cloud limit.")
    print(f"{label}: using {len(items)} scenes")
    scenes = []
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES")
    with env:
        for it in items:
            a, off = it["assets"], reflectance_offset(it["properties"])
            try:
                bands = np.stack([read_aligned(a[k]["href"], cfg["crs"], transform, w, h, Resampling.bilinear)
                                  for k in ASSETS]).astype(np.float32)
                scl = read_aligned(a["scl"]["href"], cfg["crs"], transform, w, h, Resampling.nearest)
            except Exception as e:
                print("  skipped scene", it["id"], "->", e); continue
            bands = np.clip((bands - off) / 10000.0, 0, 1)
            scenes.append((bands, scl.astype(np.uint8)))
    if not scenes:
        raise SystemExit("All scene reads failed; check your internet connection.")
    comp = median_composite(scenes, 10.0, label, int(window["start"][:4]), min_obs=1,
                            meta={"source": "sentinel-2-l2a (Earth Search)"})
    return comp, transform


def write_tif(path, arr, transform, crs, nodata):
    import rasterio
    arr = arr if arr.ndim == 3 else arr[None]
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=transform, nodata=nodata, compress="deflate") as d:
        d.write(arr)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bengaluru.json")
    ap.add_argument("--out", default="data/real")
    a = ap.parse_args()
    import requests
    from rasterio.enums import Resampling
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    for tag in ("before", "after"):
        comp, tr = build_composite(requests, cfg, cfg[tag], tag)
        write_tif(f"{a.out}/{tag}.tif", comp.bands, tr, cfg["crs"], np.nan)
    ly = cfg["label_year"]
    feats = [f for f in search(requests, "esa-worldcover", cfg["bbox"]) if str(ly) in json.dumps(f["properties"])]
    if feats:
        import rasterio
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"):
            lab = read_aligned(feats[0]["assets"]["map"]["href"], cfg["crs"], tr, *comp.shape[::-1], Resampling.nearest)
        write_tif(f"{a.out}/before_labels.tif", map_worldcover(lab), tr, cfg["crs"], 255)
    else:
        print(f"WARNING: no WorldCover {ly} found; classifier will be unavailable.")
    json.dump({"labels": "geovision", "year_before": int(cfg["before"]["start"][:4]),
               "year_after": int(cfg["after"]["start"][:4]), "label_year": ly,
               "location": cfg.get("location", "Bengaluru urban fringe")}, open(f"{a.out}/meta.json", "w"))
    print("Done. Next: python -m geovision.cli --mode real")


if __name__ == "__main__":
    main()
