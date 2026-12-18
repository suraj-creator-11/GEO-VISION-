"""Download real Sentinel-2 L2A composites + Dynamic World labels from Google Earth Engine.

Setup (once):  pip install earthengine-api requests ; earthengine authenticate
Usage:         python scripts/download_gee.py --project YOUR_GCP_PROJECT --config configs/bengaluru.json

NOTE: written to the Earth Engine API but NOT tested in the build environment (no network / EE account).
getDownloadURL is limited to ~32 MB per request: keep the AOI around 5x5 km at 10 m, or tile it.
"""
import argparse, json, os
import requests

BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


def composite(ee, region, start, end, max_cloud):
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud)))

    def mask(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(1)).And(scl.neq(0))
        return img.updateMask(ok)
    return col.map(mask).median().select(BANDS).divide(10000).clip(region).toFloat(), col.size()


def labels(ee, region, start, end):
    return (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(region).filterDate(start, end)
            .select("label").mode().clip(region).toByte())


def fetch(img, region, path, crs):
    url = img.getDownloadURL({"region": region, "scale": 10, "crs": crs, "format": "GEO_TIFF"})
    r = requests.get(url, timeout=600); r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)
    print("saved", path, f"{len(r.content)/1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", default="configs/bengaluru.json")
    ap.add_argument("--out", default="data/real")
    a = ap.parse_args()
    import ee
    ee.Initialize(project=a.project)
    cfg = json.load(open(a.config))
    region = ee.Geometry.Rectangle(cfg["bbox"])
    os.makedirs(a.out, exist_ok=True)
    for tag in ("before", "after"):
        w = cfg[tag]
        img, n = composite(ee, region, w["start"], w["end"], cfg["max_cloud_pct"])
        print(tag, "scenes used:", n.getInfo())
        fetch(img, region, f"{a.out}/{tag}.tif", cfg["crs"])
        fetch(labels(ee, region, w["start"], w["end"]), region, f"{a.out}/{tag}_labels.tif", cfg["crs"])
    json.dump({"labels": "dynamic_world", "year_before": int(cfg["before"]["start"][:4]), "year_after": int(cfg["after"]["start"][:4])}, open(f"{a.out}/meta.json", "w"))
    print("Done. Run: python -m geovision.cli --mode real --year-before %d --year-after %d" % (
        int(cfg["before"]["start"][:4]), int(cfg["after"]["start"][:4])))


if __name__ == "__main__":
    main()
