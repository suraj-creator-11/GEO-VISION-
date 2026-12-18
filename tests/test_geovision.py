import numpy as np
from geovision import agent, analytics as an
from geovision.explain import ungrounded_numbers, template_summary
from geovision.indices import ndvi, ndbi, nbr
from geovision.pipeline import demo_context


def stack(b2=0, b3=0, b4=0.1, b8=0.4, b11=0.2, b12=0.1):
    return np.array([b2, b3, b4, b8, b11, b12], np.float32).reshape(6, 1, 1)


def test_indices_formulas():
    s = stack(b4=0.1, b8=0.4, b11=0.3, b12=0.1)
    assert np.isclose(ndvi(s)[0, 0], 0.6)
    assert np.isclose(ndbi(s)[0, 0], (0.3 - 0.4) / 0.7)
    assert np.isclose(nbr(s)[0, 0], 0.6)


def test_area_calculation():
    assert an.ha(10000, 10) == 100.0          # 10k px x 100 m2 = 1,000,000 m2 = 100 ha
    lab = np.zeros((10, 10), np.uint8); lab[:5] = 1
    a = an.class_areas(lab, np.ones((10, 10), bool), 10)
    assert a["built-up"] == 0.5 and a["vegetation"] == 0.5


def test_agent_plan_and_scope():
    p = agent.make_plan("Where did urban expansion occur while vegetation decreased 2019 to 2025?")
    names = [s.tool for s in p.steps]
    assert "builtup_analysis" in names and "vegetation_analysis" in names and p.years == [2019, 2025]
    assert not agent.make_plan("Predict future urban growth").in_scope


def test_end_to_end_and_grounding(tmp_path):
    ctx = demo_context(str(tmp_path))
    plan, ctx, text = agent.run("How much vegetation was lost to urban expansion?", ctx, explain_fn=template_summary)
    assert all(s == "ok" for _, s in ctx.log)
    assert ctx.evidence["classifier"]["date_before"]["overall_accuracy"] > 0.9
    assert ctx.evidence["land_cover"]["change_ha"]["built-up"] > 0
    assert len(ctx.figures) >= 5
    assert ungrounded_numbers("Built-up changed by 999.9 ha", ctx.evidence) == ["999.9"]


def test_real_geotiff_path(tmp_path):
    """Write the synthetic scenes as GeoTIFFs and run the real-data loader + CLI on them."""
    rasterio = __import__("pytest").importorskip("rasterio")
    import json
    from rasterio.transform import from_origin
    from geovision.synthetic import make_demo
    from geovision.cli import main
    c1, c2, t1, _ = make_demo(n=96, n_scenes=3)
    tr = from_origin(770000, 1440000, 10, 10)

    def w(name, arr, nodata):
        arr = arr if arr.ndim == 3 else arr[None]
        with rasterio.open(tmp_path / name, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                           count=arr.shape[0], dtype=arr.dtype, crs="EPSG:32643", transform=tr, nodata=nodata) as d:
            d.write(arr)
    w("before.tif", c1.bands, float("nan")); w("after.tif", c2.bands, float("nan")); w("before_labels.tif", t1, 255)
    (tmp_path / "meta.json").write_text(json.dumps({"labels": "geovision", "year_before": 2021, "year_after": 2025}))
    main(["--mode", "real", "--data-dir", str(tmp_path), "--out", str(tmp_path / "o"), "--no-llm"])
    ev = json.load(open(tmp_path / "o" / "evidence.json"))
    assert ev["meta"]["year_before"] == 2021 and ev["land_cover"]["change_ha"]["built-up"] > 0


def test_stac_helpers():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("ds", os.path.join(os.path.dirname(__file__), "..", "scripts", "download_stac.py"))
    ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
    assert ds.reflectance_offset({"s2:processing_baseline": "05.11"}) == 1000.0
    assert ds.reflectance_offset({"s2:processing_baseline": "02.12"}) == 0.0
    assert ds.reflectance_offset({"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": True}) == 0.0
    m = ds.map_worldcover(np.array([10, 50, 80, 60, 0]))
    assert m.tolist() == [0, 1, 2, 3, 255]
