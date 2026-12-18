"""
GeoVision: AI-Powered Earth Intelligence (AI + IDA Integrated Project)
Aligned to Review 3 Rubric:
- Performance Metrics Validation: Accuracy, F1-score, Precision, Recall, Confusion Matrix, Multi-Class OvR ROC-AUC & ROC Curves.
- Interpretation & Data-Driven Conclusions: Dual Feature Importances, IDA Mean Shifts, Correlation Matrix, 4x4 Transitions.
- Final Demonstration & Understanding: Interactive Map, 5-Tab Workflow, Grounded Summary, Limitations & Methodology Card.
"""

import json
import ee
import folium
from folium.plugins import Draw
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from src.analytics import (
    build_distribution_df,
    build_scatter_df,
    build_scl_audit_df,
    clean_sampled_pixels,
    compute_descriptive_stats,
)
from src.config import FEATURE_BANDS, PRESET_ROIS
from src.demo_fallback import run_offline_demo
from src.gee_auth import init_earth_engine
from src.gee_pipeline import (
    build_period_composite,
    compute_band_and_index_stats,
    compute_change_layers_and_stats,
    sample_raw_pixels,
)
from src.llm_reporter import (
    build_grounded_payload,
    build_markdown_report,
    generate_llm_summary,
)
from src.ml_pipeline import run_dual_classifier_pipeline

st.set_page_config(
    page_title="GeoVision | AI + IDA Earth Intelligence",
    page_icon="🛰️",
    layout="wide",
)


def add_ee_layer(fmap: folium.Map, ee_obj: ee.Image, vis_params: dict, name: str, show: bool = False):
    map_id = ee_obj.getMapId(vis_params)
    folium.TileLayer(
        tiles=map_id["tile_fetcher"].url_format,
        attr="Google Earth Engine | Copernicus Sentinel-2",
        name=name,
        overlay=True,
        control=True,
        show=show,
    ).add_to(fmap)


st.title("🛰️ GeoVision: AI-Powered Earth Intelligence")
st.caption(
    "Integrated **AI + IDA** Pipeline: Sentinel-2 L2A Data Cleaning & Exploratory Analytics (IDA) + "
    "Dual-Classifier Benchmarking (**Random Forest** vs **Gradient Boosting / SVM**, F1 & ROC-AUC) + Grounded LLM Reporting."
)

# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pipeline Controls")
    mode = st.radio(
        "Execution Mode",
        ["Live Google Earth Engine", "Offline Demo Mode (No GEE Auth)"],
        index=0,
    )

    gee_project = ""
    if mode == "Live Google Earth Engine":
        gee_project = st.text_input(
            "GCP / Earth Engine Project ID (optional if in secrets)",
            value="",
            placeholder="e.g. geovision-515713",
        )

    st.subheader("1. Study Area (ROI)")
    roi_choice = st.selectbox(
        "Select Preset or Draw Custom Polygon on Map",
        list(PRESET_ROIS.keys()) + ["Custom Drawn Polygon (from Map)"],
    )

    if roi_choice != "Custom Drawn Polygon (from Map)":
        preset = PRESET_ROIS[roi_choice]
        st.info(preset["description"])
        default_b_start, default_b_end = preset["default_before"]
        default_a_start, default_a_end = preset["default_after"]
    else:
        st.info("Draw a polygon or rectangle on the map in Tab 1, then click Run Analysis.")
        default_b_start, default_b_end = ("2019-01-01", "2019-03-31")
        default_a_start, default_a_end = ("2025-01-01", "2025-03-31")

    st.subheader("2. Date Windows (Comparable Seasons)")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        b_start = st.date_input("Before Start", pd.to_datetime(default_b_start)).strftime("%Y-%m-%d")
        a_start = st.date_input("After Start", pd.to_datetime(default_a_start)).strftime("%Y-%m-%d")
    with col_d2:
        b_end = st.date_input("Before End", pd.to_datetime(default_b_end)).strftime("%Y-%m-%d")
        a_end = st.date_input("After End", pd.to_datetime(default_a_end)).strftime("%Y-%m-%d")

    st.subheader("3. IDA Cleaning & Spectral Thresholds")
    max_cloud = st.slider("Max Scene Cloud Cover (%)", 5, 60, 20, step=5)
    ndvi_thresh = st.slider("NDVI Change Threshold (±)", 0.05, 0.50, 0.20, step=0.05)
    ndbi_thresh = st.slider("NDBI Built-up Rise Threshold", 0.05, 0.40, 0.10, step=0.05)
    nbr_thresh = st.slider("NBR Burn-Scar Drop Threshold", 0.05, 0.40, 0.15, step=0.05)

    st.subheader("4. AI Models (2-Algorithm Comparison)")
    second_model = st.selectbox(
        "Compare Random Forest against:",
        ["Gradient Boosting", "Support Vector Machine (SVM)"],
    )
    n_trees = st.slider("Ensemble Trees (RF & GBT)", 50, 200, 100, step=25)

    st.subheader("5. Grounded LLM Summary")
    llm_provider = st.selectbox(
        "Summary Generator",
        [
            "Deterministic Grounded Template",
            "Google Gemini (Flash-Lite)",
            "OpenAI (gpt-4o-mini)",
            "Groq (llama-3.3-70b-versatile)",
        ],
    )
    gemini_model = "gemini-2.5-flash-lite"
    if llm_provider.startswith("Google Gemini"):
        gemini_model = st.text_input("Gemini Model ID", value="gemini-2.5-flash-lite")

    llm_api_key = ""
    if llm_provider != "Deterministic Grounded Template":
        llm_api_key = st.text_input("LLM API Key (or set in st.secrets)", type="password")
        if not llm_api_key:
            try:
                if "llm" in st.secrets:
                    if "OpenAI" in llm_provider:
                        llm_api_key = st.secrets["llm"].get("openai_api_key", "")
                    elif "Gemini" in llm_provider:
                        llm_api_key = st.secrets["llm"].get("gemini_api_key", "")
                    elif "Groq" in llm_provider:
                        llm_api_key = st.secrets["llm"].get("groq_api_key", "")
            except Exception:
                pass

    run_btn = st.button("🚀 Run GeoVision AI + IDA", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# Session State & ROI Bounds
# -----------------------------------------------------------------------------
if "drawn_geojson" not in st.session_state:
    st.session_state["drawn_geojson"] = None
if "analysis_results" not in st.session_state:
    st.session_state["analysis_results"] = None

if roi_choice != "Custom Drawn Polygon (from Map)":
    bbox = PRESET_ROIS[roi_choice]["bbox"]
    map_center = PRESET_ROIS[roi_choice]["center"]
    map_zoom = PRESET_ROIS[roi_choice]["zoom"]
else:
    bbox = [77.66, 12.90, 77.76, 13.00]
    map_center = [12.95, 77.71]
    map_zoom = 12

# -----------------------------------------------------------------------------
# Pipeline Execution
# -----------------------------------------------------------------------------
if run_btn:
    if mode == "Offline Demo Mode (No GEE Auth)":
        with st.spinner("Running offline IDA + Dual-Classifier simulation..."):
            res = run_offline_demo(
                study_area_name=roi_choice,
                before_dates=(b_start, b_end),
                after_dates=(a_start, a_end),
                ndvi_thresh=ndvi_thresh,
                ndbi_thresh=ndbi_thresh,
                nbr_thresh=nbr_thresh,
                n_trees=n_trees,
                second_model_name=second_model,
            )
            res["eda_tables"] = compute_descriptive_stats(res["samples_df"])
            payload = build_grounded_payload(
                study_area_name=roi_choice,
                before_dates=(b_start, b_end),
                after_dates=(a_start, a_end),
                before_meta=res["before_meta"],
                after_meta=res["after_meta"],
                cleaning_log=res["cleaning_log"],
                baseline_stats=res["baseline_stats"],
                ml_results=res["ml_results"],
            )
            summary_md, summary_note = generate_llm_summary(payload, llm_provider, llm_api_key, gemini_model)
            res["payload"] = payload
            res["summary_md"] = summary_md
            res["summary_note"] = summary_note
            st.session_state["analysis_results"] = res
            st.success("Offline Demo AI + IDA Analysis complete!")
    else:
        ok, auth_msg = init_earth_engine(gee_project.strip() or None)
        if not ok:
            st.error(auth_msg)
        else:
            try:
                if roi_choice == "Custom Drawn Polygon (from Map)":
                    drawn = st.session_state.get("drawn_geojson")
                    if not drawn or "geometry" not in drawn:
                        st.warning("Please draw a polygon or rectangle on the map in Tab 1 first.")
                        st.stop()
                    roi_ee = ee.Geometry(drawn["geometry"])
                    study_name = "Custom Drawn ROI"
                else:
                    roi_ee = ee.Geometry.Rectangle(bbox)
                    study_name = roi_choice

                with st.status("Running GeoVision AI + IDA Pipeline...", expanded=True) as status:
                    st.write("1/6 IDA: Retrieving & SCL cloud-masking Before Sentinel-2 L2A scenes...")
                    before_res = build_period_composite(roi_ee, b_start, b_end, max_cloud)

                    st.write("2/6 IDA: Retrieving & SCL cloud-masking After Sentinel-2 L2A scenes...")
                    after_res = build_period_composite(roi_ee, a_start, a_end, max_cloud)

                    st.write("3/6 IDA: Running analytics.py (duplicate/NaN/outlier cleaning & EDA summaries)...")
                    before_stats_df = compute_band_and_index_stats(before_res["composite"], roi_ee)
                    after_stats_df = compute_band_and_index_stats(after_res["composite"], roi_ee)
                    raw_samples_df = sample_raw_pixels(
                        before_res["composite"], after_res["composite"], roi_ee, num_pixels=2500
                    )
                    samples_df, cleaning_log = clean_sampled_pixels(raw_samples_df)
                    eda_tables = compute_descriptive_stats(samples_df)

                    st.write("4/6 Computing spectral change baseline (ΔNDVI, ΔNDBI, ΔNBR)...")
                    change_res = compute_change_layers_and_stats(
                        before_res["composite"],
                        after_res["composite"],
                        roi_ee,
                        ndvi_thresh=ndvi_thresh,
                        ndbi_thresh=ndbi_thresh,
                        nbr_thresh=nbr_thresh,
                    )

                    st.write(f"5/6 AI: Training & evaluating Random Forest vs {second_model} (F1, ROC-AUC, Transitions)...")
                    ml_res = run_dual_classifier_pipeline(
                        before_res["composite"],
                        after_res["composite"],
                        roi_ee,
                        before_dates=(b_start, b_end),
                        after_dates=(a_start, a_end),
                        n_trees=n_trees,
                        second_model_name=second_model,
                    )

                    st.write("6/6 Generating grounded AI summary...")
                    payload = build_grounded_payload(
                        study_area_name=study_name,
                        before_dates=(b_start, b_end),
                        after_dates=(a_start, a_end),
                        before_meta=before_res,
                        after_meta=after_res,
                        cleaning_log=cleaning_log,
                        baseline_stats=change_res["baseline_stats"],
                        ml_results=ml_res,
                    )
                    summary_md, summary_note = generate_llm_summary(payload, llm_provider, llm_api_key, gemini_model)

                    st.session_state["analysis_results"] = {
                        "is_demo": False,
                        "roi_ee": roi_ee,
                        "before_meta": before_res,
                        "after_meta": after_res,
                        "before_stats_df": before_stats_df,
                        "after_stats_df": after_stats_df,
                        "samples_df": samples_df,
                        "cleaning_log": cleaning_log,
                        "eda_tables": eda_tables,
                        "change_res": change_res,
                        "baseline_stats": change_res["baseline_stats"],
                        "ml_results": ml_res,
                        "payload": payload,
                        "summary_md": summary_md,
                        "summary_note": summary_note,
                    }
                    status.update(label="GeoVision AI + IDA Complete!", state="complete", expanded=False)
            except Exception as e:
                st.error(f"Pipeline Error: {e}")

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab_map, tab_clean, tab_eda, tab_ai, tab_report = st.tabs(
    [
        "🗺️ Interactive Map",
        "🧹 IDA: Data Cleaning",
        "📊 IDA: Exploratory Analytics",
        "🤖 AI: 2-Model Comparison",
        "📝 Summary, Limits & Export",
    ]
)

res = st.session_state.get("analysis_results")

# === TAB 1: INTERACTIVE MAP ===
with tab_map:
    st.subheader("Interactive Satellite & Dual-Classifier Map")
    m = folium.Map(location=map_center, zoom_start=map_zoom, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="High-Res Satellite Basemap",
        overlay=False,
        control=True,
    ).add_to(m)

    Draw(
        export=False,
        draw_options={
            "polyline": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "polygon": True,
            "rectangle": True,
        },
    ).add_to(m)

    if roi_choice != "Custom Drawn Polygon (from Map)":
        folium.Rectangle(
            bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
            color="#ff7800",
            weight=2,
            fill=False,
            tooltip="Selected Study Area (ROI)",
        ).add_to(m)

    if res and not res.get("is_demo", False):
        b_img = res["before_meta"]["composite"]
        a_img = res["after_meta"]["composite"]
        c_res = res["change_res"]
        ml = res["ml_results"]
        m2_label = ml["m2_eval"]["model_name"]

        rgb_vis = {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.30, "gamma": 1.2}
        fcc_vis = {"bands": ["B8", "B4", "B3"], "min": 0.0, "max": 0.40, "gamma": 1.1}
        ndvi_vis = {"min": -0.1, "max": 0.8, "palette": ["#d73027", "#fee08b", "#1a9850"]}
        dndvi_vis = {"min": -0.5, "max": 0.5, "palette": ["#b2182b", "#f7f7f7", "#2166ac"]}
        lc_vis = {"min": 0, "max": 3, "palette": ["#2e8b57", "#d62728", "#1f77b4", "#d2b48c"]}

        add_ee_layer(m, b_img, rgb_vis, f"True Color RGB (Before: {b_start[:7]})", show=False)
        add_ee_layer(m, a_img, rgb_vis, f"True Color RGB (After: {a_start[:7]})", show=True)
        add_ee_layer(m, a_img, fcc_vis, "False Color NIR-R-G (After)", show=False)
        add_ee_layer(m, b_img.select("NDVI"), ndvi_vis, "NDVI (Before)", show=False)
        add_ee_layer(m, a_img.select("NDVI"), ndvi_vis, "NDVI (After)", show=False)
        add_ee_layer(m, c_res["dNDVI"], dndvi_vis, "ΔNDVI Change (Red=Loss, Blue=Gain)", show=False)
        add_ee_layer(m, ml["rf_before"], lc_vis, "Random Forest Land Cover (Before)", show=False)
        add_ee_layer(m, ml["rf_after"], lc_vis, "Random Forest Land Cover (After)", show=False)
        add_ee_layer(m, ml["m2_before"], lc_vis, f"{m2_label} Land Cover (Before)", show=False)
        add_ee_layer(m, ml["m2_after"], lc_vis, f"{m2_label} Land Cover (After)", show=False)
        add_ee_layer(m, c_res["veg_loss_mask"], {"palette": ["#ff0000"]}, "Vegetation Loss Mask", show=False)
        add_ee_layer(m, c_res["built_growth_mask"], {"palette": ["#ff00ff"]}, "Built-up Growth Mask (NDVI↓ & NDBI↑)", show=False)
        add_ee_layer(m, c_res["burn_scar_mask"], {"palette": ["#ff8c00"]}, "Burn Scar Mask (NBR↓)", show=False)

        folium.GeoJson(
            ml["test_geom"].getInfo(),
            name="Held-Out Spatial Test Zone (35%)",
            style_function=lambda _: {"color": "#00ffff", "weight": 2, "dashArray": "5, 5", "fillOpacity": 0.05},
        ).add_to(m)

    elif res and res.get("is_demo", False):
        st.info("Offline Demo Mode active: switch to Live Google Earth Engine to stream Sentinel-2 & Classifier map layers.")

    folium.LayerControl(collapsed=False).add_to(m)
    map_output = st_folium(
        m,
        height=540,
        width=None,
        key="geovision_map",
        returned_objects=["last_active_drawing"],
    )
    if map_output and map_output.get("last_active_drawing"):
        st.session_state["drawn_geojson"] = map_output["last_active_drawing"]

    st.markdown("**Land Cover Legend:** 🟩 Vegetation | 🟥 Built-up | 🟦 Water | 🟨 Bare land")

# === TAB 2: IDA DATA CLEANING ===
with tab_clean:
    if not res:
        st.info("Click **🚀 Run GeoVision AI + IDA** in the sidebar to view the data cleaning audit.")
    else:
        st.subheader("1. Stage 1 Cleaning: Scene-Level Cloud Filtering")
        bm, am = res["before_meta"], res["after_meta"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Before Scenes Kept", f"{bm['kept_scenes']} / {bm['total_scenes']}", f"-{bm['dropped_scenes']} dropped")
        c2.metric("Before Clean Pixel Coverage", f"{bm['valid_pixel_pct']}%")
        c3.metric("After Scenes Kept", f"{am['kept_scenes']} / {am['total_scenes']}", f"-{am['dropped_scenes']} dropped")
        c4.metric("After Clean Pixel Coverage", f"{am['valid_pixel_pct']}%")

        sc1, sc2 = st.columns(2)
        with sc1:
            st.write("**Before Window Scene Audit (Kept vs Dropped)**")
            st.dataframe(bm["scenes_df"], use_container_width=True, hide_index=True)
        with sc2:
            st.write("**After Window Scene Audit (Kept vs Dropped)**")
            st.dataframe(am["scenes_df"], use_container_width=True, hide_index=True)

        st.subheader("2. Stage 2 Cleaning: SCL Pixel-Level Masking (Clouds, Shadows, Cirrus, Saturated)")
        scl_df = build_scl_audit_df(bm, am)
        fig_scl = px.bar(
            scl_df,
            x="Category",
            y="Observations",
            color="Period",
            barmode="group",
            title="Pixel Observations Kept vs Masked by Sentinel-2 SCL Band",
        )
        st.plotly_chart(fig_scl, use_container_width=True)

        st.subheader("3. Stage 3 Cleaning: Sample Feature Vector Sanitization (`src/analytics.py`)")
        cl = res["cleaning_log"]
        l1, l2, l3, l4, l5 = st.columns(5)
        l1.metric("Raw Sampled", cl["raw_rows"])
        l2.metric("Duplicates Removed", cl["duplicates_removed"])
        l3.metric("NaN / Inf Removed", cl["nan_inf_removed"])
        l4.metric("Outliers Removed", cl["outliers_removed"])
        l5.metric("Clean Rows Retained", cl["after_outlier_filter"], f"{cl['retention_pct']}%")

        st.success(
            f"Data Cleaning Complete: {cl['removed_rows']} duplicate/corrupted/out-of-range sample rows removed; "
            f"{cl['after_outlier_filter']} clean 7-feature vectors retained ({cl['retention_pct']}%) for EDA & AI modeling."
        )

# === TAB 3: IDA EXPLORATORY DATA ANALYTICS ===
with tab_eda:
    if not res:
        st.info("Click **🚀 Run GeoVision AI + IDA** in the sidebar to run Exploratory Data Analytics.")
    else:
        eda = res["eda_tables"]
        samples_df = res["samples_df"]

        st.subheader("1. Descriptive Statistics & Period Shifts (IDA)")
        et1, et2, et3 = st.tabs(["After Period Summary", "Before Period Summary", "Mean & Median Shift (After - Before)"])
        with et1:
            st.dataframe(eda["after_eda"], use_container_width=True, hide_index=True)
        with et2:
            st.dataframe(eda["before_eda"], use_container_width=True, hide_index=True)
        with et3:
            st.dataframe(eda["shift_table"], use_container_width=True, hide_index=True)

        if not samples_df.empty:
            st.subheader("2. Distribution & Outlier Spread (Histogram + Box Plot)")
            feat_choice = st.selectbox("Select Band or Spectral Index", FEATURE_BANDS)
            dist_df = build_distribution_df(samples_df, feat_choice)
            p1, p2 = st.columns(2)
            with p1:
                st.plotly_chart(
                    px.histogram(
                        dist_df,
                        x="Value",
                        color="Period",
                        barmode="overlay",
                        nbins=45,
                        opacity=0.65,
                        title=f"{feat_choice} Histogram (Before vs After)",
                    ),
                    use_container_width=True,
                )
            with p2:
                st.plotly_chart(
                    px.box(
                        dist_df,
                        x="Period",
                        y="Value",
                        color="Period",
                        points="outliers",
                        title=f"{feat_choice} Box Plot (Quartiles & Spread)",
                    ),
                    use_container_width=True,
                )

            st.subheader("3. Feature Correlation & Spectral Cluster Separability")
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    px.imshow(
                        eda["corr_after"],
                        text_auto=True,
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1,
                        title="Pearson Correlation Matrix (After Period Features)",
                    ),
                    use_container_width=True,
                )
            with c2:
                scat_df = build_scatter_df(samples_df, x_feat="NDVI", y_feat="NDBI", max_points=1500)
                st.plotly_chart(
                    px.scatter(
                        scat_df,
                        x="NDVI",
                        y="NDBI",
                        color="Period",
                        opacity=0.55,
                        title="Spectral Shift Space: NDVI vs NDBI (Vegetation vs Built-up)",
                    ),
                    use_container_width=True,
                )

# === TAB 4: AI 2-MODEL COMPARISON ===
with tab_ai:
    if not res:
        st.info("Click **🚀 Run GeoVision AI + IDA** in the sidebar to train and compare both classifiers.")
    else:
        ml = res["ml_results"]
        rf_e, m2_e = ml["rf_eval"], ml["m2_eval"]

        st.subheader("1. Performance Metrics Validation & Model Verdict (Held-Out Spatial Test Area)")
        st.success(f"🏆 **Winner: {ml['winner_name']}** — {ml['winner_reason']}")
        st.caption(
            f"Evaluated on {ml['test_count']} spatially held-out pixels (East 35% of ROI) after training on "
            f"{ml['train_count']} pixels (West 65%). Note: Accuracy, F1-score, and OvR ROC-AUC are used "
            "because the task is multi-class land-cover classification (RMSE applies only to continuous regression)."
        )

        st.dataframe(ml["comparison_df"], use_container_width=True, hide_index=True)

        comp_melt = ml["comparison_df"].melt(
            id_vars="Classifier",
            value_vars=["Accuracy", "Weighted F1", "Macro F1", "Macro ROC-AUC", "Macro Precision", "Macro Recall"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(
            comp_melt,
            x="Metric",
            y="Score",
            color="Classifier",
            barmode="group",
            text_auto=".3f",
            title=f"Random Forest vs {m2_e['model_name']} — Accuracy, F1 & ROC-AUC Comparison",
        )
        fig_comp.update_yaxes(range=[0, 1.08])
        st.plotly_chart(fig_comp, use_container_width=True)

        st.subheader("2. Multi-Class One-vs-Rest ROC Curves (ROC-AUC Validation)")
        rc1, rc2 = st.columns(2)
        with rc1:
            if not rf_e["roc_df"].empty:
                fig_roc1 = px.line(
                    rf_e["roc_df"],
                    x="FPR",
                    y="TPR",
                    color="Class",
                    title=f"Random Forest ROC Curves (Macro AUC = {rf_e['macro_roc_auc']:.4f})",
                )
                fig_roc1.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
                st.plotly_chart(fig_roc1, use_container_width=True)
        with rc2:
            if not m2_e["roc_df"].empty:
                fig_roc2 = px.line(
                    m2_e["roc_df"],
                    x="FPR",
                    y="TPR",
                    color="Class",
                    title=f"{m2_e['model_name']} ROC Curves (Macro AUC = {m2_e['macro_roc_auc']:.4f})",
                )
                fig_roc2.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
                st.plotly_chart(fig_roc2, use_container_width=True)

        st.subheader("3. Side-by-Side Confusion Matrices & Per-Class F1")
        cm1, cm2 = st.columns(2)
        with cm1:
            st.write(f"**Random Forest** (Acc: `{rf_e['overall_accuracy']*100:.2f}%`, F1: `{rf_e['weighted_f1']:.4f}`, AUC: `{rf_e['macro_roc_auc']:.4f}`)")
            st.plotly_chart(
                px.imshow(
                    rf_e["confusion_matrix_df"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="True", color="Count"),
                ),
                use_container_width=True,
            )
            st.dataframe(rf_e["metrics_df"], use_container_width=True, hide_index=True)

        with cm2:
            st.write(f"**{m2_e['model_name']}** (Acc: `{m2_e['overall_accuracy']*100:.2f}%`, F1: `{m2_e['weighted_f1']:.4f}`, AUC: `{m2_e['macro_roc_auc']:.4f}`)")
            st.plotly_chart(
                px.imshow(
                    m2_e["confusion_matrix_df"],
                    text_auto=True,
                    color_continuous_scale="Greens",
                    labels=dict(x="Predicted", y="True", color="Count"),
                ),
                use_container_width=True,
            )
            st.dataframe(m2_e["metrics_df"], use_container_width=True, hide_index=True)

        st.subheader("4. Feature Importance Rankings & Data-Driven Interpretation")
        imp_combined = pd.concat(
            [
                rf_e["importance_df"].assign(Classifier="Random Forest"),
                m2_e["importance_df"].assign(Classifier=m2_e["model_name"]),
            ],
            ignore_index=True,
        )
        fig_imp = px.bar(
            imp_combined,
            x="Importance",
            y="Feature",
            color="Classifier",
            barmode="group",
            orientation="h",
            title="Feature Importance Rankings Across Both Classifiers",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=380)
        st.plotly_chart(fig_imp, use_container_width=True)

        # Automated Data-Driven Interpretation Card (Rubric Criterion 2)
        top_f1 = ml["importance_df"].iloc[0]
        top_f2 = ml["importance_df"].iloc[1]
        shift_df = res["eda_tables"]["shift_table"]
        ndvi_shift = float(shift_df.loc[shift_df["Feature"] == "NDVI", "Mean Shift (After - Before)"].values[0]) if not shift_df.empty else 0.0
        ndbi_shift = float(shift_df.loc[shift_df["Feature"] == "NDBI", "Mean Shift (After - Before)"].values[0]) if not shift_df.empty else 0.0
        built_row = ml["area_df"].loc[ml["area_df"]["Class"] == "Built-up"].iloc[0]
        veg_row = ml["area_df"].loc[ml["area_df"]["Class"] == "Vegetation"].iloc[0]
        v2b = float(ml["transition_df"].loc["Before: Vegetation", "After: Built-up"])

        st.info(
            f"**📌 Data-Driven Analytical Interpretation:**\n\n"
            f"- **Why these features drive predictions:** In the winning **{ml['winner_name']}** model, **{top_f1['Feature']} ({top_f1['Importance']:.3f})** and **{top_f2['Feature']} ({top_f2['Importance']:.3f})** carry the highest importance because NIR (`B8`) / `NDVI` isolate chlorophyll-rich vegetation while SWIR (`B11`) / `NDBI` separate impervious concrete & rooftops.\n"
            f"- **Statistical & Spatial Evidence Alignment:** Across cleaned pixels (IDA), mean `NDVI` shifted by **{ndvi_shift:+.4f}** while mean `NDBI` shifted by **{ndbi_shift:+.4f}**. Consistently, the classifier measured **{veg_row['Net Change (ha)']:+.2f} ha ({veg_row['Net Shift (% pts)']:+.2f}% pts)** net change in Vegetation and **{built_row['Net Change (ha)']:+.2f} ha ({built_row['Net Shift (% pts)']:+.2f}% pts)** net change in Built-up area, with **{v2b:.2f} ha** transitioning directly from Vegetation to Built-up."
        )

        st.subheader(f"5. Land-Cover Area & Transition Matrix (Using Best Classifier: {ml['winner_name']})")
        st.dataframe(ml["area_df"], use_container_width=True, hide_index=True)

        ac1, ac2 = st.columns(2)
        with ac1:
            area_melt = ml["area_df"].melt(
                id_vars="Class",
                value_vars=["Before (ha)", "After (ha)"],
                var_name="Period",
                value_name="Hectares",
            )
            st.plotly_chart(
                px.bar(area_melt, x="Class", y="Hectares", color="Period", barmode="group", title="Area per Class (Hectares)"),
                use_container_width=True,
            )
        with ac2:
            st.write("**4×4 Pixel Transition Matrix (Hectares)**")
            st.dataframe(ml["transition_df"], use_container_width=True)

        st.subheader("6. Rule-Based Spectral Index Baseline")
        bstats = res["baseline_stats"]
        bc1, bc2, bc3, bc4, bc5 = st.columns(5)
        bc1.metric("Veg Loss (ΔNDVI↓)", f"{bstats['veg_loss_ha']} ha", f"{bstats['veg_loss_pct']}%")
        bc2.metric("Veg Gain (ΔNDVI↑)", f"{bstats['veg_gain_ha']} ha", f"{bstats['veg_gain_pct']}%")
        bc3.metric("Stable Pixels", f"{bstats['veg_stable_ha']} ha", f"{bstats['veg_stable_pct']}%")
        bc4.metric("Built-up Growth", f"{bstats['built_growth_ha']} ha", f"{bstats['built_growth_pct']}%")
        bc5.metric("Burn Scar (ΔNBR↓)", f"{bstats['burn_scar_ha']} ha", f"{bstats['burn_scar_pct']}%")

# === TAB 5: SUMMARY, LIMITS & EXPORT ===
with tab_report:
    if not res:
        st.info("Click **🚀 Run GeoVision AI + IDA** in the sidebar to generate the summary & downloadable reports.")
    else:
        st.subheader("1. Plain-Language Executive Summary")
        st.caption(res["summary_note"])
        st.markdown(res["summary_md"])

        with st.expander("View Audited JSON Statistics Payload (Passed to LLM)"):
            st.json(res["payload"])

        st.subheader("2. Methodology & Limitations (For Final Review & Viva)")
        st.warning(
            "**Key Scope & Technical Limitations:**\n"
            "1. **Spatial Resolution (10–20 m):** Sentinel-2 L2A bands (`B4/B8` at 10 m, `B11/B12` at 20 m) cannot resolve sub-pixel structures such as individual small houses or narrow alleys.\n"
            "2. **Spectral vs. Causal Change:** Spectral indices (`NDVI, NDBI, NBR`) detect reflectance shifts, not human intent (e.g., temporary dry bare soil vs. cleared construction land).\n"
            "3. **Reference Labels:** Training/validation uses Dynamic World V1 (10 m deep-learning land-cover probabilities) rather than physical GPS field surveys.\n"
            "4. **Cloud & Seasonality Sensitivity:** Monsoon cloud cover limits optical imagery, requiring comparable dry-season windows (Jan–Mar) and median compositing."
        )

        st.subheader("3. Download Reports")
        dl1, dl2, dl3, dl4 = st.columns(4)
        report_md = build_markdown_report(res["payload"], res["summary_md"], res["ml_results"])
        dl1.download_button(
            "⬇️ Full Report (.md)",
            data=report_md,
            file_name="geovision_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Model Comparison (.csv)",
            data=res["ml_results"]["comparison_df"].to_csv(index=False),
            file_name="geovision_model_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl3.download_button(
            "⬇️ Area Stats (.csv)",
            data=res["ml_results"]["area_df"].to_csv(index=False),
            file_name="geovision_area_stats.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl4.download_button(
            "⬇️ Audit Payload (.json)",
            data=json.dumps(res["payload"], indent=2),
            file_name="geovision_audit.json",
            mime="application/json",
            use_container_width=True,
        )