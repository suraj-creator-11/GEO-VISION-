"""
Grounded LLM Summary & Report Exporter (src/llm_reporter.py):
Enforces Slide 9 constraint: the LLM receives ONLY audited computed statistics
(IDA cleaning metrics, 2-classifier comparison including ROC-AUC & F1, land-cover areas,
and transitions) with zero invented or extrapolated numbers.
"""

import json
import requests
import pandas as pd


SYSTEM_PROMPT = (
    "You are an Earth observation analyst writing a concise, plain-language executive summary "
    "for GeoVision. CRITICAL RULE: Use ONLY the numbers explicitly present in the provided JSON "
    "statistics. Do NOT invent, extrapolate, estimate, or alter any number, percentage, hectare value, "
    "accuracy metric, ROC-AUC, or date. Cite the exact figures provided."
)


def build_grounded_payload(
    study_area_name: str,
    before_dates: tuple[str, str],
    after_dates: tuple[str, str],
    before_meta: dict,
    after_meta: dict,
    cleaning_log: dict,
    baseline_stats: dict,
    ml_results: dict,
) -> dict:
    area_records = ml_results["area_df"].to_dict(orient="records")
    trans_df: pd.DataFrame = ml_results["transition_df"]

    veg_to_built = float(trans_df.loc["Before: Vegetation", "After: Built-up"])
    bare_to_built = float(trans_df.loc["Before: Bare land", "After: Built-up"])
    veg_to_bare = float(trans_df.loc["Before: Vegetation", "After: Bare land"])

    top_features = ml_results["importance_df"].head(3).to_dict(orient="records")

    return {
        "study_area": study_area_name,
        "periods": {
            "before": f"{before_dates[0]} to {before_dates[1]}",
            "after": f"{after_dates[0]} to {after_dates[1]}",
        },
        "ida_data_cleaning": {
            "before_scenes_kept": int(before_meta["kept_scenes"]),
            "before_scenes_dropped": int(before_meta["dropped_scenes"]),
            "before_valid_pixel_pct": float(before_meta["valid_pixel_pct"]),
            "after_scenes_kept": int(after_meta["kept_scenes"]),
            "after_scenes_dropped": int(after_meta["dropped_scenes"]),
            "after_valid_pixel_pct": float(after_meta["valid_pixel_pct"]),
            "sample_cleaning_pipeline": cleaning_log,
        },
        "baseline_index_differencing": baseline_stats,
        "ai_classifier_comparison": {
            "train_samples": int(ml_results["train_count"]),
            "heldout_test_samples": int(ml_results["test_count"]),
            "models": ml_results["comparison_df"].to_dict(orient="records"),
            "better_classifier": ml_results["winner_name"],
            "comparison_verdict": ml_results["winner_reason"],
            "top_predictive_features": top_features,
        },
        "land_cover_area_and_shifts": area_records,
        "key_transitions_ha": {
            "vegetation_to_built_up_ha": veg_to_built,
            "bare_land_to_built_up_ha": bare_to_built,
            "vegetation_to_bare_land_ha": veg_to_bare,
        },
    }


def generate_deterministic_summary(payload: dict) -> str:
    area_map = {row["Class"]: row for row in payload["land_cover_area_and_shifts"]}
    veg, built, water, bare = area_map["Vegetation"], area_map["Built-up"], area_map["Water"], area_map["Bare land"]
    b = payload["baseline_index_differencing"]
    ai = payload["ai_classifier_comparison"]
    tr = payload["key_transitions_ha"]
    dq = payload["ida_data_cleaning"]
    cl = dq["sample_cleaning_pipeline"]
    feats = ", ".join([f"{f['Feature']} ({f['Importance']:.3f})" for f in ai["top_predictive_features"]])

    lines = [
        f"### GeoVision Change Summary — {payload['study_area']}",
        f"Comparing **{payload['periods']['before']}** (Before) with **{payload['periods']['after']}** (After):",
        "",
        "#### 1. IDA Data Cleaning & Quality Audit",
        f"- **Scene Filtering**: Before kept **{dq['before_scenes_kept']}** scenes and dropped **{dq['before_scenes_dropped']}** cloudy scenes (**{dq['before_valid_pixel_pct']}%** valid pixels); After kept **{dq['after_scenes_kept']}** scenes and dropped **{dq['after_scenes_dropped']}** cloudy scenes (**{dq['after_valid_pixel_pct']}%** valid pixels).",
        f"- **Sample Sanitization**: Out of **{cl['raw_rows']}** raw sampled pixels, **{cl['duplicates_removed']}** duplicates, **{cl['nan_inf_removed']}** NaN/Inf rows, and **{cl['outliers_removed']}** outliers were removed, retaining **{cl['after_outlier_filter']}** clean feature vectors (**{cl['retention_pct']}%**).",
        "",
        "#### 2. AI Classifier Validation, ROC-AUC & Winner",
    ]
    for m in ai["models"]:
        lines.append(
            f"- **{m['Classifier']}**: Accuracy = **{m['Accuracy']*100:.2f}%**, Weighted F1 = **{m['Weighted F1']:.4f}**, Macro F1 = **{m['Macro F1']:.4f}**, Macro ROC-AUC = **{m['Macro ROC-AUC']:.4f}** (Precision: **{m['Macro Precision']:.4f}**, Recall: **{m['Macro Recall']:.4f}**)."
        )
    lines.extend(
        [
            f"- **Best Model Verdict**: {ai['comparison_verdict']}",
            f"- **Top Predictive Features**: {feats}.",
            "",
            f"#### 3. Land-Cover Area Shifts ({ai['better_classifier']})",
            f"- **Vegetation**: **{veg['Before (ha)']} ha ({veg['Before (%)']}%)** → **{veg['After (ha)']} ha ({veg['After (%)']}%)** (**{veg['Net Change (ha)']:+.2f} ha / {veg['Net Shift (% pts)']:+.2f}% pts**).",
            f"- **Built-up**: **{built['Before (ha)']} ha ({built['Before (%)']}%)** → **{built['After (ha)']} ha ({built['After (%)']}%)** (**{built['Net Change (ha)']:+.2f} ha / {built['Net Shift (% pts)']:+.2f}% pts**).",
            f"- **Bare land**: **{bare['Before (ha)']} ha ({bare['Before (%)']}%)** → **{bare['After (ha)']} ha ({bare['After (%)']}%)** (**{bare['Net Change (ha)']:+.2f} ha / {bare['Net Shift (% pts)']:+.2f}% pts**).",
            f"- **Water**: **{water['Before (ha)']} ha ({water['Before (%)']}%)** → **{water['After (ha)']} ha ({water['After (%)']}%)** (**{water['Net Change (ha)']:+.2f} ha / {water['Net Shift (% pts)']:+.2f}% pts**).",
            "",
            "#### 4. Key Transitions & Spectral Baseline",
            f"- Direct conversions into Built-up: **{tr['vegetation_to_built_up_ha']} ha** from Vegetation and **{tr['bare_land_to_built_up_ha']} ha** from Bare land; **{tr['vegetation_to_bare_land_ha']} ha** shifted from Vegetation to Bare land.",
            f"- Spectral baseline (out of **{b['total_valid_ha']} ha**): Vegetation loss = **{b['veg_loss_ha']} ha ({b['veg_loss_pct']}%)**, Vegetation gain = **{b['veg_gain_ha']} ha ({b['veg_gain_pct']}%)**, Built-up growth = **{b['built_growth_ha']} ha ({b['built_growth_pct']}%)**, Burn scar = **{b['burn_scar_ha']} ha ({b['burn_scar_pct']}%)**.",
        ]
    )
    return "\n".join(lines)


def generate_llm_summary(
    payload: dict,
    provider: str = "Deterministic Grounded Template",
    api_key: str = "",
    gemini_model: str = "gemini-2.5-flash-lite",
) -> tuple[str, str]:
    if provider == "Deterministic Grounded Template" or not api_key.strip():
        return (
            generate_deterministic_summary(payload),
            "Deterministic Grounded Template (100% computed stats, no external LLM call).",
        )

    user_prompt = (
        "Write a clear, structured summary covering the IDA cleaning results, the 2-classifier comparison "
        "(including Accuracy, F1, ROC-AUC, top predictive features, and which classifier performed better), "
        "and the land-cover changes below. Use ONLY the exact numbers in this JSON:\n\n"
        + json.dumps(payload, indent=2)
    )

    try:
        if provider == "OpenAI (gpt-4o-mini)":
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.0,
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"], "Generated by OpenAI (gpt-4o-mini, temperature=0)."

        if provider == "Groq (llama-3.3-70b-versatile)":
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "temperature": 0.0,
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"], "Generated by Groq (llama-3.3-70b-versatile, temperature=0)."

        if provider.startswith("Google Gemini"):
            model_id = gemini_model.strip() or "gemini-2.5-flash-lite"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key.strip()}"
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.0},
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"], f"Generated by Google Gemini ({model_id}, temperature=0)."

    except Exception as e:
        return generate_deterministic_summary(payload), f"LLM API call failed ({e}); used deterministic grounded fallback."

    return generate_deterministic_summary(payload), "Used deterministic grounded template."


def build_markdown_report(payload: dict, summary_text: str, ml_results: dict) -> str:
    parts = [
        f"# GeoVision AI + IDA Report: {payload['study_area']}",
        "",
        "## Executive Summary",
        summary_text,
        "",
        "## AI Classifier Comparison (Held-Out Spatial Test Area)",
        ml_results["comparison_df"].to_markdown(index=False),
        "",
        f"**Winner Verdict:** {ml_results['winner_reason']}",
        "",
        "## Land-Cover Area Statistics",
        ml_results["area_df"].to_markdown(index=False),
        "",
        "## Land-Cover Transition Matrix (Hectares)",
        ml_results["transition_df"].to_markdown(),
        "",
        "## Grounded Statistics Audit JSON",
        "```json",
        json.dumps(payload, indent=2),
        "```",
    ]
    return "\n".join(parts)