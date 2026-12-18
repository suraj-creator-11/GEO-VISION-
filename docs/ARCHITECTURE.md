# Architecture

```
Question -> agent.make_plan (intent, themes, years, scope check)
         -> tool registry (tools.py) with dependency resolution
              data_quality, compute_indices, vegetation_analysis, builtup_analysis, burn_analysis,
              classify_landcover (Random Forest), change_detection, area_statistics,
              spatial_analysis, evaluate_change, visualize
         -> evidence dict (JSON)  = single source of truth for all numbers
         -> explain.py: template summary, or optional LLM that only sees the evidence;
            any number not found in the evidence causes fallback to the template
         -> report.py: report.html + evidence.json + summary.md
```

Mapping to the planning document / Review 1 deck

| Document item | Module |
|---|---|
| Cloud mask (SCL) + median composite | `preprocess.py` |
| NDVI / NDBI / NBR | `indices.py` |
| Segmentation of built-up / vegetation (Random Forest, 7 features) | `classifier.py` |
| Change detection, RF vs index-differencing baseline | `tools.py` |
| Area (ha), % change, transitions, zones | `analytics.py` |
| NL question -> plan -> execution | `agent.py` |
| Evidence-backed explanation | `explain.py` |
| Precision / Recall / F1 / IoU, confusion matrix | `classifier.py` |

Design note: the planning document mentions PyTorch segmentation models. This build uses a Random Forest (as in the
Review 1 deck) for the perception layer. `classifier.py` exposes `train_rf / predict_map`; a PyTorch model can be
swapped in behind the same two functions.
