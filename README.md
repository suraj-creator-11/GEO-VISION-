# 🛰️ GeoVision: AI-Powered Earth Intelligence

**Multi-Date Sentinel-2 L2A Satellite Change Detection, Intelligent Data Analytics (IDA), Dual-Classifier Benchmarking & Grounded LLM Reporting**

> **Atria Institute of Technology, Bengaluru — Department of CSE (Integrated Project)**  
> - **Artificial Intelligence Concepts and Practice (`BAINF501`)** — Guide: *Prof. Preetha M*  
> - **Intelligent Data Analytics (`BIDAF503`)** — Guide: *Prof. Amreen Khanam*

---

## Overview

**GeoVision** automates multi-date Earth observation analysis using **Google Earth Engine (`COPERNICUS/S2_SR_HARMONIZED`)** and **Streamlit**. Given any Region of Interest (preset Bengaluru urban fringes, Karnataka forest fire zones, or custom user-drawn polygons) and two comparable dry-season time windows, GeoVision cleans satellite imagery, runs exploratory analytics, benchmarks two supervised machine learning classifiers on a spatially held-out test area, and generates an audited natural-language summary strictly grounded in computed numbers.

---

## System Architecture

```text
GeoVision/
├── app.py                     # 5-Tab Streamlit Dashboard & Interactive Folium Map
├── requirements.txt           # Python & Streamlit Cloud dependencies
├── .streamlit/
│   └── secrets.toml.example   # Template for GEE Service Account & LLM API secrets
└── src/
    ├── config.py              # Study area presets, Sentinel-2 bands & 4-class mapping
    ├── gee_auth.py            # Earth Engine auth (Streamlit Secrets & local CLI)
    ├── gee_pipeline.py        # S2 L2A retrieval, SCL cloud masking, median composite, indices
    ├── analytics.py           # IDA: cleaning pipeline, descriptive stats, shifts & EDA
    ├── ml_pipeline.py         # AI: Dynamic World labels, 65/35 spatial split, RF vs GBT/SVM & ROC-AUC
    ├── llm_reporter.py        # Grounded LLM summary (Gemini / OpenAI / Groq / deterministic)
    └── demo_fallback.py       # Offline synthetic simulation mode (no GEE auth required)
