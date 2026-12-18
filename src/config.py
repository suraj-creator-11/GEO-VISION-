"""Configuration, preset study areas, band definitions, and class mappings."""

PRESET_ROIS = {
    "Bengaluru Fringe — Whitefield & Varthur": {
        "bbox": [77.690, 12.920, 77.780, 13.010],
        "center": [12.965, 77.735],
        "zoom": 13,
        "default_before": ("2019-01-01", "2019-03-31"),
        "default_after": ("2025-01-01", "2025-03-31"),
        "description": "Rapid IT park, residential layout, and lake-fringe urbanization in East Bengaluru.",
    },
    "Bengaluru South — Electronic City & Hebbagodi": {
        "bbox": [77.620, 12.810, 77.710, 12.895],
        "center": [12.852, 77.665],
        "zoom": 13,
        "default_before": ("2019-01-01", "2019-03-31"),
        "default_after": ("2025-01-01", "2025-03-31"),
        "description": "Industrial and residential expansion along Hosur Road.",
    },
    "Bengaluru North — Yelahanka & Devanahalli Corridor": {
        "bbox": [77.580, 13.080, 77.680, 13.170],
        "center": [13.125, 77.630],
        "zoom": 13,
        "default_before": ("2019-01-01", "2019-03-31"),
        "default_after": ("2025-01-01", "2025-03-31"),
        "description": "Peri-urban growth along the airport highway corridor.",
    },
    "Bengaluru East — Bellandur & Sarjapur": {
        "bbox": [77.640, 12.880, 77.740, 12.950],
        "center": [12.915, 77.690],
        "zoom": 13,
        "default_before": ("2019-01-01", "2019-03-31"),
        "default_after": ("2025-01-01", "2025-03-31"),
        "description": "High-density commercial/residential conversion near Bellandur & Varthur.",
    },
    "Karnataka Forest Fire — Bandipur (Feb 2019 Burn Scar)": {
        "bbox": [76.540, 11.620, 76.680, 11.730],
        "center": [11.675, 76.610],
        "zoom": 12,
        "default_before": ("2019-01-01", "2019-02-15"),
        "default_after": ("2019-03-01", "2019-04-15"),
        "description": "Well-documented February 2019 Bandipur forest fire event for NBR burn-scar testing.",
    },
}

OPTICAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
FEATURE_BANDS = ["B4", "B8", "B11", "B12", "NDVI", "NDBI", "NBR"]
INDEX_BANDS = ["NDVI", "NDBI", "NBR"]

CLASS_NAMES = {
    0: "Vegetation",
    1: "Built-up",
    2: "Water",
    3: "Bare land",
}

CLASS_COLORS = {
    0: "#2e8b57",  # Vegetation - green
    1: "#d62728",  # Built-up - red
    2: "#1f77b4",  # Water - blue
    3: "#d2b48c",  # Bare land - tan
}

# Dynamic World (0-8) -> GeoVision 4 classes (0-3)
# DW: 0=water, 1=trees, 2=grass, 3=flooded_veg, 4=crops, 5=shrub_and_scrub, 6=built, 7=bare
DW_SRC_CLASSES = [1, 2, 3, 4, 5, 6, 0, 7]
DW_DST_CLASSES = [0, 0, 0, 0, 0, 1, 2, 3]