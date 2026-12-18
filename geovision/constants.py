"""Shared constants."""
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]   # band order used everywhere
BIDX = {b: i for i, b in enumerate(BANDS)}

VEG, BUILT, WATER, BARE = 0, 1, 2, 3
CLASS_NAMES = ["vegetation", "built-up", "water", "bare land"]
CLASS_COLORS = ["#2e8b3d", "#d0463b", "#2b6cb0", "#c9a66b"]

# Dynamic World label -> GeoVision class
DW_TO_GV = {0: WATER, 1: VEG, 2: VEG, 3: WATER, 4: VEG, 5: VEG, 6: BUILT, 7: BARE, 8: BARE}

# Sentinel-2 SCL values treated as invalid (nodata, saturated, shadow, cloud, cirrus, snow)
SCL_INVALID = [0, 1, 3, 8, 9, 10, 11]
