"""Container for one cloud-free composite."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Composite:
    bands: np.ndarray            # (6, H, W) float32 reflectance, NaN where invalid
    valid: np.ndarray            # (H, W) bool
    pixel_size: float            # metres
    label: str = ""              # e.g. "Jan-Mar 2019"
    year: int = 0
    n_obs: np.ndarray = None     # (H, W) number of clear observations
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.bands.shape[1:]

    def rgb(self, gain=3.0):
        """Display-ready true colour (B4, B3, B2)."""
        rgb = np.stack([self.bands[2], self.bands[1], self.bands[0]], axis=-1)
        rgb = np.nan_to_num(rgb, nan=1.0)
        return np.clip(rgb * gain, 0, 1)
