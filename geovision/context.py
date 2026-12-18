"""Analysis context shared by all tools."""
from dataclasses import dataclass, field
import numpy as np
from .data_model import Composite


@dataclass
class Context:
    c1: Composite
    c2: Composite
    ref1: np.ndarray = None          # reference class labels (synthetic truth or Dynamic World)
    ref2: np.ndarray = None
    location: str = "study area"
    ndvi_thr: float = 0.2
    ndbi_thr: float = 0.1
    seed: int = 0
    out_dir: str = "outputs"
    arrays: dict = field(default_factory=dict)     # intermediate rasters (indices, maps, ...)
    evidence: dict = field(default_factory=dict)   # structured, JSON-serialisable results
    figures: dict = field(default_factory=dict)    # name -> path
    log: list = field(default_factory=list)

    @property
    def valid(self):
        return self.c1.valid & self.c2.valid

    @property
    def px(self):
        return self.c1.pixel_size
