from dataclasses import dataclass, field
import numpy as np

@dataclass
class Individual:
    tag:         str
    weights:     np.ndarray
    biases:      np.ndarray
    parent_idx:  tuple[int, int]|None
    fitness:     float|None = None
    descriptors: dict       = field(default_factory=dict)
    stats:       list|None  = None
    improv:      float|None = None
    instance                = None
    # random nudge size for each of the 4 actions (standard deviation). all zeros = flies normally
    explore:     tuple      = (0.0, 0.0, 0.0, 0.0)
    # flown only to compare against: stays out of the archive and the bandit
    reference:   bool       = False
