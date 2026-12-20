"""The supported action vocabulary and reproducibility constants."""
import numpy as np

LABELS = ['left', 'right', 'up', 'down', 'stay']
VECTORS = {name: np.asarray(v, dtype=float) for name, v in zip(LABELS, [(-1,0),(1,0),(0,1),(0,-1),(0,0)])}
REQUIRED = ['policy', 'episode', 'step', 'command', 'x', 'y']
SEED = 26059
DATASET_VERSION = 'worldeval-planar-v2.0'
MAX_BYTES = 8_000_000
MAX_ROWS = 100_000
