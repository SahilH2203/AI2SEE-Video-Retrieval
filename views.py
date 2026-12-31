"""Spatial representations and frame-level scoring for checkpoint 2."""
import numpy as np
from PIL import ImageOps

MODES = ("center", "full", "local", "fusion", "selected")

def regions(w, h):
    # Three positions along the long axis, two along the short one.
    side = max(1, round(0.72 * min(w, h)))
    nx, ny = (3, 2) if w >= h else (2, 3)
    for y in np.linspace(0, h-side, ny).round().astype(int):
        for x in np.linspace(0, w-side, nx).round().astype(int):
            yield tuple(map(int, (x, y, x+side, y+side)))

def views(im):
    yield im  # Processor applies the original center crop.
    yield ImageOps.pad(im, (224,224), color=(123,117,104))
    for box in regions(*im.size):
        yield im.crop(box)

def score_views(matrix, vector, mode):
    sim = matrix @ vector
    if sim.ndim == 1:
        if mode != "center":
            raise ValueError("Build a multi-view index first")
        return sim
    if sim.shape[1] != 8:
        raise ValueError("Expected eight views per frame")
    center, full = sim[:,0], sim[:,1]
    local = sim[:,2:].max(axis=1)
    return {"center":center, "full":full, "local":local,
            "selected":0.50*center + 0.30*full + 0.20*local,
            "fusion":0.35*center + 0.25*full + 0.40*local}[mode]
