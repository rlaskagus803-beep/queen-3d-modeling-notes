from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parents[1]
PUB = OUT.parent
REF = PUB / 'Queen_Refinement_04'
J = REF / 'Queen_150k_J'
UNIT = 1.7 / 1216
ORIGIN = np.array([414.6, 0, -1215])


def locate(x):
    return (np.asarray(x) - ORIGIN) * UNIT


def load(path):
    q = np.load(path)
    return {k: q[k].copy() for k in q.files}


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
