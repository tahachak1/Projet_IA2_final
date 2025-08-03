import numpy as np

def euclidienne(v1, v2):
    return np.linalg.norm(np.array(v1) - np.array(v2))

def manhattan(v1, v2):
    return np.sum(np.abs(np.array(v1) - np.array(v2)))

def tchebychev(v1, v2):
    return np.max(np.abs(np.array(v1) - np.array(v2)))

def canberra(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)
    denom = np.abs(v1) + np.abs(v2)
    denom[denom == 0] = 1e-10
    return np.sum(np.abs(v1 - v2) / denom)
