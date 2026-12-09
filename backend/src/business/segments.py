import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .swatches import NEIGHBORS

# 近邻平均距离不足图边距离中位数三分之一的样片视为高精度复测的密读数。
DENSE_RATIO = 1 / 3
# 一段复测至少有三块近乎重合的样片，避免把偶然相近的常规样片误判成段。
MIN_SEGMENT = 3
# 近邻中多数落在密段核心的边缘样片一并归入该段，保证整段复测样不拆开。
MAJORITY = NEIGHBORS // 2 + 1


def dense_segments(distances, edges):
    """找出读数异常致密的复测段：近邻平均距离远低于常规图边、且互相连通的样片组。

    返回每段的严格核心（谱分族时先置后）和整段成员（代表样候选要排除）。
    """
    positive = distances[edges & (distances > 1e-9)]
    typical = float(np.median(positive))
    nearest = np.sort(distances, axis=1, kind="stable")[:, :NEIGHBORS]
    dense = nearest.mean(axis=1) < DENSE_RATIO * typical
    if not dense.any():
        return []
    dense_edges = edges & dense[:, None] & dense[None, :]
    count, labels = connected_components(csr_matrix(dense_edges.astype(np.float64)), directed=False)
    closest = np.argsort(distances, axis=1, kind="stable")[:, :NEIGHBORS]
    segments = []
    for component in range(count):
        core = np.flatnonzero(dense & (labels == component))
        if len(core) < MIN_SEGMENT:
            continue
        inside = np.zeros(len(distances), dtype=bool)
        inside[core] = True
        votes = np.count_nonzero(inside[closest], axis=1)
        segments.append((core, np.flatnonzero(inside | (votes >= MAJORITY))))
    return segments
