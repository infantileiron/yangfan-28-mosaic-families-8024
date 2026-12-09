import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics.pairwise import euclidean_distances

from .swatches import NEIGHBORS

BANDWIDTH_RATIO = 0.7
# 过渡边只保证图连通，权重取可忽略的小值，不干预分族。
BRIDGE_FLOOR = 1e-9


def knn_edges(distances):
    closest = np.argsort(distances, axis=1, kind="stable")[:, :NEIGHBORS]
    edges = np.zeros_like(distances, dtype=bool)
    np.put_along_axis(edges, closest, True, axis=1)
    return edges | edges.T


def connect_components(distances, edges):
    """补过渡边：反复用分量间最近的一对样片搭桥，直到相似图连通。"""
    edges = edges.copy()
    count, labels = connected_components(csr_matrix(edges.astype(np.float64)), directed=False)
    bridges = 0
    while count > 1:
        between = np.where(labels[:, None] != labels[None, :], distances, np.inf)
        source, target = np.unravel_index(np.argmin(between), distances.shape)
        edges[source, target] = edges[target, source] = True
        bridges += 1
        count, labels = connected_components(csr_matrix(edges.astype(np.float64)), directed=False)
    return edges, bridges


def gaussian_graph(distances, edges, bandwidth, floor_edges=None):
    weights = np.zeros_like(distances)
    weights[edges] = np.exp(-0.5 * (distances[edges] / bandwidth) ** 2)
    if floor_edges is not None and floor_edges.any():
        weights[floor_edges] = np.maximum(weights[floor_edges], BRIDGE_FLOOR)
    graph = csr_matrix(weights)
    graph.eliminate_zeros()
    return graph, weights


def build_affinity(features):
    """5 近邻对称图；图允许暂不连通，由后续步骤补过渡边。"""
    distances = euclidean_distances(features)
    np.fill_diagonal(distances, np.inf)
    edges = knn_edges(distances)
    positive = distances[edges & (distances > 1e-9)]
    if not len(positive):
        raise ValueError("近邻图无可用的正距离。请补录响应不同的拼样。")
    return distances, edges


def kernel_bandwidth(distances, edges, masked):
    """核带宽取图边正距离中位数的 0.7 倍；复测密段内部边不参与，避免拉偏常规尺度。"""
    keep = edges
    if masked is not None and masked.any():
        keep = edges & ~(masked[:, None] & masked[None, :])
    positive = distances[keep & (distances > 1e-9)]
    if not len(positive):
        positive = distances[edges & (distances > 1e-9)]
    return BANDWIDTH_RATIO * float(np.median(positive))


def normalized_cut(weights, labels):
    cut = 0.0
    for group in np.unique(labels):
        members = labels == group
        cut += weights[np.ix_(members, ~members)].sum() / weights[members].sum()
    return float(cut)
