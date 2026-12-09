import numpy as np
from sklearn.cluster import KMeans, SpectralClustering

from .graph import connect_components, gaussian_graph
from .swatches import NEIGHBORS

RANDOM_STATE = 282026
BOUNDARY_SUPPORT = 0.96

RECHECK = "返台对照"
REPRESENTATIVE = "夹具代表样"
ASSIGNED = "归族试拼"


def spectral_labels(distances, edges, bandwidth, family_count):
    connected, bridges = connect_components(distances, edges)
    floor = connected & ~edges if bridges else None
    graph, _ = gaussian_graph(distances, connected, bandwidth, floor_edges=floor)
    labels = SpectralClustering(
        n_clusters=family_count,
        affinity="precomputed",
        assign_labels="cluster_qr",
        random_state=RANDOM_STATE,
    ).fit_predict(graph)
    if len(np.unique(labels)) != family_count:
        raise ValueError("谱分族未分出请求的族数。请减少目标夹具族数或补录样片。")
    return labels, bridges


def classify(distances, edges, bandwidth, features, family_count, segments):
    # 复测密段读数过紧，会把谱嵌入拉成孤立一簇；先随常规样片分族，再按最近邻并回偏向的一侧。
    set_aside = [core for core, _ in segments]
    if set_aside:
        core = np.flatnonzero(np.isin(np.arange(len(features)), np.concatenate(set_aside), invert=True))
        enough_core = len(core) >= max(NEIGHBORS + 1, 3 * family_count)
        if enough_core and np.unique(features[core], axis=0).shape[0] >= 2 * family_count:
            core_labels, bridges = spectral_labels(
                distances[np.ix_(core, core)], edges[np.ix_(core, core)], bandwidth, family_count
            )
            labels = np.empty(len(features), dtype=int)
            labels[core] = core_labels
            for segment in set_aside:
                nearest = core[np.argmin(distances[np.ix_(segment, core)].min(axis=0))]
                labels[segment] = labels[nearest]
            baseline = KMeans(n_clusters=family_count, random_state=RANDOM_STATE, n_init=10).fit_predict(features)
            return labels, baseline, bridges
    labels, bridges = spectral_labels(distances, edges, bandwidth, family_count)
    baseline = KMeans(n_clusters=family_count, random_state=RANDOM_STATE, n_init=10).fit_predict(features)
    return labels, baseline, bridges


def describe_families(swatches, weights, labels, segments):
    # Re-number scikit-learn labels by the earliest sample code of each family.
    groups = sorted(np.unique(labels), key=lambda group: np.flatnonzero(labels == group)[0])
    excluded = np.zeros(len(swatches), dtype=bool)
    for _, members in segments:
        excluded[members] = True
    output = []
    for index, group in enumerate(groups, 1):
        member_indices = np.flatnonzero(labels == group)
        if len(member_indices) < 2:
            raise ValueError("至少一个谱族只有一块样片，无法计划共享夹具。")
        same_family = weights[np.ix_(member_indices, member_indices)].sum(axis=1)
        total = weights[member_indices].sum(axis=1)
        # 完全落不进相似图的样片按零占比处理，同样返台对照。
        share = np.divide(same_family, total, out=np.zeros_like(same_family), where=total > 0)
        # Use large same-family edge weight as evidence the representative contacts many similar samples.
        score = same_family * share
        # 代表样从全族样片里综合挑选，但复测密段不参与候选。
        eligible = np.flatnonzero(~excluded[member_indices])
        pool = eligible if len(eligible) else np.arange(len(member_indices))
        representative_index = int(pool[np.argmax(score[pool])])
        representative = swatches[member_indices[representative_index]]["sample_id"]
        family = f"F-{index:02}"
        for offset, source_index in enumerate(member_indices):
            swatch = swatches[source_index]
            sample_id = swatch["sample_id"]
            if share[offset] < BOUNDARY_SUPPORT:
                action = RECHECK
            elif sample_id == representative:
                action = REPRESENTATIVE
            else:
                action = ASSIGNED
            output.append({
                "sample_id": sample_id,
                "source_tray": swatch["source_tray"],
                "side_mm": int(swatch["side_mm"]),
                "family": family,
                "representative_id": representative,
                "same_family_share": round(float(share[offset]), 5),
                "affinity_degree": int(np.count_nonzero(weights[source_index])),
                "is_representative": sample_id == representative,
                "decision": action,
            })
    return output
