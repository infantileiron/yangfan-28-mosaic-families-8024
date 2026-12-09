import numpy as np

from .families import classify, describe_families
from .graph import build_affinity, gaussian_graph, kernel_bandwidth, normalized_cut
from .segments import dense_segments
from .swatches import prepare_swatches


def analyze(rows, parameter):
    swatches, features, family_count = prepare_swatches(rows, parameter)
    distances, edges = build_affinity(features)
    segments = dense_segments(distances, edges)
    masked = None
    if segments:
        masked = np.zeros(len(features), dtype=bool)
        for _, members in segments:
            masked[members] = True
    bandwidth = kernel_bandwidth(distances, edges, masked)
    assigned, baseline, bridges = classify(distances, edges, bandwidth, features, family_count, segments)
    graph, weights = gaussian_graph(distances, edges, bandwidth)
    output = describe_families(swatches, weights, assigned, segments)
    needs_check = sum(row["decision"] == "返台对照" for row in output)
    metrics = [
        {"label": "拼样节点", "value": len(output)},
        {"label": "无向相似边", "value": graph.nnz // 2},
        {"label": "核带宽", "value": round(bandwidth, 6)},
        {"label": "谱分族归一化割", "value": round(normalized_cut(weights, assigned), 6)},
        {"label": "质心分组归一化割", "value": round(normalized_cut(weights, baseline), 6)},
        {"label": "返台对照数", "value": needs_check},
    ]
    if bridges:
        metrics.append({"label": "过渡桥接边", "value": bridges})
    if segments:
        metrics.append({"label": "复测密段样片", "value": int(sum(len(members) for _, members in segments))})
    notes = [
        "源托盘和拼样号只用于交接和稳定编号，聚类只使用实测响应。",
        "归一化割衡量同一近邻图被跨族边切断的相对权重，数值较小表明局部相似关系保留较多。",
        "代表样以族内加权相似度与族内边占比的乘积排名。族内边占比低于 0.96 的样片返台对照。",
    ]
    if segments:
        notes.append("高精度复测密段按最近邻并入偏向一侧的夹具族，不参与代表样候选。")
    if bridges:
        notes.append("相似图不连通的分量之间已按最近样片对补过渡边。")
    return {
        "summary": f"{len(output)} 块拼样归入 {family_count} 个夹具族，{needs_check} 块安排返台对照。",
        "rows": output,
        "metrics": metrics,
        "notes": notes,
    }
