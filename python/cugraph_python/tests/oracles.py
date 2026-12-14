# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent reference implementations, built on scipy and networkx.

Each oracle takes a HostGraph with external vertex IDs and does its own ID compaction, so it
shares nothing with the library under test. Where a result is not unique (BFS predecessors), the
oracle checks an invariant instead of comparing to one particular answer.
"""

import collections

import numpy as np
import pytest

sp = pytest.importorskip("scipy.sparse")
csgraph = pytest.importorskip("scipy.sparse.csgraph")
nx = pytest.importorskip("networkx")

INVALID_VERTEX = -1


def bfs_distances(host, starts):
    """{vertex: hop count from the nearest start, or None when unreachable}."""
    vertices = host.vertices
    n = len(vertices)
    adjacency = sp.coo_matrix(
        (
            np.ones(host.num_edges),
            (
                np.searchsorted(vertices, host.sources),
                np.searchsorted(vertices, host.destinations),
            ),
        ),
        shape=(n, n),
    ).tocsr()
    indices = np.searchsorted(vertices, np.asarray(starts, dtype=np.int64))
    distances = csgraph.shortest_path(
        adjacency, method="D", directed=True, unweighted=True, indices=indices
    )
    nearest = np.atleast_2d(distances).min(axis=0)
    return {
        int(v): (None if np.isinf(d) else int(d))
        for v, d in zip(vertices.tolist(), nearest)
    }


def check_bfs_predecessors(host, starts, distances, predecessors):
    """Every reached non-start vertex has a real in-edge from a vertex one hop closer."""
    edges = set(host.edge_counts())
    starts = set(int(s) for s in starts)
    for vertex, predecessor in predecessors.items():
        if vertex in starts or distances[vertex] is None:
            assert predecessor == INVALID_VERTEX, (
                f"vertex {vertex} should have no predecessor"
            )
            continue
        assert (predecessor, vertex) in edges, (
            f"{predecessor} -> {vertex} is not an edge"
        )
        assert distances[predecessor] is not None
        assert distances[predecessor] + 1 == distances[vertex], (
            f"predecessor of {vertex} is too far"
        )


def pagerank(host, alpha=0.85, weighted=False):
    """{vertex: score}. Parallel edges count separately, dangling vertices spread uniformly."""
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(host.vertices.tolist())
    if weighted:
        assert host.weights is not None
        graph.add_weighted_edges_from(
            zip(
                host.sources.tolist(), host.destinations.tolist(), host.weights.tolist()
            )
        )
    else:
        graph.add_edges_from(zip(host.sources.tolist(), host.destinations.tolist()))
    return nx.pagerank(
        graph,
        alpha=alpha,
        tol=1e-13,
        max_iter=100_000,
        weight="weight" if weighted else None,
    )


def exhaustive_sample(host, starts):
    """Edges one hop out of `starts` when the fan-out covers every out-edge, without replacement."""
    starts = set(int(s) for s in starts)
    return collections.Counter(
        {edge: count for edge, count in host.edge_counts().items() if edge[0] in starts}
    )


def modularity(host, clusters, resolution=1.0, weighted=False):
    """Modularity of {vertex: label} on a symmetric edge list.

    Q = (1/W) * sum_ij [A_ij - resolution * k_i * k_j / W] * [same cluster], where A is the
    adjacency matrix, k_i the weight of vertex i's listed out-edges, and W the total listed
    weight. A symmetric edge list lists each non-loop edge twice and a self-loop once, so this is
    the usual undirected modularity. Computed from the edge list alone.
    """
    vertices = host.vertices
    _, label = np.unique(
        np.array([clusters[v] for v in vertices.tolist()]), return_inverse=True
    )
    weights = host.weights if weighted else np.ones(host.num_edges)
    src = np.searchsorted(vertices, host.sources)
    dst = np.searchsorted(vertices, host.destinations)
    total = weights.sum()
    inside = weights[label[src] == label[dst]].sum()
    volume = np.bincount(
        label, weights=np.bincount(src, weights=weights, minlength=len(vertices))
    )
    return float(inside / total - resolution * (volume**2).sum() / total**2)


def singleton_modularity(host, resolution=1.0, weighted=False):
    """Modularity when every vertex is its own cluster, which is where Leiden starts."""
    return modularity(
        host, {v: i for i, v in enumerate(host.vertices.tolist())}, resolution, weighted
    )


def disconnected_clusters(host, clusters):
    """Labels of clusters whose members are not connected through edges inside the cluster."""
    vertices = host.vertices
    n = len(vertices)
    src = np.searchsorted(vertices, host.sources)
    dst = np.searchsorted(vertices, host.destinations)
    label = np.array([clusters[v] for v in vertices.tolist()])
    inside = label[src] == label[dst]
    adjacency = sp.coo_matrix(
        (np.ones(inside.sum()), (src[inside], dst[inside])), shape=(n, n)
    )
    _, component = csgraph.connected_components(adjacency, directed=False)
    return sorted(
        int(c) for c in np.unique(label) if len(np.unique(component[label == c])) > 1
    )


def louvain_modularity(host, weighted=False, resolution=1.0, seed=1):
    """Modularity of the partition networkx's Louvain finds. A quality baseline, not an answer."""
    graph = nx.Graph()
    graph.add_nodes_from(host.vertices.tolist())
    weights = host.weights if weighted else np.ones(host.num_edges)
    for s, d, w in zip(
        host.sources.tolist(), host.destinations.tolist(), weights.tolist()
    ):
        if (
            s < d
        ):  # a symmetric list has both directions; the undirected edge counts once
            graph.add_edge(
                s, d, weight=graph.get_edge_data(s, d, {"weight": 0})["weight"] + w
            )
        elif s == d:
            graph.add_edge(
                s, s, weight=graph.get_edge_data(s, s, {"weight": 0})["weight"] + w
            )
    found = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=seed
    )
    clusters = {v: i for i, members in enumerate(found) for v in members}
    return modularity(host, clusters, resolution, weighted)
