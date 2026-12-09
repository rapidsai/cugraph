# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side graph model, a zoo of degenerate graphs, and seeded structural families.

Everything here is plain numpy, independent of cugraph_python. Tests build the same graph on the
device and in the oracle, so the oracle never shares code or renumbering with the library.

Weights are a deterministic function of the endpoints, so parallel edges always agree. That keeps
expected values well defined for multigraphs.
"""

import collections
import dataclasses

import numpy as np


def edge_weight(sources, destinations):
    """Weight of each edge as a function of its endpoints only. Values are exact in float32."""
    return 1.0 + ((np.asarray(sources) * 7 + np.asarray(destinations) * 3) % 5).astype(
        np.float64
    )


@dataclasses.dataclass(frozen=True)
class HostGraph:
    name: str
    sources: np.ndarray
    destinations: np.ndarray
    weights: np.ndarray | None = None

    @classmethod
    def from_edges(cls, name, edges):
        edges = list(edges)
        sources = np.array([s for s, _ in edges], dtype=np.int64)
        destinations = np.array([d for _, d in edges], dtype=np.int64)
        return cls(name, sources, destinations)

    @property
    def num_edges(self):
        return len(self.sources)

    @property
    def vertices(self):
        return np.unique(np.concatenate([self.sources, self.destinations]))

    def edge_counts(self):
        return collections.Counter(
            zip(self.sources.tolist(), self.destinations.tolist())
        )

    def out_degrees(self):
        return collections.Counter(self.sources.tolist())

    def with_weights(self):
        return dataclasses.replace(
            self, weights=edge_weight(self.sources, self.destinations)
        )

    def symmetrized(self):
        """The same graph with a reversed copy of every non-loop edge appended.

        The adjacency matrix of the result is symmetric whatever the weights were: entry (u, v)
        and entry (v, u) are both the total weight of the original u -> v and v -> u edges.
        Weights travel with their edges. A self-loop is listed once, as in a symmetric edge list.
        Algorithms defined on undirected graphs (Leiden) take this form of a graph.
        """
        keep = self.sources != self.destinations
        weights = (
            None
            if self.weights is None
            else np.concatenate([self.weights, self.weights[keep]])
        )
        return dataclasses.replace(
            self,
            sources=np.concatenate([self.sources, self.destinations[keep]]),
            destinations=np.concatenate([self.destinations, self.sources[keep]]),
            weights=weights,
        )

    def relabeled(self, new_ids):
        """Rename the i-th smallest vertex to new_ids[i]. Weights are carried with their edges."""
        new_ids = np.asarray(new_ids, dtype=np.int64)
        old = self.vertices
        assert len(new_ids) == len(old) and len(set(new_ids.tolist())) == len(old)
        return dataclasses.replace(
            self,
            sources=new_ids[np.searchsorted(old, self.sources)],
            destinations=new_ids[np.searchsorted(old, self.destinations)],
        )

    def reordered(self, order):
        order = np.asarray(order)
        weights = None if self.weights is None else self.weights[order]
        return dataclasses.replace(
            self,
            sources=self.sources[order],
            destinations=self.destinations[order],
            weights=weights,
        )


# --------------------------------------------------------------------------------------------
# Degenerate and hand-shaped graphs. Small enough to reason about; shapes the algorithms treat
# differently (dangling vertices, unreachable vertices, loops, parallel edges).
# --------------------------------------------------------------------------------------------
def _zoo():
    complete = [(i, j) for i in range(5) for j in range(5) if i != j]
    tree = [(i, 2 * i + 1) for i in range(7)] + [(i, 2 * i + 2) for i in range(7)]
    graphs = {
        "single_edge": [(3, 4)],
        "path": [(i, i + 1) for i in range(6)],
        "cycle": [(i, (i + 1) % 5) for i in range(5)],
        "out_star": [(0, i) for i in range(1, 7)],
        "in_star": [(i, 0) for i in range(1, 7)],
        "complete": complete,
        "binary_tree": [(s, d) for s, d in tree if d < 15],
        "two_components": [(0, 1), (1, 2), (10, 11), (11, 10)],
        "self_loop_only": [(7, 7)],
        "self_loops_and_edges": [(0, 0), (0, 1), (1, 1), (1, 2)],
        "parallel_edges": [(1, 2), (1, 2), (1, 3), (2, 1), (3, 1)],
    }
    return {name: HostGraph.from_edges(name, edges) for name, edges in graphs.items()}


ZOO = _zoo()


# --------------------------------------------------------------------------------------------
# Seeded structural families. These supply the structure the zoo does not: skewed degrees,
# regular grids, acyclic graphs, and a real social network.
# --------------------------------------------------------------------------------------------
def _from_networkx(name, graph, symmetric):
    import networkx as nx

    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    edges = list(graph.edges())
    if symmetric:
        edges = edges + [(d, s) for s, d in edges if s != d]
    return HostGraph.from_edges(name, edges)


def erdos_renyi(seed, vertices=60, edges=300):
    rng = np.random.RandomState(seed)
    if vertices * vertices <= 10_000_000:
        pairs = rng.choice(vertices * vertices, size=edges, replace=False)
    else:
        # choice(replace=False) materializes a permutation of all V*V pairs. Draw and de-duplicate.
        pairs = np.unique(
            rng.randint(0, vertices * vertices, size=2 * edges, dtype=np.int64)
        )
        while len(pairs) < edges:
            extra = rng.randint(0, vertices * vertices, size=edges, dtype=np.int64)
            pairs = np.unique(np.concatenate([pairs, extra]))
        pairs = rng.permutation(pairs)[:edges]
    return HostGraph.from_edges(
        f"erdos_renyi_{seed}", [(int(p // vertices), int(p % vertices)) for p in pairs]
    )


def power_law(seed, vertices=80):
    import networkx as nx

    return _from_networkx(
        f"power_law_{seed}",
        nx.barabasi_albert_graph(vertices, 3, seed=seed),
        symmetric=True,
    )


def grid(seed, side=8):
    import networkx as nx

    return _from_networkx(f"grid_{side}", nx.grid_2d_graph(side, side), symmetric=True)


def random_dag(seed, vertices=60, density=0.08):
    rng = np.random.RandomState(seed)
    edges = [
        (i, j)
        for i in range(vertices)
        for j in range(i + 1, vertices)
        if rng.random_sample() < density
    ]
    return HostGraph.from_edges(f"random_dag_{seed}", edges)


def karate(seed=0):
    import networkx as nx

    return _from_networkx("karate", nx.karate_club_graph(), symmetric=True)


def ring_of_cliques(seed=0, cliques=8, size=6):
    """`cliques` complete graphs of `size` vertices, each joined to the next by one edge.

    The community structure is unambiguous: every clique is a community. `seed` is unused; the
    graph is deterministic. Vertex i belongs to clique i // size.
    """
    edges = []
    for c in range(cliques):
        base = c * size
        edges += [(base + i, base + j) for i in range(size) for j in range(i + 1, size)]
        edges.append((base + size - 1, ((c + 1) % cliques) * size))
    edges += [(d, s) for s, d in edges]
    return HostGraph.from_edges(f"ring_of_cliques_{cliques}x{size}", edges)


def planted_partition(seed, blocks=4, size=40, p_in=0.3, p_out=0.01):
    """A stochastic block model: dense inside each block, sparse between. Block of v is v // size."""
    import networkx as nx

    probabilities = [
        [p_in if i == j else p_out for j in range(blocks)] for i in range(blocks)
    ]
    graph = nx.stochastic_block_model([size] * blocks, probabilities, seed=seed)
    return _from_networkx(f"planted_{blocks}x{size}_{seed}", graph, symmetric=True)


FAMILIES = {
    "erdos_renyi": erdos_renyi,
    "power_law": power_law,
    "grid": grid,
    "random_dag": random_dag,
    "karate": karate,
    "ring_of_cliques": ring_of_cliques,
    "planted_partition": planted_partition,
}


def family(name, seed=7):
    return FAMILIES[name](seed)
