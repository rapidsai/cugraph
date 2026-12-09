# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Algorithm registry for the contract tests.

The contract tests (tests/contract) check the binding layer: type dispatch, renumbering,
validation, lifetimes. They do not care which algorithm runs, only that its result matches an
independent oracle. Each algorithm therefore declares three things:

  run(ctx, host, vertex_dtype, weight_dtype, start, store_transposed)
                                                     build the graph, call the algorithm, and
                                                     return an Outcome of host-side arrays.
                                                     store_transposed overrides the orientation
                                                     the algorithm needs, to test rejection;
                                                     clobber_inputs overwrites the caller's arrays
                                                     after the copy.
  verify(outcome)                                    assert the outcome matches the oracle and
                                                     has the documented dtypes and sentinels.
  canonical(outcome)                                 a {key: value} view that does not depend on
                                                     internal ordering, used by the metamorphic
                                                     tests. Keys are vertex IDs or (src, dst).

To put a new algorithm under the whole contract suite, add one class here and list it in ALGOS.
"""

import collections
import dataclasses

import numpy as np
import pytest

import oracles
from testing_utils import device_array, to_host

cp = pytest.importorskip("cupy")
cg = pytest.importorskip("cugraph_python")

VERTEX_DTYPES = (np.int32, np.int64)
WEIGHT_DTYPES = (None, np.float32, np.float64)


def dtype_id(dtype):
    return "unweighted" if dtype is None else np.dtype(dtype).name


@dataclasses.dataclass
class Outcome:
    algo: "Algo"
    host: object
    vertex_dtype: type
    weight_dtype: type | None
    starts: list
    arrays: dict
    extra: dict = dataclasses.field(default_factory=dict)


def build_graph(
    ctx,
    host,
    vertex_dtype,
    weight_dtype,
    store_transposed,
    clobber_inputs=False,
    is_symmetric=False,
    do_expensive_check=False,
):
    """Copy a HostGraph to the device and build it. Returns (graph, properties).

    is_symmetric declares the edge list symmetric, and the build then asks libcugraph to verify
    that, so a host graph that is not symmetric fails here rather than inside an algorithm.
    do_expensive_check=True asks for that validation whatever the declarations are.

    clobber_inputs overwrites the caller's device arrays right after the copy, before the graph
    is built. The copy path promises not to alias them, so results must not change.
    """
    sources = device_array(host.sources, vertex_dtype)
    destinations = device_array(host.destinations, vertex_dtype)
    weights = None if weight_dtype is None else device_array(host.weights, weight_dtype)
    coo = cg.copy_from_arrays(ctx, sources, destinations, weights)
    if clobber_inputs:
        for array in (sources, destinations, weights):
            if array is not None:
                array[...] = 0
        cp.cuda.get_current_stream().synchronize()
    return cg.create_graph(
        coo,
        store_transposed=store_transposed,
        is_symmetric=is_symmetric,
        is_multigraph=True,
        do_expensive_check=is_symmetric or do_expensive_check,
    )


def _retained(graph, properties, device_arrays):
    """What a run leaves behind: the objects that own the data, and the raw device results.

    Lifetime tests release the owners in different orders and then read the device results.
    """
    return {
        "owners": {"graph": graph, "properties": properties},
        "device": tuple(device_arrays),
    }


class Algo:
    name = ""
    store_transposed = False
    symmetric = False  # the algorithm needs a graph declared (and verified) symmetric

    def _orientation(self, store_transposed):
        return self.store_transposed if store_transposed is None else store_transposed

    def effective_host(self, host, weight_dtype):
        if weight_dtype is not None and host.weights is None:
            return host.with_weights()
        return host

    def run(
        self,
        ctx,
        host,
        vertex_dtype,
        weight_dtype=None,
        start=None,
        store_transposed=None,
        clobber_inputs=False,
        do_expensive_check=False,
    ):
        raise NotImplementedError

    def verify(self, outcome):
        raise NotImplementedError

    def canonical(self, outcome):
        raise NotImplementedError

    def same_result(self, expected, got, weight_dtype=None):
        """Compare two canonical() views. Floating point results compare within atol."""
        assert expected.keys() == got.keys()
        assert expected == got

    def __repr__(self):
        return self.name


class Bfs(Algo):
    name = "bfs"
    store_transposed = False

    def run(
        self,
        ctx,
        host,
        vertex_dtype,
        weight_dtype=None,
        start=None,
        store_transposed=None,
        clobber_inputs=False,
        do_expensive_check=False,
    ):
        host = self.effective_host(host, weight_dtype)
        starts = [int(host.sources[0]) if start is None else int(start)]
        graph, properties = build_graph(
            ctx,
            host,
            vertex_dtype,
            weight_dtype,
            self._orientation(store_transposed),
            clobber_inputs,
            self.symmetric,
            do_expensive_check,
        )
        vertices, distances, predecessors = cg.bfs(
            graph,
            cg.prepare_vertices(graph, starts, do_expensive_check=do_expensive_check),
            compute_predecessors=True,
            do_expensive_check=do_expensive_check,
        )
        arrays = {
            "vertices": to_host(vertices),
            "distances": to_host(distances),
            "predecessors": to_host(predecessors),
        }
        extra = _retained(graph, properties, (vertices, distances, predecessors))
        return Outcome(self, host, vertex_dtype, weight_dtype, starts, arrays, extra)

    def distances(self, outcome):
        sentinel = np.iinfo(outcome.vertex_dtype).max
        a = outcome.arrays
        return {
            int(v): (None if d == sentinel else int(d))
            for v, d in zip(a["vertices"].tolist(), a["distances"].tolist())
        }

    def verify(self, outcome):
        a, host = outcome.arrays, outcome.host
        for key in ("vertices", "distances", "predecessors"):
            assert a[key].dtype == outcome.vertex_dtype, f"{key} dtype"
        assert sorted(a["vertices"].tolist()) == host.vertices.tolist()
        got = self.distances(outcome)
        assert got == oracles.bfs_distances(host, outcome.starts)
        predecessors = dict(zip(a["vertices"].tolist(), a["predecessors"].tolist()))
        oracles.check_bfs_predecessors(host, outcome.starts, got, predecessors)

    def canonical(self, outcome):
        return self.distances(outcome)


class PageRank(Algo):
    name = "pagerank"
    store_transposed = True
    alpha = 0.85

    # float32 cannot reach float64 convergence thresholds: below ~1e-6 the L1 change can sit above
    # epsilon forever. The score error is bounded by epsilon * alpha / (1 - alpha), about 6e-6 for
    # float32, inside atol. Both atol values are far below the scale of any real mistake (wrong
    # weights or a wrong vertex mapping move scores by 1e-2 or more).
    epsilon = {np.float32: 1e-6, np.float64: 1e-12}
    atol = {np.float32: 2e-5, np.float64: 1e-8}

    def score_dtype(self, weight_dtype):
        return np.float32 if weight_dtype is None else weight_dtype

    def run(
        self,
        ctx,
        host,
        vertex_dtype,
        weight_dtype=None,
        start=None,
        store_transposed=None,
        clobber_inputs=False,
        do_expensive_check=False,
    ):
        host = self.effective_host(host, weight_dtype)
        score_dtype = self.score_dtype(weight_dtype)
        graph, properties = build_graph(
            ctx,
            host,
            vertex_dtype,
            weight_dtype,
            self._orientation(store_transposed),
            clobber_inputs,
            self.symmetric,
            do_expensive_check,
        )
        vertices, scores, iterations, converged = cg.pagerank(
            graph,
            None if weight_dtype is None else properties[0],
            alpha=self.alpha,
            epsilon=self.epsilon[score_dtype],
            max_iterations=10_000,
            do_expensive_check=do_expensive_check,
        )
        arrays = {"vertices": to_host(vertices), "scores": to_host(scores)}
        extra = _retained(graph, properties, (vertices, scores))
        extra.update(iterations=iterations, converged=converged)
        return Outcome(self, host, vertex_dtype, weight_dtype, [], arrays, extra)

    def scores(self, outcome):
        a = outcome.arrays
        return dict(zip(a["vertices"].tolist(), a["scores"].tolist()))

    def verify(self, outcome):
        a, host = outcome.arrays, outcome.host
        score_dtype = self.score_dtype(outcome.weight_dtype)
        assert a["vertices"].dtype == outcome.vertex_dtype
        assert a["scores"].dtype == score_dtype
        assert outcome.extra["converged"] and outcome.extra["iterations"] >= 1
        assert sorted(a["vertices"].tolist()) == host.vertices.tolist()
        got = self.scores(outcome)
        expected = oracles.pagerank(
            host, self.alpha, weighted=outcome.weight_dtype is not None
        )
        tolerance = self.atol[score_dtype]
        worst = max(abs(got[v] - expected[v]) for v in expected)
        assert worst <= tolerance, f"worst score error {worst} exceeds {tolerance}"
        assert abs(sum(got.values()) - 1.0) <= 1e-4

    def canonical(self, outcome):
        return self.scores(outcome)

    def same_result(self, expected, got, weight_dtype=None):
        assert expected.keys() == got.keys()
        atol = self.atol[self.score_dtype(weight_dtype)]
        assert max(abs(expected[k] - got[k]) for k in expected) <= atol


class NeighborSample(Algo):
    """One hop with fan-out >= every out-degree, no replacement: returns exactly the out-edges."""

    name = "neighbor_sample"
    store_transposed = False

    def run(
        self,
        ctx,
        host,
        vertex_dtype,
        weight_dtype=None,
        start=None,
        store_transposed=None,
        clobber_inputs=False,
        do_expensive_check=False,
    ):
        host = self.effective_host(host, weight_dtype)
        starts = host.vertices.tolist()
        graph, properties = build_graph(
            ctx,
            host,
            vertex_dtype,
            weight_dtype,
            self._orientation(store_transposed),
            clobber_inputs,
            self.symmetric,
            do_expensive_check,
        )
        sources, destinations, hops, sampled, offsets = cg.neighbor_sample(
            graph,
            cg.RngState(0),
            starting_vertices=starts,
            fan_out=[max(host.out_degrees().values())],
            edge_properties=properties,
            sampling_options=cg.SamplingOptions(
                return_hops=True, with_replacement=False
            ),
            do_expensive_check=do_expensive_check,
        )
        arrays = {
            "sources": to_host(sources),
            "destinations": to_host(destinations),
            "hops": to_host(hops),
            "sampled": [to_host(column) for column in sampled],
        }
        extra = _retained(graph, properties, (sources, destinations, hops, *sampled))
        extra["offsets"] = offsets
        return Outcome(self, host, vertex_dtype, weight_dtype, starts, arrays, extra)

    def edges(self, outcome):
        a = outcome.arrays
        return collections.Counter(
            zip(a["sources"].tolist(), a["destinations"].tolist())
        )

    def verify(self, outcome):
        a, host = outcome.arrays, outcome.host
        assert a["sources"].dtype == outcome.vertex_dtype
        assert a["destinations"].dtype == outcome.vertex_dtype
        assert outcome.extra["offsets"] is None
        assert set(a["hops"].tolist()) <= {0}
        assert self.edges(outcome) == oracles.exhaustive_sample(host, outcome.starts)
        if outcome.weight_dtype is None:
            assert a["sampled"] == []
            return
        assert len(a["sampled"]) == 1
        column = a["sampled"][0]
        assert column.dtype == outcome.weight_dtype
        expected = dict(
            zip(zip(host.sources.tolist(), host.destinations.tolist()), host.weights)
        )
        for edge, value in zip(
            zip(a["sources"].tolist(), a["destinations"].tolist()), column
        ):
            assert value == expected[edge], f"sampled property of {edge}"

    def canonical(self, outcome):
        return dict(self.edges(outcome))


class Leiden(Algo):
    """Leiden community detection, on the symmetric form of the graph.

    The result is not unique, so verify() checks what must hold for any valid clustering instead
    of comparing to one answer: the labels cover the vertices densely, the modularity the library
    reports is the modularity of the clustering it returned (computed independently from the edge
    list), and the clustering is no worse than the all-singletons start. Connectivity of each
    community is not checked here: libcugraph does not guarantee it (test_findings.py).
    """

    name = "leiden"
    store_transposed = False
    symmetric = True
    resolution = 1.0
    seed = 0
    max_level = 100

    # Modularity is a sum over edges. float32 runs accumulate rounding on large graphs; a wrong
    # clustering or a wrong reported value is off by 1e-2 or more.
    atol = {np.float32: 1e-4, np.float64: 1e-9}

    def effective_host(self, host, weight_dtype):
        return super().effective_host(host, weight_dtype).symmetrized()

    def compute_dtype(self, weight_dtype):
        return np.float32 if weight_dtype is None else weight_dtype

    def run(
        self,
        ctx,
        host,
        vertex_dtype,
        weight_dtype=None,
        start=None,
        store_transposed=None,
        clobber_inputs=False,
        do_expensive_check=False,
    ):
        host = self.effective_host(host, weight_dtype)
        graph, properties = build_graph(
            ctx,
            host,
            vertex_dtype,
            weight_dtype,
            self._orientation(store_transposed),
            clobber_inputs,
            self.symmetric,
            do_expensive_check,
        )
        vertices, clusters, levels, modularity = cg.leiden(
            graph,
            cg.RngState(self.seed),
            None if weight_dtype is None else properties[0],
            max_level=self.max_level,
            resolution=self.resolution,
            do_expensive_check=do_expensive_check,
        )
        arrays = {"vertices": to_host(vertices), "clusters": to_host(clusters)}
        extra = _retained(graph, properties, (vertices, clusters))
        extra.update(levels=levels, modularity=modularity)
        return Outcome(self, host, vertex_dtype, weight_dtype, [], arrays, extra)

    def clusters(self, outcome):
        a = outcome.arrays
        return dict(zip(a["vertices"].tolist(), a["clusters"].tolist()))

    def verify(self, outcome):
        a, host = outcome.arrays, outcome.host
        weighted = outcome.weight_dtype is not None
        tolerance = self.atol[self.compute_dtype(outcome.weight_dtype)]
        assert a["vertices"].dtype == outcome.vertex_dtype
        assert a["clusters"].dtype == outcome.vertex_dtype
        assert sorted(a["vertices"].tolist()) == host.vertices.tolist()

        clusters = self.clusters(outcome)
        labels = sorted(set(clusters.values()))
        assert labels == list(range(len(labels))), (
            "cluster labels are not a dense range from 0"
        )

        reported = outcome.extra["modularity"]
        assert isinstance(reported, float)
        actual = oracles.modularity(host, clusters, self.resolution, weighted)
        assert abs(reported - actual) <= tolerance, (
            f"reported modularity {reported} but the clustering has {actual}"
        )
        singletons = oracles.singleton_modularity(host, self.resolution, weighted)
        assert actual >= singletons - tolerance, "worse than putting every vertex alone"
        assert 1 <= outcome.extra["levels"] <= self.max_level

    def canonical(self, outcome):
        return self.clusters(outcome)

    def same_result(self, expected, got, weight_dtype=None):
        """Equal as partitions: the same vertices are grouped together, whatever the labels."""
        assert expected.keys() == got.keys()
        assert _partition(expected) == _partition(got)


def _partition(clusters):
    groups = collections.defaultdict(set)
    for vertex, label in clusters.items():
        groups[label].add(vertex)
    return {frozenset(members) for members in groups.values()}


def bfs_outcome(graph, host, vertex_dtype=np.int32):
    """BFS on an already-built graph, as an Outcome that BFS.verify can check."""
    start = int(host.sources[0])
    vertices, distances, predecessors = cg.bfs(
        graph, cg.prepare_vertices(graph, [start]), compute_predecessors=True
    )
    arrays = {
        "vertices": to_host(vertices),
        "distances": to_host(distances),
        "predecessors": to_host(predecessors),
    }
    return Outcome(BFS, host, vertex_dtype, None, [start], arrays)


BFS = Bfs()
PAGERANK = PageRank()
NEIGHBOR_SAMPLE = NeighborSample()
LEIDEN = Leiden()
ALGOS = (BFS, PAGERANK, NEIGHBOR_SAMPLE, LEIDEN)


def assert_context_healthy(ctx):
    """A failed call must not poison the context. Run a small known-good computation on it."""
    from graphs import ZOO

    BFS.verify(BFS.run(ctx, ZOO["path"], np.int32))
