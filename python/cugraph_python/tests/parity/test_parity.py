# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Old-versus-new parity. Opt in with ``-m parity``.

TEMPORARY. These tests exist to show that cugraph_python gives the same answers as the cugraph
package it replaces, on graphs both can represent. Delete this directory when cugraph retires.

They compare answers, not implementations: where several answers are valid (BFS predecessors,
which edges a random sample picks) only the invariant part is compared, and the shared oracles in
tests/oracles.py remain the judge of correctness. Parity answers a different question: would a
user who switches packages see different results?
"""

import json
import pathlib
import subprocess
import sys

import pytest

import numpy as np

from graphs import FAMILIES, family
import oracles
from registry import LEIDEN, PAGERANK, build_graph
from testing_utils import to_host

pytestmark = pytest.mark.parity

cg = pytest.importorskip("cugraph_python")
cudf = pytest.importorskip("cudf")
cugraph = pytest.importorskip("cugraph")

FAMILY_NAMES = list(FAMILIES)


def _old_graph(host, weighted=False):
    frame = cudf.DataFrame(
        {
            "src": host.sources.astype(np.int32),
            "dst": host.destinations.astype(np.int32),
            **({"w": host.weights.astype(np.float32)} if weighted else {}),
        }
    )
    graph = cugraph.Graph(directed=True)
    graph.from_cudf_edgelist(
        frame,
        source="src",
        destination="dst",
        edge_attr="w" if weighted else None,
        renumber=True,
    )
    return graph


def _id_patterns(host):
    """The same topology under the numbering schemes users actually have."""
    yield "contiguous", host
    yield "offset", host.relabeled(host.vertices + 1_000_000)
    yield "sparse", host.relabeled(host.vertices * 97 + 5)


CASES = [
    pytest.param(host, id=f"{name}-{pattern}")
    for name in FAMILY_NAMES
    for pattern, host in _id_patterns(family(name))
]


@pytest.mark.parametrize("host", CASES)
def test_bfs_distances_match_the_old_package(ctx, host):
    start = int(host.sources[0])
    old = cugraph.bfs(_old_graph(host), start, return_predecessors=False).to_pandas()
    expected = dict(zip(old["vertex"].tolist(), old["distance"].tolist()))

    graph, _ = build_graph(ctx, host, np.int32, None, False)
    vertices, distances, _ = cg.bfs(graph, cg.prepare_vertices(graph, [start]))
    got = dict(zip(to_host(vertices).tolist(), to_host(distances).tolist()))

    assert got == expected


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("host", CASES)
def test_pagerank_scores_match_the_old_package(ctx, host, weighted):
    host = host.with_weights() if weighted else host
    old = cugraph.pagerank(
        _old_graph(host, weighted), alpha=0.85, tol=1e-6, max_iter=1000
    )
    expected = dict(zip(*(old[c].to_pandas().tolist() for c in ("vertex", "pagerank"))))

    outcome = PAGERANK.run(ctx, host, np.int32, np.float32 if weighted else None)
    got = PAGERANK.scores(outcome)

    assert got.keys() == expected.keys()
    assert max(abs(got[v] - expected[v]) for v in got) <= 2 * PAGERANK.atol[np.float32]


# The old sampling entry point is run in a child process. If the old library crashes the
# interpreter, that is reported as a skip with the exit status instead of killing the session.
_OLD_SAMPLE = """
import json, sys, cudf, cugraph, numpy as np
sources, destinations, starts = (np.array(a, dtype=np.int32) for a in json.load(sys.stdin))
frame = cudf.DataFrame({"src": sources, "dst": destinations})
graph = cugraph.Graph(directed=True)
graph.from_cudf_edgelist(frame, source="src", destination="dst", renumber=True)
degree = int(np.bincount(sources).max())
result = cugraph.homogeneous_neighbor_sample(
    graph, cudf.Series(starts), cudf.Series(np.arange(len(starts) + 1, dtype=np.int32)[:1]),
    [degree], with_replacement=False, return_offsets=False,
)
frame = result[0] if isinstance(result, tuple) else result
print(json.dumps(sorted(zip(frame["sources"].to_pandas().tolist(),
                            frame["destinations"].to_pandas().tolist()))))
"""


def test_exhaustive_neighbor_sample_matches_the_old_package(ctx):
    from registry import NEIGHBOR_SAMPLE

    host = family("erdos_renyi")
    starts = host.vertices.tolist()
    child = subprocess.run(
        [sys.executable, "-c", _OLD_SAMPLE],
        input=json.dumps([host.sources.tolist(), host.destinations.tolist(), starts]),
        capture_output=True,
        text=True,
        cwd=pathlib.Path(__file__).parent,
    )
    if child.returncode != 0:
        pytest.skip(
            f"old cugraph sampling failed in a child process (exit {child.returncode})"
        )
    old_edges = sorted(map(tuple, json.loads(child.stdout.splitlines()[-1])))

    outcome = NEIGHBOR_SAMPLE.run(ctx, host, np.int32)
    new_edges = sorted(
        zip(outcome.arrays["sources"].tolist(), outcome.arrays["destinations"].tolist())
    )
    assert new_edges == old_edges


@pytest.mark.parametrize("name", ["karate", "ring_of_cliques", "planted_partition"])
def test_leiden_quality_matches_the_old_package(ctx, name):
    """Leiden is randomized, so partitions differ. Compare what they are for: modularity."""
    cudf = pytest.importorskip("cudf")
    cugraph = pytest.importorskip("cugraph")
    host = LEIDEN.effective_host(family(name), None)
    # One listing per undirected edge. Duplicates collapse, which scales every weight uniformly
    # and leaves modularity unchanged.
    pairs = np.unique(
        np.stack([host.sources, host.destinations], axis=1)[
            host.sources <= host.destinations
        ],
        axis=0,
    ).astype(np.int32)
    frame = cudf.DataFrame({"src": pairs[:, 0], "dst": pairs[:, 1]})
    graph = cugraph.Graph(directed=False)
    graph.from_cudf_edgelist(frame, source="src", destination="dst", renumber=True)
    old, _ = cugraph.leiden(graph, max_iter=100, resolution=1.0)
    old_clusters = dict(
        zip(old["vertex"].to_pandas().tolist(), old["partition"].to_pandas().tolist())
    )

    outcome = LEIDEN.run(ctx, family(name), np.int32, None)
    new_clusters = LEIDEN.canonical(outcome)

    assert new_clusters.keys() == old_clusters.keys()
    new_q = oracles.modularity(host, new_clusters)
    old_q = oracles.modularity(host, old_clusters)
    assert new_q >= old_q - 0.02, (new_q, old_q)
