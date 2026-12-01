# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Known defects found while building the contract suite.

Each test states the behavior the library should have. They are strict xfails: the suite stays
green while the defect exists, and starts failing (XPASS) the moment it is fixed, which is the
cue to delete the xfail marker and keep the test as a regression test.

Each test accepts any reasonable resolution, not one particular fix.
"""

import pytest

import numpy as np

import oracles
from graphs import HostGraph
from registry import build_graph
from testing_utils import device_array, to_host

cp = pytest.importorskip("cupy")
cg = pytest.importorskip("cugraph_python")


def _graph(ctx, sources, destinations, dtype=np.int32, transposed=False, **kwargs):
    coo = cg.copy_from_arrays(
        ctx, device_array(sources, dtype), device_array(destinations, dtype), **kwargs
    )
    return cg.create_graph(coo, store_transposed=transposed)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 1: prepare_vertices and neighbor_sample coerce IDs with int(), so 1.5 silently "
        "means vertex 1 and the string '10' means vertex 10. Non-integers should be rejected."
    ),
)
@pytest.mark.parametrize("bad_id", [1.5, "10"], ids=["float", "string"])
def test_non_integer_vertex_ids_are_rejected(ctx, bad_id):
    graph, _ = _graph(ctx, [1, 10], [10, 2])
    with pytest.raises((TypeError, ValueError)):
        cg.prepare_vertices(graph, [bad_id])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 2: vertex ID -1 is accepted by create_graph but cannot be addressed afterwards "
        "(prepare_vertices says it is absent) because -1 is cugraph's invalid-vertex sentinel. "
        "It also cannot be told apart from 'no predecessor' in BFS output. Reject -1 at "
        "construction, or make it addressable."
    ),
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64], ids=["int32", "int64"])
def test_a_vertex_the_graph_accepted_can_be_used(ctx, dtype):
    try:
        graph, _ = _graph(ctx, [-1, 0], [0, 1], dtype)
    except ValueError:
        return  # rejecting the reserved ID at construction is a valid resolution
    cg.prepare_vertices(graph, [-1])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 4: fan_out=[0] raises RuntimeError('std::get: wrong index for variant'), an "
        "internal std::bad_variant_access. It should return no edges or raise ValueError."
    ),
)
def test_zero_fan_out_is_defined_behavior(ctx):
    graph, _ = _graph(ctx, [10, 10, 20], [20, 30, 40])
    try:
        sources, destinations, *_ = cg.neighbor_sample(
            graph, cg.RngState(0), starting_vertices=[10], fan_out=[0]
        )
    except ValueError:
        return
    assert len(cp.from_dlpack(sources)) == 0 == len(cp.from_dlpack(destinations))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 5: an empty edge list raises ValueError('... must not be null'), which blames a "
        "null pointer (CuPy's empty arrays have one). The message should say the edge list is "
        "empty, or an empty graph should be supported."
    ),
)
def test_empty_edge_list_has_an_accurate_error(ctx):
    empty = device_array([], np.int32)
    with pytest.raises(ValueError, match="empty"):
        cg.copy_from_arrays(ctx, empty, empty)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 6: negative indexing of EdgeProperties raises TypeError. Sequence protocol "
        "expects properties[-1] to be the last element."
    ),
)
def test_edge_properties_support_negative_indexing(ctx):
    _, properties = _graph(
        ctx, [1, 2], [2, 1], edge_properties=[device_array([1.0, 2.0], np.float32)]
    )
    assert properties[-1] is not None


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 7: C++ precondition failures reach Python as RuntimeError whose message embeds "
        "the library's source path, the full C++ template signature, and a ~46-frame native "
        "stack trace ('cuGraph failure at file=/home/...'). Build-machine paths should not "
        "leak, and invalid arguments are ValueError by convention."
    ),
)
def test_invalid_parameter_errors_do_not_leak_source_paths(ctx):
    graph, _ = _graph(ctx, [1, 2], [2, 1], transposed=True)
    with pytest.raises(ValueError) as error:
        cg.pagerank(graph, alpha=2.0)
    assert "file=" not in str(error.value)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 8: weights or edge_properties that are not 1-D device arrays (0-D, 2-D, host "
        "numpy, None) fail with RuntimeError('std::bad_cast'), a leaked internal exception. The "
        "endpoint arguments reject the same inputs with TypeError. Properties should do likewise."
    ),
)
@pytest.mark.parametrize(
    "bad_property",
    [
        pytest.param(lambda: cp.asarray(1.0, dtype=cp.float32), id="zero_dimensional"),
        pytest.param(
            lambda: device_array([[1.0], [2.0], [3.0]], np.float32),
            id="two_dimensional",
        ),
        pytest.param(lambda: np.ones(3, np.float32), id="host_numpy"),
        pytest.param(lambda: None, id="none"),
    ],
)
def test_malformed_edge_properties_are_rejected_cleanly(ctx, bad_property):
    sources, destinations = (
        device_array([1, 2, 3], np.int32),
        device_array([2, 3, 1], np.int32),
    )
    with pytest.raises((TypeError, ValueError)):
        cg.copy_from_arrays(
            ctx, sources, destinations, edge_properties=[bad_property()]
        )


# Nine vertices, undirected pairs listed once as (u, v, weight). Found by a randomized search
# against networkx connected components, then minimized. Resolution 2.0 on float64 weights makes
# libcugraph return the community {3, 4}, whose two members share no edge.
_DISCONNECTED_PAIRS = [
    (0, 4, 1),
    (0, 5, 5),
    (0, 7, 3),
    (0, 9, 5),
    (1, 4, 2),
    (1, 5, 3),
    (1, 8, 1),
    (2, 7, 1),
    (2, 8, 2),
    (3, 5, 1),
    (3, 9, 1),
    (4, 5, 3),
    (4, 9, 3),
    (5, 7, 2),
    (5, 8, 2),
    (7, 8, 2),
]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 9: Leiden returns communities that are not connected (vertices 3 and 4 share a "
        "community but no edge). Connectivity is the property that separates Leiden from Louvain. "
        "The old cugraph.leiden gives the same answer, so this is in libcugraph, not the binding."
    ),
)
def test_leiden_communities_are_connected(ctx):
    pairs = _DISCONNECTED_PAIRS
    host = HostGraph(
        "finding9",
        np.array([u for u, v, w in pairs] + [v for u, v, w in pairs]),
        np.array([v for u, v, w in pairs] + [u for u, v, w in pairs]),
        np.array([w for u, v, w in pairs] * 2, dtype=np.float64),
    )
    graph, properties = build_graph(
        ctx, host, np.int32, np.float64, False, is_symmetric=True
    )
    vertices, clusters, _, _ = cg.leiden(
        graph, cg.RngState(0), properties[0], resolution=2.0
    )
    labels = dict(zip(to_host(vertices).tolist(), to_host(clusters).tolist()))
    assert oracles.disconnected_clusters(host, labels) == []


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING 10: do_expensive_check is accepted by leiden but libcugraph's Leiden has no checks "
        "behind it at any level (leiden, leiden_dendrogram, flatten_dendrogram all say 'nothing to "
        "do'). Negative edge weights are therefore accepted with the flag on, although pagerank "
        "rejects them. Leiden should reject them when the flag is set. A FIXME in "
        "cpp/src/community/leiden_impl.cuh tracks the libcugraph side."
    ),
)
def test_leiden_rejects_negative_weights_when_checked(ctx):
    sources = [0, 1, 1, 2, 2, 0]
    destinations = [1, 0, 2, 1, 0, 2]
    weights = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0]
    coo = cg.copy_from_arrays(
        ctx,
        device_array(sources, np.int32),
        device_array(destinations, np.int32),
        edge_properties=[device_array(weights, np.float64)],
    )
    graph, properties = cg.create_graph(coo, is_symmetric=True, do_expensive_check=True)
    with pytest.raises((ValueError, RuntimeError)):
        cg.leiden(graph, cg.RngState(0), properties[0], do_expensive_check=True)
