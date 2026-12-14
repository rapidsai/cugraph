# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input validation at the binding boundary.

Bad input must raise a Python exception of a defined type, never crash the interpreter, and
leave the context usable. The table below is the contract for argument shapes, dtypes, lengths,
and parameter ranges. Algorithm results are not checked here.

Error types: ``TypeError`` when the argument is the wrong kind of object (rejected by the binding
signature), ``ValueError`` when the library rejects a well-typed value. Invalid numeric
parameters that reach the C++ precondition checks may surface as ``RuntimeError``.
"""

import pytest

import numpy as np

from graphs import ZOO
from registry import BFS, assert_context_healthy, build_graph
from testing_utils import device_array

cp = pytest.importorskip("cupy")
cg = pytest.importorskip("cugraph_python")

INT32 = np.int32


def _edges(ctx, **kwargs):
    return cg.copy_from_arrays(
        ctx,
        device_array([10, 10, 20], INT32),
        device_array([20, 30, 40], INT32),
        **kwargs,
    )


def _graph(ctx, transposed=False):
    weights = device_array([1.0, 2.0, 3.0], np.float32)
    return cg.create_graph(_edges(ctx, weights=weights), store_transposed=transposed)


def _symmetric_graph(ctx, transposed=False):
    """The _graph edges listed in both directions, declared symmetric and verified."""
    weights = device_array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0], np.float32)
    coo = cg.copy_from_arrays(
        ctx,
        device_array([10, 10, 20, 20, 30, 40], INT32),
        device_array([20, 30, 40, 10, 10, 20], INT32),
        weights=weights,
    )
    return cg.create_graph(
        coo, store_transposed=transposed, is_symmetric=True, do_expensive_check=True
    )


def _sample(ctx, **kwargs):
    graph, properties = _graph(ctx)
    options = dict(starting_vertices=[10], fan_out=[1])
    options.update(kwargs)
    return cg.neighbor_sample(graph, cg.RngState(0), **options)


def _leiden_integer_weights(ctx):
    coo = cg.copy_from_arrays(
        ctx,
        device_array([10, 10, 20, 20, 30, 40], INT32),
        device_array([20, 30, 40, 10, 10, 20], INT32),
        edge_properties=[device_array([1, 2, 3, 1, 2, 3], INT32)],
    )
    graph, properties = cg.create_graph(coo, is_symmetric=True)
    return cg.leiden(graph, cg.RngState(0), weights=properties[0])


def _device(values, dtype):
    return device_array(values, dtype)


BAD_COPY = [
    (
        "host_numpy_arrays",
        lambda c: cg.copy_from_arrays(c, np.array([1], INT32), np.array([2], INT32)),
        TypeError,
        None,
    ),
    ("python_lists", lambda c: cg.copy_from_arrays(c, [1], [2]), TypeError, None),
    ("none_endpoints", lambda c: cg.copy_from_arrays(c, None, None), TypeError, None),
    (
        "two_dimensional",
        lambda c: cg.copy_from_arrays(
            c, _device([[1, 2]], INT32), _device([[2, 3]], INT32)
        ),
        TypeError,
        None,
    ),
    (
        "not_a_context",
        lambda c: cg.copy_from_arrays(None, _device([1], INT32), _device([2], INT32)),
        TypeError,
        None,
    ),
    (
        "length_mismatch",
        lambda c: cg.copy_from_arrays(c, _device([1, 2], INT32), _device([2], INT32)),
        ValueError,
        "length",
    ),
    (
        "endpoint_dtype_mismatch",
        lambda c: cg.copy_from_arrays(c, _device([1], INT32), _device([2], np.int64)),
        ValueError,
        "dtype",
    ),
    (
        "float_endpoints",
        lambda c: cg.copy_from_arrays(
            c, _device([1], np.float32), _device([2], np.float32)
        ),
        ValueError,
        "int32 or int64",
    ),
    (
        "int16_endpoints",
        lambda c: cg.copy_from_arrays(
            c, _device([1], np.int16), _device([2], np.int16)
        ),
        ValueError,
        "int32, int64",
    ),
    (
        "uint32_endpoints",
        lambda c: cg.copy_from_arrays(
            c, _device([1], np.uint32), _device([2], np.uint32)
        ),
        ValueError,
        "int32, int64",
    ),
    (
        "weights_wrong_length",
        lambda c: _edges(c, weights=_device([1.0], np.float32)),
        ValueError,
        "length",
    ),
    (
        "weights_integer",
        lambda c: _edges(c, weights=_device([1, 1, 1], INT32)),
        ValueError,
        "float32 or float64",
    ),
    (
        "weights_and_properties",
        lambda c: _edges(
            c,
            weights=_device([1.0] * 3, np.float32),
            edge_properties=[_device([1.0] * 3, np.float32)],
        ),
        ValueError,
        "not both",
    ),
    (
        "property_dtype_unsupported",
        lambda c: _edges(c, edge_properties=[_device([1, 1, 1], np.int16)]),
        ValueError,
        "int32, int64",
    ),
    (
        "property_wrong_length",
        lambda c: _edges(c, edge_properties=[_device([1.0], np.float32)]),
        ValueError,
        "length",
    ),
    (
        "empty_arrays",
        lambda c: cg.copy_from_arrays(c, _device([], INT32), _device([], INT32)),
        ValueError,
        None,
    ),
]

BAD_GRAPH_OBJECTS = [
    ("create_graph_not_a_coo", lambda c: cg.create_graph(object()), TypeError, None),
    (
        "create_graph_multi_gpu",
        lambda c: cg.create_graph(_edges(c), multi_gpu=True),
        ValueError,
        "multi_gpu",
    ),
    (
        "create_graph_declared_symmetric_but_not",
        lambda c: cg.create_graph(
            _edges(c), is_symmetric=True, do_expensive_check=True
        ),
        (ValueError, RuntimeError),
        "is_symmetric",
    ),
    (
        "create_graph_declared_simple_but_has_parallel_edges",
        lambda c: cg.create_graph(
            cg.copy_from_arrays(
                c,
                device_array([1, 1, 2, 2], INT32),
                device_array([2, 2, 1, 1], INT32),
            ),
            is_symmetric=True,
            do_expensive_check=True,
        ),
        (ValueError, RuntimeError),
        "is_multigraph",
    ),
    (
        "prepare_unknown_vertex",
        lambda c: cg.prepare_vertices(_graph(c)[0], [999]),
        ValueError,
        "not present",
    ),
    (
        "prepare_empty",
        lambda c: cg.prepare_vertices(_graph(c)[0], []),
        ValueError,
        "empty",
    ),
    (
        "prepare_beyond_int32",
        lambda c: cg.prepare_vertices(_graph(c)[0], [2**31]),
        ValueError,
        None,
    ),
    (
        "prepare_beyond_int64",
        lambda c: cg.prepare_vertices(_graph(c)[0], [2**70]),
        TypeError,
        None,
    ),
    ("bfs_starts_not_prepared", lambda c: cg.bfs(_graph(c)[0], [10]), TypeError, None),
    ("bfs_starts_none", lambda c: cg.bfs(_graph(c)[0], None), TypeError, None),
    ("properties_index_range", lambda c: _graph(c)[1][99], IndexError, None),
    ("properties_index_type", lambda c: _graph(c)[1]["a"], TypeError, None),
]

BAD_PARAMETERS = [
    (
        "pagerank_not_a_property",
        lambda c: cg.pagerank(_graph(c, True)[0], object()),
        TypeError,
        None,
    ),
    (
        "pagerank_negative_iterations",
        lambda c: cg.pagerank(_graph(c, True)[0], max_iterations=-1),
        TypeError,
        None,
    ),
    (
        "pagerank_alpha_above_one",
        lambda c: cg.pagerank(_graph(c, True)[0], alpha=2.0),
        (ValueError, RuntimeError),
        None,
    ),
    (
        "pagerank_alpha_negative",
        lambda c: cg.pagerank(_graph(c, True)[0], alpha=-1.0),
        (ValueError, RuntimeError),
        None,
    ),
    (
        "pagerank_epsilon_negative",
        lambda c: cg.pagerank(_graph(c, True)[0], epsilon=-1.0),
        (ValueError, RuntimeError),
        None,
    ),
    (
        "leiden_rng_not_rng_state",
        lambda c: cg.leiden(_symmetric_graph(c)[0], 0),
        TypeError,
        None,
    ),
    (
        "leiden_weights_not_a_property",
        lambda c: cg.leiden(
            _symmetric_graph(c)[0], cg.RngState(0), weights=[1.0, 2.0, 3.0]
        ),
        TypeError,
        None,
    ),
    (
        "leiden_max_level_zero",
        lambda c: cg.leiden(_symmetric_graph(c)[0], cg.RngState(0), max_level=0),
        ValueError,
        "max_level",
    ),
    (
        "leiden_max_level_negative",
        lambda c: cg.leiden(_symmetric_graph(c)[0], cg.RngState(0), max_level=-1),
        TypeError,
        None,
    ),
    *[
        (
            f"leiden_resolution_{name}",
            lambda c, v=value: cg.leiden(
                _symmetric_graph(c)[0], cg.RngState(0), resolution=v
            ),
            ValueError,
            "resolution",
        )
        for name, value in [
            ("zero", 0.0),
            ("negative", -1.0),
            ("nan", float("nan")),
            ("inf", float("inf")),
        ]
    ],
    *[
        (
            f"leiden_theta_{name}",
            lambda c, v=value: cg.leiden(
                _symmetric_graph(c)[0], cg.RngState(0), theta=v
            ),
            ValueError,
            "theta",
        )
        for name, value in [("zero", 0.0), ("negative", -1.0), ("nan", float("nan"))]
    ],
    (
        "leiden_graph_not_declared_symmetric",
        lambda c: cg.leiden(_graph(c)[0], cg.RngState(0)),
        ValueError,
        "is_symmetric",
    ),
    (
        "leiden_transposed_graph",
        lambda c: cg.leiden(_symmetric_graph(c, True)[0], cg.RngState(0)),
        ValueError,
        "store_transposed",
    ),
    (
        "leiden_property_from_other_graph",
        lambda c: cg.leiden(
            _symmetric_graph(c)[0], cg.RngState(0), weights=_symmetric_graph(c)[1][0]
        ),
        ValueError,
        "different graph",
    ),
    (
        "leiden_integer_weights",
        lambda c: _leiden_integer_weights(c),
        ValueError,
        "float32 or float64",
    ),
    (
        "sample_missing_starts",
        lambda c: _sample(c, starting_vertices=None),
        TypeError,
        "required|requires",
    ),
    (
        "sample_missing_fan_out",
        lambda c: _sample(c, fan_out=None),
        TypeError,
        "required|requires",
    ),
    (
        "sample_rng_not_rng_state",
        lambda c: cg.neighbor_sample(
            _graph(c)[0], 0, starting_vertices=[10], fan_out=[1]
        ),
        TypeError,
        None,
    ),
    (
        "sample_unknown_start",
        lambda c: _sample(c, starting_vertices=[999]),
        ValueError,
        "not present",
    ),
    (
        "sample_empty_starts",
        lambda c: _sample(c, starting_vertices=[]),
        ValueError,
        "empty",
    ),
    ("sample_empty_fan_out", lambda c: _sample(c, fan_out=[]), ValueError, "empty"),
    (
        "sample_negative_fan_out",
        lambda c: _sample(c, fan_out=[-1]),
        ValueError,
        "non-negative",
    ),
    (
        "sample_fan_out_beyond_int32",
        lambda c: _sample(c, fan_out=[2**40]),
        TypeError,
        None,
    ),
    (
        "sample_labels_length",
        lambda c: _sample(c, starting_vertex_labels=[0, 1]),
        ValueError,
        "length",
    ),
    (
        "sample_comm_rank_in_single_gpu",
        lambda c: _sample(c, label_to_output_comm_rank=[0]),
        ValueError,
        "single-GPU",
    ),
    (
        "sample_heterogeneous_needs_types",
        lambda c: _sample(c, num_edge_types=2),
        ValueError,
        "edge_types",
    ),
    (
        "sample_times_need_temporal_mode",
        lambda c: _sample(c, starting_vertex_start_times=[0]),
        ValueError,
        "temporal",
    ),
    (
        "sample_property_from_other_graph",
        lambda c: _sample(c, edge_weights=_graph(c)[1][0]),
        ValueError,
        "different graph",
    ),
    (
        "sample_transposed_graph",
        lambda c: cg.neighbor_sample(
            _graph(c, True)[0], cg.RngState(0), starting_vertices=[10], fan_out=[1]
        ),
        ValueError,
        "store_transposed",
    ),
    (
        "sample_last_selection_needs_temporal",
        lambda c: _sample(
            c, sampling_options=cg.SamplingOptions(neighbor_selection="last")
        ),
        (ValueError, RuntimeError),
        "temporal",
    ),
    ("rng_seed_negative", lambda c: cg.RngState(-1), TypeError, None),
    ("rng_seed_beyond_uint64", lambda c: cg.RngState(2**64), TypeError, None),
    (
        "sampling_options_unknown_enum",
        lambda c: cg.SamplingOptions(neighbor_selection="bogus"),
        ValueError,
        "neighbor_selection",
    ),
]


def _cases(table):
    return [pytest.param(call, exc, match, id=name) for name, call, exc, match in table]


@pytest.mark.parametrize(
    ("call", "exception", "match"),
    _cases(BAD_COPY + BAD_GRAPH_OBJECTS + BAD_PARAMETERS),
)
def test_rejects_bad_input_and_the_context_stays_usable(call, exception, match):
    ctx = cg.Context()
    with pytest.raises(exception, match=match):
        call(ctx)
    assert_context_healthy(ctx)


# ---- Inputs that look unusual but are valid, and must give correct results. ---------------


def test_strided_and_column_view_inputs_are_read_through_their_strides(ctx):
    host = ZOO["path"]
    flat = device_array(np.stack([host.sources, host.destinations], axis=1), INT32)
    strided = cg.copy_from_arrays(ctx, flat[:, 0], flat[:, 1])
    graph, _ = cg.create_graph(strided)
    expected, _ = build_graph(ctx, host, INT32, None, False)
    assert graph.number_of_edges() == expected.number_of_edges() == host.num_edges
    wide = device_array(
        np.stack([host.sources, host.destinations], axis=1).repeat(2, axis=0), INT32
    )
    every_other = cg.copy_from_arrays(ctx, wide[::2, 0], wide[::2, 1])
    graph, _ = cg.create_graph(every_other)
    vertices, distances, _ = cg.bfs(graph, cg.prepare_vertices(graph, [0]))
    got = dict(
        zip(
            cp.asnumpy(cp.from_dlpack(vertices)).tolist(),
            cp.asnumpy(cp.from_dlpack(distances)).tolist(),
        )
    )
    assert got == {v: v for v in range(7)}


def test_edge_properties_are_iterable(ctx):
    graph, properties = _graph(ctx)
    assert len(properties) == 1
    assert [type(p).__name__ for p in properties] == ["EdgeProperty"]
    assert len(list(properties)) == len(properties)


def test_a_context_is_reusable_across_many_graphs(ctx):
    for name in ZOO:
        BFS.verify(BFS.run(ctx, ZOO[name], INT32))


def test_declarations_are_trusted_unless_the_expensive_check_is_requested(ctx):
    """is_symmetric=True on an asymmetric edge list is accepted without do_expensive_check."""
    graph, _ = cg.create_graph(_edges(ctx), is_symmetric=True)
    assert graph is not None
    assert_context_healthy(ctx)


def test_the_expensive_check_accepts_a_correct_declaration(ctx):
    graph, properties = _symmetric_graph(ctx)
    assert graph is not None and len(properties) == 1
