# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""do_expensive_check: exposed wherever libcugraph has it, off by default, harmless on valid input.

The flag asks libcugraph to validate arguments with extra passes over the data. Two things must
hold. Every entry point that has the flag defaults it to False, so nobody pays for validation
they did not ask for. And switching it on must never change a correct answer or reject a valid
input, for every algorithm and every graph shape in the zoo. What the flag catches on bad input
is tested next to that input (test_input_validation.py).
"""

import inspect

import pytest

import numpy as np

from graphs import ZOO
from testing_utils import device_array, to_host
from registry import (
    ALGOS,
    VERTEX_DTYPES,
    WEIGHT_DTYPES,
    assert_context_healthy,
    dtype_id,
)

cg = pytest.importorskip("cugraph_python")

# Entry points whose libcugraph call has a do_expensive_check parameter. Entry points that wrap
# no libcugraph call with one (copy_from_arrays, make_cycle_coo, the graph accessors) are not
# listed. When libcugraph grows the parameter on another call we use, add the entry point here.
WITH_FLAG = (
    cg.create_graph,
    cg.prepare_vertices,
    cg.bfs,
    cg.pagerank,
    cg.leiden,
    cg.neighbor_sample,
)
WITHOUT_FLAG = (cg.copy_from_arrays, cg.make_cycle_coo)


@pytest.mark.parametrize("entry_point", WITH_FLAG, ids=lambda f: f.__name__)
def test_entry_points_expose_the_flag_and_default_it_to_false(entry_point):
    parameter = inspect.signature(entry_point).parameters["do_expensive_check"]
    assert parameter.default is False


@pytest.mark.parametrize("entry_point", WITHOUT_FLAG, ids=lambda f: f.__name__)
def test_entry_points_without_a_libcugraph_flag_do_not_pretend_to_have_one(
    entry_point,
):
    assert "do_expensive_check" not in inspect.signature(entry_point).parameters


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("vertex_dtype", VERTEX_DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("weight_dtype", WEIGHT_DTYPES, ids=dtype_id)
def test_valid_input_passes_the_checks_for_every_dtype_combination(
    ctx, algo, vertex_dtype, weight_dtype
):
    host = ZOO["cycle"]
    algo.verify(
        algo.run(ctx, host, vertex_dtype, weight_dtype, do_expensive_check=True)
    )


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("name", sorted(ZOO))
def test_valid_input_passes_the_checks_for_every_graph_shape(ctx, algo, name):
    algo.verify(algo.run(ctx, ZOO[name], np.int32, do_expensive_check=True))


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
def test_the_checks_do_not_change_the_answer(ctx, algo):
    host = ZOO["cycle"]
    plain = algo.canonical(algo.run(ctx, host, np.int32, np.float64))
    checked = algo.canonical(
        algo.run(ctx, host, np.int32, np.float64, do_expensive_check=True)
    )
    algo.same_result(plain, checked, np.float64)


def test_an_unknown_vertex_is_rejected_with_or_without_the_checks(ctx):
    """Without the flag the binding raises ValueError. With it libcugraph rejects the ID first."""
    from registry import build_graph

    graph, _ = build_graph(ctx, ZOO["path"], np.int32, None, False)
    with pytest.raises(ValueError, match="not present"):
        cg.prepare_vertices(graph, [10**6])
    with pytest.raises((ValueError, RuntimeError)):
        cg.prepare_vertices(graph, [10**6], do_expensive_check=True)
    assert_context_healthy(ctx)


def test_pagerank_rejects_negative_weights_when_checked(ctx):
    """Negative weights give meaningless scores with converged=True, so the checked path rejects
    them. Without the flag they are accepted silently; that is the trust-the-caller default."""
    coo = cg.copy_from_arrays(
        ctx,
        device_array([1, 2, 3], np.int32),
        device_array([2, 3, 1], np.int32),
        edge_properties=[device_array([-1.0, 1.0, 1.0], np.float64)],
    )
    graph, properties = cg.create_graph(coo, store_transposed=True)
    with pytest.raises(RuntimeError, match="non-negative"):
        cg.pagerank(graph, properties[0], do_expensive_check=True)
    assert_context_healthy(ctx)


def _typed_graph(ctx, types):
    coo = cg.copy_from_arrays(
        ctx,
        device_array([0, 0, 1], np.int32),
        device_array([1, 2, 2], np.int32),
        edge_properties=[device_array(types, np.int32)],
    )
    return cg.create_graph(coo)


def test_out_of_range_edge_types_are_rejected_when_checked(ctx):
    """Edge type 5 is outside [0, 2). Sampling from vertex 1, which uses that edge, must raise
    when checked. FINDING 11: libcugraph does not catch this itself, so the glue does."""
    graph, properties = _typed_graph(ctx, [0, 1, 5])
    with pytest.raises(ValueError, match="edge types must lie"):
        cg.neighbor_sample(
            graph,
            cg.RngState(0),
            edge_types=properties[0],
            starting_vertices=[1],
            fan_out=[2],
            num_edge_types=2,
            do_expensive_check=True,
        )
    assert_context_healthy(ctx)


def test_negative_edge_types_are_rejected_when_checked(ctx):
    graph, properties = _typed_graph(ctx, [0, 1, -1])
    with pytest.raises(ValueError, match="edge types must lie"):
        cg.neighbor_sample(
            graph,
            cg.RngState(0),
            edge_types=properties[0],
            starting_vertices=[1],
            fan_out=[2],
            num_edge_types=2,
            do_expensive_check=True,
        )
    assert_context_healthy(ctx)


def test_in_range_edge_types_sample_when_checked(ctx):
    graph, properties = _typed_graph(ctx, [0, 1, 1])
    sources, destinations, *_ = cg.neighbor_sample(
        graph,
        cg.RngState(0),
        edge_types=properties[0],
        starting_vertices=[0],
        fan_out=[2],
        num_edge_types=2,
        do_expensive_check=True,
    )
    assert len(to_host(sources)) == 2
