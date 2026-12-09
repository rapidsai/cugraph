# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime type dispatch: every algorithm on every compiled graph specialization.

The library selects a C++ template instantiation at runtime from the vertex dtype, the weight
dtype, and the graph orientation. This is the one place that crosses that whole matrix, on one
moderately rich graph. Structure (zoo, families) and ID handling are tested separately, at the
default types, so the product stays small.
"""

import pytest

import numpy as np

from graphs import erdos_renyi
from registry import ALGOS, VERTEX_DTYPES, WEIGHT_DTYPES, dtype_id

cg = pytest.importorskip("cugraph_python")

GRAPH = erdos_renyi(seed=11)


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("vertex_dtype", VERTEX_DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("weight_dtype", WEIGHT_DTYPES, ids=dtype_id)
def test_matches_oracle_for_every_dtype_combination(
    ctx, algo, vertex_dtype, weight_dtype
):
    algo.verify(algo.run(ctx, GRAPH, vertex_dtype, weight_dtype))


def test_every_compiled_graph_type_is_exercised():
    """Adding a specialization to the library must come with a test case for it."""
    exercised = {
        (
            np.dtype(v).itemsize * 8,
            np.dtype(v).itemsize * 8,
            algo.store_transposed,
            False,
        )
        for algo in ALGOS
        for v in VERTEX_DTYPES
    }
    assert set(cg.compiled_graph_types()) == exercised, (
        "compiled graph specializations changed: extend VERTEX_DTYPES or ALGOS to cover them"
    )
