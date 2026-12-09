# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External vertex IDs: renumbering and unrenumbering.

Results must be reported in the caller's IDs whatever those IDs are. Two angles:
  - ID patterns that stress the renumbering map (sparse, descending, negative, at the dtype
    limits), each checked against the oracle on the relabeled graph.
  - Metamorphic: relabeling the vertices and shuffling the edge order may not change the answer,
    except by the relabeling itself. This needs no oracle, so it holds for every algorithm.
"""

import pytest

import numpy as np

from graphs import erdos_renyi
from registry import ALGOS, VERTEX_DTYPES, dtype_id

BASE = erdos_renyi(seed=3, vertices=40, edges=160)
N = len(BASE.vertices)


def _arange(n):
    return np.arange(n, dtype=np.int64)


# Each pattern maps the i-th smallest vertex to a new ID. -1 is excluded: it is the invalid-vertex
# sentinel (see test_findings.py).
PATTERNS = {
    "contiguous": lambda n, info: _arange(n),
    "offset_one_million": lambda n, info: 10**6 + _arange(n),
    "sparse_stride": lambda n, info: 3 + 1009 * _arange(n),
    "descending": lambda n, info: 5 * (n - 1 - _arange(n)),
    "negative": lambda n, info: -2 - _arange(n),
    "up_to_dtype_max": lambda n, info: info.max - (n - 1 - _arange(n)),
    "from_dtype_min": lambda n, info: info.min + _arange(n),
    "wide_64_bit": lambda n, info: 2**40 + (2**20) * _arange(n),
}


def _ids(pattern, vertex_dtype):
    info = np.iinfo(vertex_dtype)
    ids = PATTERNS[pattern](N, info)
    if ids.min() < info.min or ids.max() > info.max:
        pytest.skip(f"{pattern} does not fit in {np.dtype(vertex_dtype).name}")
    assert len(set(ids.tolist())) == N and -1 not in ids
    return ids


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("vertex_dtype", VERTEX_DTYPES, ids=lambda d: np.dtype(d).name)
def test_results_use_the_callers_ids(ctx, algo, pattern, vertex_dtype):
    host = BASE.relabeled(_ids(pattern, vertex_dtype))
    algo.verify(algo.run(ctx, host, vertex_dtype))


def _mapped(key, new_of):
    return tuple(new_of[k] for k in key) if isinstance(key, tuple) else new_of[key]


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("vertex_dtype", VERTEX_DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("weight_dtype", [None, np.float64], ids=dtype_id)
def test_relabeling_and_edge_order_do_not_change_results(
    ctx, algo, vertex_dtype, weight_dtype
):
    rng = np.random.RandomState(5)
    base = BASE.with_weights()
    new_ids = (
        rng.permutation(10_000)[:N] + 100
    )  # distinct, unrelated to the original order
    new_of = dict(zip(base.vertices.tolist(), new_ids.tolist()))
    scrambled = base.relabeled(new_ids).reordered(rng.permutation(base.num_edges))

    start = int(base.sources[0])
    expected = algo.canonical(
        algo.run(ctx, base, vertex_dtype, weight_dtype, start=start)
    )
    got = algo.canonical(
        algo.run(ctx, scrambled, vertex_dtype, weight_dtype, start=new_of[start])
    )

    algo.same_result(
        {_mapped(k, new_of): v for k, v in expected.items()}, got, weight_dtype
    )
