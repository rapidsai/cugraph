# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph shapes: degenerate cases and structural families, against the oracle.

The zoo holds the shapes algorithms treat differently: dangling and unreachable vertices, loops,
parallel edges (a multigraph: parallel edges count separately). The families add structure the
zoo cannot: skewed degrees, regular grids, acyclic graphs, and a real social network. Both run
every registered algorithm, at two diagonal type configurations rather than the full type matrix.
"""

import pytest

import numpy as np

from graphs import FAMILIES, ZOO, family
from registry import ALGOS, BFS

TYPE_CONFIGS = [(np.int32, None), (np.int64, np.float64)]
TYPE_IDS = ["int32-unweighted", "int64-float64"]


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("name", ZOO)
@pytest.mark.parametrize("config", TYPE_CONFIGS, ids=TYPE_IDS)
def test_zoo_matches_oracle(ctx, algo, name, config):
    vertex_dtype, weight_dtype = config
    algo.verify(algo.run(ctx, ZOO[name], vertex_dtype, weight_dtype))


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("config", TYPE_CONFIGS, ids=TYPE_IDS)
def test_families_match_oracle(ctx, algo, name, seed, config):
    vertex_dtype, weight_dtype = config
    algo.verify(algo.run(ctx, family(name, seed), vertex_dtype, weight_dtype))


@pytest.mark.parametrize("name", ZOO)
def test_bfs_from_every_vertex(ctx, name):
    """Reachability differs per start (dangling start, isolated tail, loop), so try them all."""
    host = ZOO[name]
    for start in host.vertices.tolist():
        BFS.verify(BFS.run(ctx, host, np.int32, start=start))
