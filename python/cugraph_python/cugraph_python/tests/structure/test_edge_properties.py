# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The edge-property list that graph construction returns alongside the graph.

Validation of weights and property arrays is in tests/contract/test_input_validation.py, and the
rule that a property belongs to its graph is in tests/contract/test_object_binding.py.
"""

import pytest

import numpy as np

from graphs import ZOO
from registry import build_graph
from testing_utils import device_array, to_host

cg = pytest.importorskip("cugraph_python")


def test_no_weights_means_no_properties(ctx):
    _, properties = build_graph(ctx, ZOO["path"], np.int32, None, False)
    assert len(properties) == 0
    with pytest.raises(IndexError):
        properties[0]


@pytest.mark.parametrize(
    "weight_dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name
)
def test_weights_become_one_property(ctx, weight_dtype):
    _, properties = build_graph(
        ctx, ZOO["path"].with_weights(), np.int32, weight_dtype, False
    )
    assert len(properties) == 1


def test_edge_properties_keep_the_order_they_were_given_in(ctx):
    sources, destinations = (
        device_array([0, 1], np.int32),
        device_array([1, 2], np.int32),
    )
    coo = cg.copy_from_arrays(
        ctx,
        sources,
        destinations,
        edge_properties=[
            device_array([7, 8], np.int32),
            device_array([0.5, 1.5], np.float32),
        ],
    )
    graph, properties = cg.create_graph(coo)
    assert len(properties) == 2

    # Sampled columns follow the order of the properties container.
    *_, sampled, _ = cg.neighbor_sample(
        graph,
        cg.RngState(0),
        starting_vertices=[0, 1],
        fan_out=[1],
        edge_properties=properties,
    )
    assert [to_host(column).dtype for column in sampled] == [
        np.dtype("int32"),
        np.dtype("float32"),
    ]
    assert sorted(to_host(sampled[0]).tolist()) == [7, 8]
    assert sorted(to_host(sampled[1]).tolist()) == [0.5, 1.5]
