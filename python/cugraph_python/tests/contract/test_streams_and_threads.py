# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA stream ordering, asynchronous lifetimes, and threads.

The library promises that a returned object is complete (calls synchronize before returning),
that the copying input path does not alias the caller's arrays, and that native calls release the
GIL. Each context owns its own stream and workspace, so independent contexts may be used from
different threads. Concurrent use of one context from several threads is not part of the contract
and is not tested.
"""

import threading
import time

import pytest

import numpy as np

from graphs import HostGraph, erdos_renyi
from registry import ALGOS, build_graph

cp = pytest.importorskip("cupy")
cg = pytest.importorskip("cugraph_python")

# Large enough that an unsynchronized read could observe unfinished work.
LARGE = erdos_renyi(seed=21, vertices=3000, edges=30_000)


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
def test_inputs_may_be_overwritten_after_the_copy(ctx, algo):
    """The copy path must not alias the caller's arrays, so clobbering them changes nothing."""
    algo.verify(
        algo.run(ctx, erdos_renyi(4), np.int32, np.float32, clobber_inputs=True)
    )


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
def test_results_are_complete_when_read_on_another_stream(ctx, algo):
    outcome = algo.run(ctx, LARGE, np.int32, np.float32)
    reader = cp.cuda.Stream(non_blocking=True)
    with reader:
        read_back = [
            cp.asnumpy(cp.from_dlpack(array)) for array in outcome.extra["device"]
        ]
    reader.synchronize()
    reference = [cp.asnumpy(cp.from_dlpack(array)) for array in outcome.extra["device"]]
    for got, want in zip(read_back, reference):
        assert np.array_equal(got, want)
    algo.verify(outcome)


@pytest.mark.parametrize("threads", [4])
def test_independent_contexts_work_concurrently(threads):
    failures = []
    start_together = threading.Barrier(threads)

    def work(seed):
        try:
            ctx = cg.Context()
            host = erdos_renyi(seed, vertices=200, edges=1000)
            start_together.wait()
            for _ in range(5):
                for algo in ALGOS:
                    algo.verify(algo.run(ctx, host, np.int32, np.float32))
        except BaseException as error:  # collected and re-raised below
            failures.append(repr(error)[:300])

    pool = [threading.Thread(target=work, args=(seed,)) for seed in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    assert failures == []


def test_native_calls_release_the_gil(ctx):
    """While one thread is inside a long native call, another Python thread keeps running."""
    rng = np.random.RandomState(0)
    n, m = 100_000, 1_000_000
    host = HostGraph(
        "gil",
        rng.randint(0, n, m).astype(np.int64),
        rng.randint(0, n, m).astype(np.int64),
    )
    graph, _ = build_graph(ctx, host, np.int32, None, True)
    duration = {}

    def long_call():
        begin = time.perf_counter()
        # epsilon=0 never converges, so this runs every iteration.
        cg.pagerank(graph, epsilon=0.0, max_iterations=3000)
        duration["seconds"] = time.perf_counter() - begin

    worker = threading.Thread(target=long_call)
    tick = 0.001
    ticks = 0
    worker.start()
    while worker.is_alive():
        ticks += 1
        time.sleep(tick)
    worker.join()

    assert duration["seconds"] > 0.1, "workload too short to measure"
    # With the GIL held, the main thread would be starved and tick roughly never.
    assert ticks >= 0.25 * duration["seconds"] / tick, (
        f"only {ticks} ticks in {duration}"
    )
