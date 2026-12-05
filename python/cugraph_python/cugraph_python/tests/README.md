# cugraph_python tests

The suite has one job beyond ordinary regression testing: it is the evidence that `cugraph_python`
can replace the existing `cugraph` Python package. It therefore tests two different things and
keeps them apart.

* **The binding layer** (`contract/`): type dispatch, ID renumbering, validation, lifetimes,
  streams. This layer is the same for every algorithm, so it is tested once, generically, by running
  every registered algorithm through every check.
* **The algorithms** (`traversal/`, `link_analysis/`, `community/`, `sampling/`): what each algorithm computes.
  C++ tests already cover the kernels, so these tests are few and hand-checkable.

Run it with `./ci/run_cugraph_python_pytests.sh -q` or
`python -m pytest python/cugraph_python/cugraph_python/tests -q`. The tests import the installed
package, so reinstall after changing Python sources.

## Layout

| Path | What it answers |
| --- | --- |
| `contract/test_type_matrix.py` | Does every compiled graph type work, with every weight type, and is every compiled type exercised? |
| `contract/test_vertex_ids.py` | Are results correct for contiguous, offset, sparse, descending, negative and 64-bit IDs? Does relabeling or reordering edges leave results unchanged? |
| `contract/test_graph_shapes.py` | Self-loops, parallel edges, isolated and disconnected structure, stars, trees, skewed and regular graphs. |
| `contract/test_input_validation.py` | Does every bad input raise a defined exception and leave the context usable? One table, one test. |
| `contract/test_object_binding.py` | Prepared vertices and properties cannot be used with another graph, another type, or the wrong orientation. |
| `contract/test_lifetime.py` | Consumed objects, every release order, repeated export, device memory returned to RMM. |
| `contract/test_streams_and_threads.py` | Inputs overwritten after the copy, results read on another stream, concurrent contexts, GIL released. |
| `contract/test_determinism.py` | Same seed, same sample. `RngState` replay. Repeated runs agree. |
| `contract/test_findings.py` | Known defects as strict xfails. See below. |
| `contract/test_harness_selfcheck.py` | The verifiers reject corrupted results. A test that cannot fail proves nothing. |
| `contract/test_scale.py` | Large graphs against the same oracles (`-m extended`). |
| `traversal/`, `link_analysis/`, `community/`, `sampling/` | Per-algorithm semantics on small graphs: sentinels, conventions, parameters, invariances. |
| `structure/` | What the graph, properties, and prepared vertices report. |
| `parity/` | Old package versus new (`-m parity`). Temporary. |

Shared modules: `graphs.py` (a hand-picked zoo of small graphs and seeded families, as host edge
lists), `oracles.py` (independent implementations: scipy BFS, networkx PageRank, an exhaustive
sampling oracle, modularity and connectivity for Leiden), `registry.py` (the algorithm registry), `testing_utils.py` (device array helpers).

## Tiers

| Tier | How | Contents |
| --- | --- | --- |
| default | always | Everything except the tiers below. A few seconds. |
| `extended` | `-m extended` | Large graphs. |
| `parity` | `-m parity` | Requires `cugraph` and `cudf`. Delete `parity/` when the old package retires. |

## Adding an algorithm

Add one class to `registry.py` and list it in `ALGOS`. It declares:

* `run(...)`: build the graph, call the algorithm, return an `Outcome` of host arrays.
* `verify(outcome)`: assert the result matches an independent oracle, including dtypes and
  sentinel values.
* `canonical(outcome)`: a `{key: value}` view that ignores internal ordering.

Every contract test then covers the new algorithm: all type combinations, ID patterns, graph shapes,
orientation rejection, release orders, memory leaks, clobbered inputs, and concurrent contexts. Add
its oracle to `oracles.py`. Where no cheap oracle exists, verify invariants instead (for example,
distances satisfy the triangle inequality along edges), and add the invariant to
`test_harness_selfcheck.py` with a corrupted result it must reject.

Algorithm-specific behavior (parameters, conventions, closed-form cases) goes in the algorithm's
own directory, not in `contract/`.

## Findings

`contract/test_findings.py` holds defects found while writing the suite, as strict xfails. The
test states the behavior the library should have. While the defect exists the test is `xfail` and
the suite is green. When someone fixes it the test XPASSes, which fails the run: remove the marker
and keep the test as a regression test. Check one with `pytest --runxfail -k <name>`.

Leiden has no unique correct answer, so its registry entry verifies invariants (dense labels, the
reported modularity recomputed independently, no worse than singletons) rather than an expected
partition. `community/test_leiden.py` supplies the quality checks on graphs whose communities are
known, and the old-package parity test compares modularity, not labels.

## Conventions

* Prefer a table to a copy of a test. A new bad input is one line in `test_input_validation.py`.
* A new graph shape goes in `graphs.ZOO` and is picked up everywhere.
* Compare against an oracle written independently of the code under test, not against a stored
  expected value, unless the value is small enough to check by hand.
* Float tolerances come from the algorithm's class in the registry, with the reasoning next to them.
