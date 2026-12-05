# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test configuration for cugraph_python.

Test modules live in per-category subdirectories without __init__.py files. Pytest puts this
directory on sys.path when it loads this file, which is what lets them import the shared modules
(testing_utils, graphs, oracles, registry) however the suite is invoked, from the source tree or
from an installed wheel.

Tiers
  default    Runs on every invocation.
  extended   Large graphs. Opt in with ``-m extended``.
  parity     Compares against the existing cugraph and pylibcugraph packages, which must be
             installed. Temporary: delete tests/parity when those packages retire. Opt in with
             ``-m parity``.
"""

import pytest

OPT_IN_TIERS = {
    "extended": "large-graph tests, run with -m extended",
    "parity": "old-vs-new comparison against cugraph/pylibcugraph, run with -m parity",
}


def pytest_configure(config):
    for name, description in OPT_IN_TIERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def pytest_collection_modifyitems(config, items):
    selected = config.getoption("-m") or ""
    for item in items:
        for name in OPT_IN_TIERS:
            if name in item.keywords and name not in selected:
                item.add_marker(
                    pytest.mark.skip(reason=f"opt-in tier, run with -m {name}")
                )


@pytest.fixture(scope="session")
def ctx():
    """A shared execution context for tests that do not exercise context lifetime."""
    cg = pytest.importorskip("cugraph_python")
    return cg.Context()
