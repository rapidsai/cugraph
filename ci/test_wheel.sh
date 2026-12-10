#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eoxu pipefail

package_name=$1

# Run smoke tests for aarch64 pull requests
arch=$(uname -m)
if [[ "${arch}" == "aarch64" && ${RAPIDS_BUILD_TYPE} == "pull-request" ]]; then
    python ./ci/wheel_smoke_test_"${package_name}".py
else
    python_package_name=${package_name//-/_}

    # Most packages keep their tests inside the import package. cugraph_python keeps them beside
    # it, so the wheel is tested exactly as installed.
    tests_dir="./python/${package_name}/${python_package_name}/tests"
    if [[ ! -d "${tests_dir}" ]]; then
        tests_dir="./python/${package_name}/tests"
    fi

    # Test runs that include tests that use dask require
    # --import-mode=append. See test_python.sh for details.
    RAPIDS_DATASET_ROOT_DIR=$(pwd)/datasets \
    DASK_WORKER_DEVICES="0" \
    DASK_DISTRIBUTED__SCHEDULER__WORKER_TTL="1000s" \
    DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT="1000s" \
    DASK_CUDA_WAIT_WORKERS_MIN_TIMEOUT="1000s" \
    python -m pytest \
       -v \
       --import-mode=append \
       --benchmark-disable \
       "${tests_dir}"
fi
