/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#[cfg(feature = "runtime-link")]
#[test]
fn create_and_free_resource_handle() {
    unsafe {
        let handle = libcugraph_c_sys::cugraph_create_resource_handle(std::ptr::null_mut());
        assert!(!handle.is_null(), "expected a non-null resource handle");

        // Note: cugraph_resource_handle_get_rank/get_comm_size throw a C++ exception
        // (aborting the process) on a single-GPU handle with no communicator, so
        // they are intentionally not called here.
        libcugraph_c_sys::cugraph_free_resource_handle(handle);
    }
}

#[cfg(not(feature = "runtime-link"))]
#[test]
fn runtime_smoke_requires_runtime_link_feature() {
    eprintln!("Skipping runtime smoke: run with --features runtime-link");
}
