# libcugraph C API Rust Bindings (`libcugraph-c-sys`)

> **Example only.** This folder shows how a Rust wrapper around cuGraph could
> be created and used. There are currently no plans to publish any Rust
> artifacts.

This crate generates raw FFI bindings for `libcugraph_c` directly from the C API
headers in this repository using [`bindgen`](https://github.com/rust-lang/rust-bindgen).
It also includes a small, optional `safe` module and runnable examples that
show how to call the C API from Rust.

## Not a library

This code provides C API bindings and illustrative examples for developers who
want to use GPU-accelerated cuGraph from Rust. It is not a standalone library;
it is a foundation you can copy, adapt, and incorporate into your own code.
It is provided "as is".

## What's included

| Piece | Description |
| ----- | ----------- |
| Generated bindings | Raw `extern "C"` functions, types, and constants for the headers in `cpp/include/cugraph_c`, produced at build time by `build.rs`. |
| `safe` module | A thin RAII layer (`ResourceHandle`, `DeviceArray`, `Graph`, `CugraphError`) plus helpers that build a graph from CSC/CSR input. See [src/safe.rs](src/safe.rs). |
| Examples | A resource-handle example and a complete PageRank example. |
| Tests | Compile-time API checks and a runtime smoke test. |

For a step-by-step walkthrough of building a PageRank program, see
[HOWTO.md](HOWTO.md).

## Repository layout

```text
rust/
├── Cargo.toml                       crate manifest (feature: runtime-link)
├── build.rs                         runs bindgen; optionally emits linker flags
├── wrapper.h                        aggregates the C API headers fed to bindgen
├── bindgen.rs                       (untracked) optional export of generated bindings
├── HOWTO.md                         tutorial: bindings + PageRank walkthrough
├── src/
│   ├── lib.rs                       includes generated bindings; error-message helper
│   └── safe.rs                      RAII wrappers and CSC/CSR graph builders
├── examples/
│   ├── resource_handle_example.rs   minimal runtime example
│   ├── pagerank_example.rs          end-to-end PageRank using the raw API
│   └── utils/                       dataset reading and handle helpers for examples
└── tests/
    ├── abi_surface.rs               compile-time checks (no GPU needed)
    └── runtime_smoke.rs             runtime smoke test (needs runtime-link)
```

## How it works

1. `wrapper.h` includes the `cugraph_c/*.h` headers.
2. `build.rs` runs bindgen over `wrapper.h`, keeping only `cugraph_*` items and
   the related constants and types (`bool_t`, `byte_t`, `data_type_id_t` values, etc.).
3. The result is written to `bindgen.rs` in Cargo's `OUT_DIR` and pulled into
   the crate by `include!` in `src/lib.rs`.
4. With the `runtime-link` feature, `build.rs` also tells Cargo to link against
   `libcugraph_c.so`. Without it, the crate only compiles; nothing is linked,
   so no GPU or cuGraph build is required.

## Requirements

- Rust toolchain (`cargo`, `rustc`)
- `libclang` available to bindgen (for example via conda or a system package)
- The C headers from this repository (default: `../cpp/include`)
- To run examples or the smoke test: a built `libcugraph_c.so` and a CUDA GPU

## Quick start

Generate the bindings (this also type-checks the crate):

```bash
cargo check
```

Run the resource-handle example against a built library:

```bash
CUGRAPH_LIB_DIR=/path/to/lib cargo run --example resource_handle_example --features runtime-link
```

Run the PageRank example:

```bash
CUGRAPH_LIB_DIR=/path/to/lib cargo run --example pagerank_example --features runtime-link
```

## Environment variables

| Variable | Purpose | Default |
| -------- | ------- | ------- |
| `CUGRAPH_INCLUDE_DIR` | Root directory containing `cugraph_c/*.h` | `../cpp/include` |
| `CUGRAPH_LIB_DIR` | Directory containing `libcugraph_c.so`; used with `runtime-link` | none |
| `CUGRAPH_EXPORT_BINDINGS` | Also write the generated bindings to this path | none |

Example: export the generated bindings to a file you can read.

```bash
CUGRAPH_EXPORT_BINDINGS=$PWD/bindgen.rs cargo check
```

## Tests

Compile-only API checks (no GPU or library needed):

```bash
cargo test --test abi_surface
```

Runtime smoke test (needs the shared library):

```bash
CUGRAPH_LIB_DIR=/path/to/lib cargo test --test runtime_smoke --features runtime-link
```

## Notes and limitations

- Targets the C API only (`libcugraph_c`). No C++ wrappers or Cython are used.
- The generated bindings are intentionally broad and expose the raw API surface.
  Most calls are `unsafe`; callers must free every object they create
  (graphs, arrays, results, error objects).
- `tree_algorithms.h` and `layout_algorithms.h` are excluded from `wrapper.h`
  for this initial scope.
- The `safe` module covers only a small subset (handles, device arrays, graph
  construction) and is meant as a pattern to extend, not a complete wrapper.
