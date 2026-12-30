# cugraph 26.12.00 (9 Dec 2026)

### 🚨 Breaking Changes
* Remove numba dependency by @bdice in https://github.com/rapidsai/cugraph/pull/5750
### 🐛 Bug Fixes
* MG strongly connected components bug fix. by @seunghwak in https://github.com/rapidsai/cugraph/pull/5677
* Fix SSSP golden-result lookups that failed under pytest-xdist by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5681
* Use cuda::device_buffer null masks when constructing cudf columns in cugraph_etl by @bdice in https://github.com/rapidsai/cugraph/pull/5686
* Update cugraph_etl to create columns and data in the specified data type by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5694
* Adjust dependencies to fix the cuda bindings failure by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5739
* Avoid CMake 4.5 CUDA target export incompatibility by @vyasr in https://github.com/rapidsai/cugraph/pull/5743
### 📖 Documentation
### 🛠️ Improvements
* Manual forward-merge release/26.10 into main by @msarahan in https://github.com/rapidsai/cugraph/pull/5658
* Update pip devcontainers to UCX 1.21 by @bdice in https://github.com/rapidsai/cugraph/pull/5657
* docs-build: switch to RTX Pro 6000 by @jameslamb in https://github.com/rapidsai/cugraph/pull/5662
* bump cuda-bindings floors to 12.9.3 (CUDA 12) and 13.0.2 (CUDA 13) by @jameslamb in https://github.com/rapidsai/cugraph/pull/5666
* Refactor Python test to improve performance by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5627
* CI: Use isolated build for all wheel packages by @robertmaynard in https://github.com/rapidsai/cugraph/pull/5653
* CI: Migrate custom jobs to RTX PRO 6000 by @bdice in https://github.com/rapidsai/cugraph/pull/5647
* Update Centrality Notebooks and adding PLC example by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5623
* Use new `verify-dependencies` hook from pre-commit-hooks by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5670
* Update segment related device functors by @seunghwak in https://github.com/rapidsai/cugraph/pull/5680
* C++ simple_cycles  by @seunghwak in https://github.com/rapidsai/cugraph/pull/5644
* Add download=true to reduce number of retries in CI by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5683
* Update PLC Graph objects to eliminate unnecessary dangling pointers by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5676
* Update Doxygen to 1.18.0 by @vuule in https://github.com/rapidsai/cugraph/pull/5678
* Fix edge betweenness scaling for sampled sources by @sauravsingla in https://github.com/rapidsai/cugraph/pull/5679
* Replace CUB umbrella header with specific includes by @bdice in https://github.com/rapidsai/cugraph/pull/5689
* Add C API for simple cycles by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5669
* ci: use proxy cache for pypi.anaconda.org, remove pip indices from dependencies.yaml by @jameslamb in https://github.com/rapidsai/cugraph/pull/5696
* Heterogeneous temporal sampling fixes by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5691
* Replace cuco hashers with cuda::hash by @PointKernel in https://github.com/rapidsai/cugraph/pull/5693
* Fix unweighted MST test not accepting valid MSTs by @alexfallin in https://github.com/rapidsai/cugraph/pull/5702
* Drop Python 3.11 support by @jameslamb in https://github.com/rapidsai/cugraph/pull/5700
* Upgrade conda builds to latest rattler-build by @vyasr in https://github.com/rapidsai/cugraph/pull/5705
* Remove temporary rattler-build installer by @vyasr in https://github.com/rapidsai/cugraph/pull/5708
* Addressing doc changes from rapidsai/cugraph-docs#230 by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5684
* Use new `constraints` type from DFG by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5706
* Remove `constraints` argument from `rapids-generate-pip-constraints` by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5725
* Remove CI telemetry setup and reporting by @msarahan in https://github.com/rapidsai/cugraph/pull/5711
* work around pytest-benchmark failures by @jameslamb in https://github.com/rapidsai/cugraph/pull/5728
* Build and test with CUDA 13.4.3 by @jameslamb in https://github.com/rapidsai/cugraph/pull/5727
* ci: Revert matrix_type overrides in for CUDA 13.4 by @jameslamb in https://github.com/rapidsai/cugraph/pull/5730
* refactor(deps): remove unused `aiohttp` dependency by @gforsyth in https://github.com/rapidsai/cugraph/pull/5735
* Seed pre-commit cache from main builds by @bdice in https://github.com/rapidsai/cugraph/pull/5688
* Update pip devcontainers to UCX 1.21.1 by @jameslamb in https://github.com/rapidsai/cugraph/pull/5747

## New Contributors
* @vuule made their first contribution in https://github.com/rapidsai/cugraph/pull/5678

**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v26.12.00a...release/26.12

# cugraph 26.10.00 (7 Oct 2026)

### 🚨 Breaking Changes
* Time window sampling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5603
* Migrate stream APIs from rmm::cuda_stream_view to cuda::stream_ref by @bdice in https://github.com/rapidsai/cugraph/pull/5639
### 🐛 Bug Fixes
* Primitive MG tests not actually validating results by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5613
* Fix flaky MG ZeroDivisionError in symmetrize_ddf by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5612
* Fix devcontainer cache version updates by @bdice in https://github.com/rapidsai/cugraph/pull/5631
* Fix bug found in how we handle empty frontiers in sampling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5629
* Fix the potential ADL issue in cugraph::detail::gather/scatter by @seunghwak in https://github.com/rapidsai/cugraph/pull/5634
* [BUG] Fix Segfault Caused by Incorrect Dereferencing of Renumber Map by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5632
* Don't use the r-value reference constructor for rmm::device_scalar by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5637
* Add synchronization to coo_to_csr by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5640
### 📖 Documentation
* First set of PLC doc updates by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5616
* Deprecate MTMG graph and result APIs for removal in 27.02 by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5667
### 🚀 New Features
* Sampling primitive updates to support last-N sampling by @seunghwak in https://github.com/rapidsai/cugraph/pull/5622
* Add subgraph isomorphism (monomorphism) by @alexfallin in https://github.com/rapidsai/cugraph/pull/5598
### 🛠️ Improvements
* Dropping ForceAtlas Notebook by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5586
* Update RAPIDS.cmake to log source of rapids-cmake by @arhag23 in https://github.com/rapidsai/cugraph/pull/5572
* Update notebook code owners by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5607
* Improve performance of identifying unique seeds for sampling frontier by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5609
* enforce 'yamllint' checks by @jameslamb in https://github.com/rapidsai/cugraph/pull/5605
* Fix multi-seed ego_graph offset handling by @sauravsingla in https://github.com/rapidsai/cugraph/pull/5584
* ensure nightly builds always produce new packages, expand 'changed-files' lists by @jameslamb in https://github.com/rapidsai/cugraph/pull/5620
* Update to rapids-logger 0.3 by @bdice in https://github.com/rapidsai/cugraph/pull/5619
* wheels: enforce 'abi3audit' checks by @jameslamb in https://github.com/rapidsai/cugraph/pull/5626
* Update arithmetic_device_uvector_t (device_span_t) to support int8_t and int16_t types. by @seunghwak in https://github.com/rapidsai/cugraph/pull/5628
* ci: avoid triggered-by-schedule and triggered-by-merge builds cancelling each other by @jameslamb in https://github.com/rapidsai/cugraph/pull/5633
* Fixed window temporal sampling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5625
* Verify downloaded data by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5635
* test: isolate library wheel smoke test by @bdice in https://github.com/rapidsai/cugraph/pull/5608
* Last-n implementation using the new primitive by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5636
* Use libcuvs wheels in wheel and pip-devcontainer builds by @bdice in https://github.com/rapidsai/cugraph/pull/5654
* Fix RAPIDS wheel discovery in pip builds by @bdice in https://github.com/rapidsai/cugraph/pull/5656
* Binary size improvement: use device functors instead of lambdas by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5641
* Adopt CUDA stream compatibility accessors by @bdice in https://github.com/rapidsai/cugraph/pull/5648
* Add MG C API test for Strongly Connected Components by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5643
* wheels: exclude libkvikio.so from 'auditwheel repair' by @jameslamb in https://github.com/rapidsai/cugraph/pull/5663
* Add functions to get num vertices and edges in the C API by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5664

## New Contributors
* @arhag23 made their first contribution in https://github.com/rapidsai/cugraph/pull/5572
* @alexfallin made their first contribution in https://github.com/rapidsai/cugraph/pull/5598

**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v26.10.00a...release/26.10

# cugraph 26.08.00 (5 Aug 2026)

### 🚨 Breaking Changes
* Add new cuGraph C++ primitives: extract_transform_(if_)v_frontier_incoming_e, per_v_pair_src_nbr_intersection, per_v_pair_transform_src_nbr_intersection, transform_reduce_src_nbr_intersection_of_e_endpoints_by_v by @seunghwak in https://github.com/rapidsai/cugraph/pull/5519
* wheels: build CUDA 13 wheels with latest CTK (13.3.0) by @jameslamb in https://github.com/rapidsai/cugraph/pull/5575
### 🐛 Bug Fixes
* Fix Louvain bug introduced in new threshold logic by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5549
* fix(clang-format): preserve SPDX comments by @bdice in https://github.com/rapidsai/cugraph/pull/5582
* Normalize string vertex dtype in NumberMap by @dttutty in https://github.com/rapidsai/cugraph/pull/5568
* Fix matrix sparsity analysis input handling by @fallintoplace in https://github.com/rapidsai/cugraph/pull/5557
* Fix worker count env parsing by @fallintoplace in https://github.com/rapidsai/cugraph/pull/5558
* Work around thrust tuple-value regression with _if algorithm variants by @PointKernel in https://github.com/rapidsai/cugraph/pull/5591
* Fix dask cudf failure by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5599
### 🚀 New Features
* Port Hornet's binning block memory allocator to cuGraph by @seunghwak in https://github.com/rapidsai/cugraph/pull/5555
### 🛠️ Improvements
* Require CMake 4.0 by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5515
* Improve devcontainer startup times by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5523
* Remove deprecated GNN code by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5529
* Add SECURITY.md by @jameslamb in https://github.com/rapidsai/cugraph/pull/5530
* Add trailing return types to make latest CCCL happy by @vyasr in https://github.com/rapidsai/cugraph/pull/5528
* merge release/26.06 into main by @jameslamb in https://github.com/rapidsai/cugraph/pull/5534
* One more CCCL fix by @vyasr in https://github.com/rapidsai/cugraph/pull/5535
* fix(ci): fix configuration for breaking change notification workflow by @jameslamb in https://github.com/rapidsai/cugraph/pull/5536
* Fix a few missed compute_number_of_edges and compute_local_degrees functions in reducing binary size by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5532
* Define a wrapper for thrust::sort to reduce binary size by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5540
* Improve Louvain determinism by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5541
* refactor: switch to `rapids-artifact-name` for consistent artifact naming by @gforsyth in https://github.com/rapidsai/cugraph/pull/5544
* Fix device functor errors compiling with CUDA 13.3 by @bdice in https://github.com/rapidsai/cugraph/pull/5552
* Reduce binary size scan by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5546
* fix(ci): use correct ordering in publish-wheel-search-key by @gforsyth in https://github.com/rapidsai/cugraph/pull/5554
* Fix pagerank typo by @LorentzFactor in https://github.com/rapidsai/cugraph/pull/5545
* Build and test with CUDA 13.3.0 by @bdice in https://github.com/rapidsai/cugraph/pull/5553
* Fix doctest parametrization for pytest 9.1 by @rlratzel in https://github.com/rapidsai/cugraph/pull/5561
* Create unique, sequence, and fill wrappers in cugraph to reduce binary size by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5559
* Use main shared-workflows branch by @bdice in https://github.com/rapidsai/cugraph/pull/5562
* Fix cuh in hpp files by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5564
* Reduce memory size by restructuring copy_if use by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5556
* Update CuPy and NumPy dependency specs by @bdice in https://github.com/rapidsai/cugraph/pull/5563
* Reduce binary size - create wrappers for gather/scatter, create a permute in place function for shuffling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5565
* switch from 'cuda-python' to specific components (e.g. 'cuda-bindings') by @jameslamb in https://github.com/rapidsai/cugraph/pull/5570
* update pre-commit hooks by @jameslamb in https://github.com/rapidsai/cugraph/pull/5577
* Add dlpack conversion to capi by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5576
* Combine sampling primitive calls into fewer TUs to decrease size by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5583
* Fix flaky ForceAtlas2 test by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5585
* Empty commit to trigger a build by @bdice in https://github.com/rapidsai/cugraph/pull/5594
* empty commit to trigger a new build by @jameslamb in https://github.com/rapidsai/cugraph/pull/5600

## New Contributors
* @LorentzFactor made their first contribution in https://github.com/rapidsai/cugraph/pull/5545
* @dttutty made their first contribution in https://github.com/rapidsai/cugraph/pull/5568
* @fallintoplace made their first contribution in https://github.com/rapidsai/cugraph/pull/5557

**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v26.08.00a...release/26.08

# cugraph 26.06.00 (3 Jun 2026)

### 🚨 Breaking Changes
* Replace legacy SCC with the new SCC implementation and SCC performance improvements by @seunghwak in https://github.com/rapidsai/cugraph/pull/5469
* Migrate RMM usage to CCCL MR design by @bdice in https://github.com/rapidsai/cugraph/pull/5483
* cuGraph common refactor by @bdice in https://github.com/rapidsai/cugraph/pull/5502
### 🐛 Bug Fixes
* Add missing CCCL headers for cuda:: symbols by @bdice in https://github.com/rapidsai/cugraph/pull/5466
* Fix build errors in debug build by @seunghwak in https://github.com/rapidsai/cugraph/pull/5474
* Fix k-truss test failure on Blackwell by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5495
* Typo in selecting hungarian implementation by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5506
* Re-enable test_benchmarking_datasets test by @rlratzel in https://github.com/rapidsai/cugraph/pull/5504
### 🚀 New Features
* Strongly Connected Components Part 1/2 by @seunghwak in https://github.com/rapidsai/cugraph/pull/5442
* Strongly Connected Components 2 (Find trivial SCCs in components & Intersect reachable sets) by @ngokulakrish in https://github.com/rapidsai/cugraph/pull/5468
* Move cugraph C++ primitives from src/prims to include/cugraph/prims by @seunghwak in https://github.com/rapidsai/cugraph/pull/5477
* Add topological sort algorithm by @ngokulakrish in https://github.com/rapidsai/cugraph/pull/5492
### 🛠️ Improvements
* Update C++ test build to use C++ 20  by @seunghwak in https://github.com/rapidsai/cugraph/pull/5459
* Cut binary size in similarity coefficients. by @seunghwak in https://github.com/rapidsai/cugraph/pull/5455
* Improve BFS performance for large-scale multi-node NVLink systems by @seunghwak in https://github.com/rapidsai/cugraph/pull/5322
* Forward-merge release/26.04 into main by @jameslamb in https://github.com/rapidsai/cugraph/pull/5470
* Forward-merge release/26.04 into main by @jameslamb in https://github.com/rapidsai/cugraph/pull/5472
* depend on libnvjitlink-dev at build time unconditionally by @jameslamb in https://github.com/rapidsai/cugraph/pull/5479
* Main merge release/26.04 by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5478
* update pip devcontainers' base image tags by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5481
* Remove a couple of variant branches to shrink libcugraph_mg about 6% by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5482
* wheels CI: update to torch 2.10 for 'oldest' configuration by @jameslamb in https://github.com/rapidsai/cugraph/pull/5485
* Temporarily skip the k-truss tests by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5487
* Update to clang 20.1.8 by @bdice in https://github.com/rapidsai/cugraph/pull/5488
* Revert "wheels CI: update to torch 2.10 for 'oldest' configuration (#5485) by @jameslamb in https://github.com/rapidsai/cugraph/pull/5493
* Reduce binary size part2 by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5486
* Addressing Issue 5397 5384 by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5490
* Deduplicate compute_number_of_edges CUB/Thrust kernels via explicit instantiation by @bdice in https://github.com/rapidsai/cugraph/pull/5489
* Use `token.rapids.nvidia.com` when issuing S3 bucket creds in devcontainers by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5505
* Remove `NO_CUDART_DEP` property by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5508
* Fix symbol export by @vyasr in https://github.com/rapidsai/cugraph/pull/5510
* fix(ci): resolve all zizmor findings and add zizmor pre-commit checks by @gforsyth in https://github.com/rapidsai/cugraph/pull/5509
* Link libcugraph dynamically against libcuvs by @bdice in https://github.com/rapidsai/cugraph/pull/5499
* fix(ci): add explicit `actions: write` permission for `telemetry-summarize`
 by @gforsyth in https://github.com/rapidsai/cugraph/pull/5513
* Build and test with CUDA 13.2.0 by @bdice in https://github.com/rapidsai/cugraph/pull/5511
* split testing libraries from run libraries in dependencies.yaml by @jayavenkatesh19 in https://github.com/rapidsai/cugraph/pull/5447
* add support for multigraph to disjoint sampling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5520
* skip CuPy 14.1.0 by @jameslamb in https://github.com/rapidsai/cugraph/pull/5531

## New Contributors
* @ngokulakrish made their first contribution in https://github.com/rapidsai/cugraph/pull/5468

**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v26.06.00a...release/26.06

# cugraph 26.04.00 (8 Apr 2026)

### 🚨 Breaking Changes
* cuGraph now is two shared libraries due to linker requirements by @robertmaynard in https://github.com/rapidsai/cugraph/pull/5452
### 🐛 Bug Fixes
* We updated RAPIDS to use C++ 20, but missed updating cugraph etl by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5408
* Add our own is_discard_iterator as thrust removed it in 3.2 by @robertmaynard in https://github.com/rapidsai/cugraph/pull/5416
* Fix memory allocation failure in SG betweenness centrality for small-diameter graphs by @seunghwak in https://github.com/rapidsai/cugraph/pull/5432
* Fix null optional dereference in temporal_partition_vertices by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5446
### 🚀 New Features
* Add RAPIDS Doctor Smoke Test/Smoke Check for cuGraph by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5451
### 🛠️ Improvements
* Drop Python 3.10 support by @gforsyth in https://github.com/rapidsai/cugraph/pull/5412
* Use verify-hardcoded-version pre-commit hook by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5411
* tighten wheel size limits, expand CI-skipping logic, other small build changes by @jameslamb in https://github.com/rapidsai/cugraph/pull/5413
* remove pip.conf migration code in CI scripts, update CI-skipping rules by @jameslamb in https://github.com/rapidsai/cugraph/pull/5415
* Replace .values_host with .to_numpy() by @bdice in https://github.com/rapidsai/cugraph/pull/5420
* refactor: build wheels and conda packages using Python limited API by @gforsyth in https://github.com/rapidsai/cugraph/pull/5419
* Use GHA id-token for `sccache-dist` auth token by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5425
* Temporarily disable RTX PRO 6000 PR CI by @bdice in https://github.com/rapidsai/cugraph/pull/5422
* refactor C++ examples for new RAPIDS branching strategy by @jameslamb in https://github.com/rapidsai/cugraph/pull/5423
* check-nightly-ci: update to new version by @jameslamb in https://github.com/rapidsai/cugraph/pull/5433
* Temporarily disables tests on RTX Pro 6000 for nightly runs by @rlratzel in https://github.com/rapidsai/cugraph/pull/5434
* remove references to 'nvidia' and 'pytorch' conda channels by @jameslamb in https://github.com/rapidsai/cugraph/pull/5426
* check-nightly-ci: remove testing config by @jameslamb in https://github.com/rapidsai/cugraph/pull/5436
* Update raft headers by @aamijar in https://github.com/rapidsai/cugraph/pull/5429
* Drop `thrust::constant_iterator` in favor of `cuda::constant_iterator` by @miscco in https://github.com/rapidsai/cugraph/pull/5430
* Drop usage of thrust function objects in favor of cuda::std ones by @miscco in https://github.com/rapidsai/cugraph/pull/5431
* Fix ucx link errors in pip devcontainers by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5435
* Drop `thrust::transform_iterator` in favor of `cuda::transform_iterator` by @miscco in https://github.com/rapidsai/cugraph/pull/5428
* refactor(limited api): add explicit `wheel.py-api` to `pyproject.toml`
 by @gforsyth in https://github.com/rapidsai/cugraph/pull/5440
* Add make_initialized_edge_(src|dst_)property utility functions. by @seunghwak in https://github.com/rapidsai/cugraph/pull/5441
* Update Cython lower bound pin to 3.2.2 by @vyasr in https://github.com/rapidsai/cugraph/pull/5449
* Remove pytest upper bound pin by @vyasr in https://github.com/rapidsai/cugraph/pull/5450
* Add support for Python 3.14 by @gforsyth in https://github.com/rapidsai/cugraph/pull/5439
* wheels: use cuda-toolkit runtime wheels by @jameslamb in https://github.com/rapidsai/cugraph/pull/5444
* Avoid deprecated jit_unspill in dask tests by @TomAugspurger in https://github.com/rapidsai/cugraph/pull/5456
* add no_pytorch matrix option in dependencies.yaml by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5454
* fix verify-hardcoded-versions issues by @jameslamb in https://github.com/rapidsai/cugraph/pull/5462
* ensure 'torch' CUDA wheels are installed in CI, remove unused dependencies by @jameslamb in https://github.com/rapidsai/cugraph/pull/5453
* Re-enables tests on RTX Pro 6000 by @rlratzel in https://github.com/rapidsai/cugraph/pull/5445
* enforce a floor on libnvjitlink, build wheels with CUDA 13.0.x, test wheels against mix of CTK versions by @jameslamb in https://github.com/rapidsai/cugraph/pull/5457
* C++ Disjoint sampling implementation by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5414

## New Contributors
* @aamijar made their first contribution in https://github.com/rapidsai/cugraph/pull/5429

**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v26.04.00a...release/26.04

# cugraph 26.02.00 (4 Feb 2026)

### 🚨 Breaking Changes
* Default to static linking of libcudart by @bdice in https://github.com/rapidsai/cugraph/pull/5366
* Require C++20 by @bdice in https://github.com/rapidsai/cugraph/pull/5310
### 🐛 Bug Fixes
* Main merge release/25.12 (unblock forward merge) by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5354
* Include `<thrust/distance.h>` where it is used by @bdice in https://github.com/rapidsai/cugraph/pull/5357
* Bug fix in per_v_transform_reduce(_if)_incoming|outgoing_e by @seunghwak in https://github.com/rapidsai/cugraph/pull/5360
* Specify argument types inside proclaim_return_type by @vyasr in https://github.com/rapidsai/cugraph/pull/5379
* Fix bug in multi-GPU sampling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5372
* Update examples to incorporate the latest changes to the API by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5389
### 🚀 New Features
### 🛠️ Improvements
* Addressing FIXMEs by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5330
* Use strict priority in CI conda tests by @bdice in https://github.com/rapidsai/cugraph/pull/5352
* Use strict priority in CI conda tests by @bdice in https://github.com/rapidsai/cugraph/pull/5359
* CUDA 13: use releases, not nightlies, for PyTorch wheels by @jameslamb in https://github.com/rapidsai/cugraph/pull/5356
* Remove alpha specs from non-RAPIDS dependencies by @bdice in https://github.com/rapidsai/cugraph/pull/5362
* Remove deprecated raft::random::uniformInt usage by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5365
* Compatibility fixes for CCCL 3.2 by @bdice in https://github.com/rapidsai/cugraph/pull/5363
* Add devcontainer fallback for C++ test location by @bdice in https://github.com/rapidsai/cugraph/pull/5369
* Removes experimental `PropertyGraph` (SG and MG) and all references by @rlratzel in https://github.com/rapidsai/cugraph/pull/5374
* Proclaim return types and other fixes needed for CCCL 3.2 by @bdice in https://github.com/rapidsai/cugraph/pull/5375
* Empty commit to trigger a build by @bdice in https://github.com/rapidsai/cugraph/pull/5377
* Use SPDX license identifiers in pyproject.toml, bump build dependency floors by @jameslamb in https://github.com/rapidsai/cugraph/pull/5380
* Add CUDA 13.1 support by @bdice in https://github.com/rapidsai/cugraph/pull/5373
* Remove cumlprims from clang-format by @bdice in https://github.com/rapidsai/cugraph/pull/5382
* Cleanup empty by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5385
* Empty commit to trigger a build by @jameslamb in https://github.com/rapidsai/cugraph/pull/5391
* Fix negative sampling with biases by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5386
* Improve Error Messages from MissingUCXX by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5378
* build and test against CUDA 13.1.0 by @jameslamb in https://github.com/rapidsai/cugraph/pull/5383
* Use main shared-workflows branch by @jameslamb in https://github.com/rapidsai/cugraph/pull/5396
* Replace deprecated thrust facilities in favor of `libcu++` ones by @miscco in https://github.com/rapidsai/cugraph/pull/5394
* Remove incorrect documentation main-to-release replacements by @AyodeAwe in https://github.com/rapidsai/cugraph/pull/5400
* Update RMM memory resource APIs to ref-based equivalents by @bdice in https://github.com/rapidsai/cugraph/pull/5392
* Fix MG Leiden UB in std::move, re-enable MG Python tests by @rlratzel in https://github.com/rapidsai/cugraph/pull/5398
* wheel builds: react to changes in pip's handling of build constraints by @mmccarty in https://github.com/rapidsai/cugraph/pull/5399
* Replace deprecated thrust tuple facilities with cuda::std equivalents by @bdice in https://github.com/rapidsai/cugraph/pull/5404
* fix(build): build package on merge to `release/*` branch by @gforsyth in https://github.com/rapidsai/cugraph/pull/5409


**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v26.02.00a...release/26.02

# cugraph 25.12.00 (10 Dec 2025)

### 🚨 Breaking Changes
* Add support for other temporal comparisons by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5283
* Dropping cuGraph Service by @BradReesWork in https://github.com/rapidsai/cugraph/pull/5325
* Require CUDA 12.2+ by @jakirkham in https://github.com/rapidsai/cugraph/pull/5327
* Remove Old Sampling API by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5335
* Time filtering hop 0 by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5328
* Deprecate Distributed Sampling API by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5336
### 🐛 Bug Fixes
* Skip failing dataset test for now by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5301
* Fix `force_atlas2` on empty graphs by @eriknw in https://github.com/rapidsai/cugraph/pull/5303
* Fix `G.nodes()` returning internal vertex IDs by @eriknw in https://github.com/rapidsai/cugraph/pull/5304
* Use pinned_host_memory_resource for device-accessible memory in renumbering.cu by @bdice in https://github.com/rapidsai/cugraph/pull/5317
* Fix warning in unreachable device code by @bdice in https://github.com/rapidsai/cugraph/pull/5316
* Pin Cython pre-3.2.0 and PyTest pre-9 by @jakirkham in https://github.com/rapidsai/cugraph/pull/5340
* refactored update-version.sh to handle new branching strategy by @rockhowse in https://github.com/rapidsai/cugraph/pull/5341
### 📖 Documentation
* Use Docker CUDA major-version tags by @bdice in https://github.com/rapidsai/cugraph/pull/5291
### 🚀 New Features
* [FEA] Update pylibcugraph to support different temporal comparisons by @alexbarghi-nv in https://github.com/rapidsai/cugraph/pull/5345
### 🛠️ Improvements
* Update `RAPIDS_BRANCH`, codify changes in `update-version.sh` by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5278
* Update for cudf.DataFrame.from_pandas deprecation by @TomAugspurger in https://github.com/rapidsai/cugraph/pull/5286
* Update to rapids-logger 0.2 by @bdice in https://github.com/rapidsai/cugraph/pull/5298
* `force_atlas2`: allow vertex mass to be given by the user by @eriknw in https://github.com/rapidsai/cugraph/pull/5293
* Use pinned_host_memory_resource instead of pinned_memory_resource. by @bdice in https://github.com/rapidsai/cugraph/pull/5312
* Enable `sccache-dist` connection pool by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5314
* Use main in RAPIDS_BRANCH by @bdice in https://github.com/rapidsai/cugraph/pull/5318
* Fix ForceAtlas2 speed factor in prevent_overlapping mode by @MathisHammel in https://github.com/rapidsai/cugraph/pull/5295
* Use main shared-workflows branch by @bdice in https://github.com/rapidsai/cugraph/pull/5319
* Update the code to be compatible with the new cuco stream-ordered allocator by @PointKernel in https://github.com/rapidsai/cugraph/pull/5311
* Use SPDX for all copyright headers by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5320
* Remove shims for CCCL < 3.1 compatibility by @bdice in https://github.com/rapidsai/cugraph/pull/5331
* Migrate cugraph to CCCL memory resource interface by @bdice in https://github.com/rapidsai/cugraph/pull/5337
* Use ruff-check, ruff-format instead of flake8, black by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5334
* Fixes networkx version checks for skipping certain tests. by @rlratzel in https://github.com/rapidsai/cugraph/pull/5333
* rename edge_time_t to time_stamp_t by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5339
* Enable merge barriers by @KyleFromNVIDIA in https://github.com/rapidsai/cugraph/pull/5344
* Update RMM includes from `<rmm/mr/device/*>` to `<rmm/mr/*>` by @bdice in https://github.com/rapidsai/cugraph/pull/5343
* New sampling flag for disjoint sampling by @ChuckHastings in https://github.com/rapidsai/cugraph/pull/5342
* Update API to leverage cuVS Spectral clustering by @jnke2016 in https://github.com/rapidsai/cugraph/pull/5326
* Use `sccache-dist` build cluster for conda and wheel builds by @trxcllnt in https://github.com/rapidsai/cugraph/pull/5332
* Requires NX 3.5 for edge BC tests by @rlratzel in https://github.com/rapidsai/cugraph/pull/5355

## New Contributors
* @rockhowse made their first contribution in https://github.com/rapidsai/cugraph/pull/5341

**Full Changelog**: https://github.com/rapidsai/cugraph/compare/v25.12.00a...release/25.12

# cugraph 25.10.00 (8 Oct 2025)

## 🚨 Breaking Changes

- Fix `cugraph-service` Failure and Re-enable CI Tests ([#5268](https://github.com/rapidsai/cugraph/pull/5268)) [@nv-rliu](https://github.com/nv-rliu)
- ForceAtlas2: continue #5213 for `prevent_overlapping` and `mobility` ([#5260](https://github.com/rapidsai/cugraph/pull/5260)) [@eriknw](https://github.com/eriknw)
- Update create graph to use arithmetic types ([#5248](https://github.com/rapidsai/cugraph/pull/5248)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove subgraph extraction ([#5247](https://github.com/rapidsai/cugraph/pull/5247)) [@BradReesWork](https://github.com/BradReesWork)
- Update shuffle_ext_vertices, shuffle_int_vertices, shuffle_local_edge_srcs to take std::vector&lt;arithemtic_devcie_uvector_t&gt; ([#5225](https://github.com/rapidsai/cugraph/pull/5225)) [@seunghwak](https://github.com/seunghwak)
- cleanup and dropping NX ([#5194](https://github.com/rapidsai/cugraph/pull/5194)) [@BradReesWork](https://github.com/BradReesWork)
- Re-enable spectral clustering ([#5151](https://github.com/rapidsai/cugraph/pull/5151)) [@jnke2016](https://github.com/jnke2016)

## 🐛 Bug Fixes

- bug fix - incorrect if statement causing GNN failure ([#5297](https://github.com/rapidsai/cugraph/pull/5297)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix `cugraph-service` Failure and Re-enable CI Tests ([#5268](https://github.com/rapidsai/cugraph/pull/5268)) [@nv-rliu](https://github.com/nv-rliu)
- [BUG] Fix Sampling Output Parameters for Temporal Sampling API ([#5267](https://github.com/rapidsai/cugraph/pull/5267)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Skip failing cugraph-service tests for 25.10 CI ([#5265](https://github.com/rapidsai/cugraph/pull/5265)) [@nv-rliu](https://github.com/nv-rliu)
- check that optional is set before resizing ([#5245](https://github.com/rapidsai/cugraph/pull/5245)) [@ChuckHastings](https://github.com/ChuckHastings)
- mg_util supports running on tegra like machines ([#5241](https://github.com/rapidsai/cugraph/pull/5241)) [@robertmaynard](https://github.com/robertmaynard)
- Fix incorrect filter in ForceAtlas2 attraction kernel ([#5229](https://github.com/rapidsai/cugraph/pull/5229)) [@MathisHammel](https://github.com/MathisHammel)

## 📖 Documentation

- removing change blocks and some diagram improvements ([#5231](https://github.com/rapidsai/cugraph/pull/5231)) [@acostadon](https://github.com/acostadon)

## 🛠️ Improvements

- Fix missed deps in `update-version.sh` ([#5287](https://github.com/rapidsai/cugraph/pull/5287)) [@AyodeAwe](https://github.com/AyodeAwe)
- Empty commit to trigger a build ([#5274](https://github.com/rapidsai/cugraph/pull/5274)) [@msarahan](https://github.com/msarahan)
- Clarify supported type combination ([#5273](https://github.com/rapidsai/cugraph/pull/5273)) [@jnke2016](https://github.com/jnke2016)
- deprecate cugraph-service ([#5269](https://github.com/rapidsai/cugraph/pull/5269)) [@BradReesWork](https://github.com/BradReesWork)
- Update balanced_edge_test ([#5262](https://github.com/rapidsai/cugraph/pull/5262)) [@ChuckHastings](https://github.com/ChuckHastings)
- ForceAtlas2: continue #5213 for `prevent_overlapping` and `mobility` ([#5260](https://github.com/rapidsai/cugraph/pull/5260)) [@eriknw](https://github.com/eriknw)
- Configure repo for automatic release notes generation ([#5258](https://github.com/rapidsai/cugraph/pull/5258)) [@AyodeAwe](https://github.com/AyodeAwe)
- update dependencies: numba (&gt;=0.60.0) ([#5253](https://github.com/rapidsai/cugraph/pull/5253)) [@jameslamb](https://github.com/jameslamb)
- Implement two level near far method in SSSP and initial Graph 500 SSSP driver code ([#5252](https://github.com/rapidsai/cugraph/pull/5252)) [@seunghwak](https://github.com/seunghwak)
- Adds Leiden benchmark ([#5251](https://github.com/rapidsai/cugraph/pull/5251)) [@rlratzel](https://github.com/rlratzel)
- Temporal Sampling PLC API ([#5250](https://github.com/rapidsai/cugraph/pull/5250)) [@jnke2016](https://github.com/jnke2016)
- Use branch-25.10 again ([#5249](https://github.com/rapidsai/cugraph/pull/5249)) [@jameslamb](https://github.com/jameslamb)
- Update create graph to use arithmetic types ([#5248](https://github.com/rapidsai/cugraph/pull/5248)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove subgraph extraction ([#5247](https://github.com/rapidsai/cugraph/pull/5247)) [@BradReesWork](https://github.com/BradReesWork)
- fix pytorch requirement for CUDA 13 builds ([#5244](https://github.com/rapidsai/cugraph/pull/5244)) [@jameslamb](https://github.com/jameslamb)
- use dask-cuda[cu12, cu13] extras for wheel dependencies ([#5243](https://github.com/rapidsai/cugraph/pull/5243)) [@jameslamb](https://github.com/jameslamb)
- Update rapids-dependency-file-generator ([#5240](https://github.com/rapidsai/cugraph/pull/5240)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Move from UCX-Py to UCXX ([#5238](https://github.com/rapidsai/cugraph/pull/5238)) [@pentschev](https://github.com/pentschev)
- remove cugraph-pyg and wholegraph configuration ([#5237](https://github.com/rapidsai/cugraph/pull/5237)) [@jameslamb](https://github.com/jameslamb)
- Build and test with CUDA 13.0.0 ([#5236](https://github.com/rapidsai/cugraph/pull/5236)) [@jameslamb](https://github.com/jameslamb)
- Refactor Graph 500 BFS code and replace thrust::tuple with cuda::std::tuple ([#5235](https://github.com/rapidsai/cugraph/pull/5235)) [@seunghwak](https://github.com/seunghwak)
- Temporal Sampling C API ([#5232](https://github.com/rapidsai/cugraph/pull/5232)) [@ChuckHastings](https://github.com/ChuckHastings)
- Raise wheel size threshold for libcugraph ([#5230](https://github.com/rapidsai/cugraph/pull/5230)) [@ChuckHastings](https://github.com/ChuckHastings)
- Migrate from thrust::tuple to cuda::std::tuple ([#5226](https://github.com/rapidsai/cugraph/pull/5226)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update shuffle_ext_vertices, shuffle_int_vertices, shuffle_local_edge_srcs to take std::vector&lt;arithemtic_devcie_uvector_t&gt; ([#5225](https://github.com/rapidsai/cugraph/pull/5225)) [@seunghwak](https://github.com/seunghwak)
- Use build cluster in devcontainers ([#5223](https://github.com/rapidsai/cugraph/pull/5223)) [@trxcllnt](https://github.com/trxcllnt)
- Use rapids_cuda_enable_fatbin_compression ([#5222](https://github.com/rapidsai/cugraph/pull/5222)) [@robertmaynard](https://github.com/robertmaynard)
- Update rapids_config to handle user defined branch name ([#5218](https://github.com/rapidsai/cugraph/pull/5218)) [@robertmaynard](https://github.com/robertmaynard)
- performance notebook improvements ([#5217](https://github.com/rapidsai/cugraph/pull/5217)) [@acostadon](https://github.com/acostadon)
- Update rapids-build-backend to 0.4.1 ([#5211](https://github.com/rapidsai/cugraph/pull/5211)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Concurrent multisource backwardpass ([#5206](https://github.com/rapidsai/cugraph/pull/5206)) [@HowardHuang1](https://github.com/HowardHuang1)
- ci(labeler): update labeler action to [@v5 ([#5205](https://github.com/rapidsai/cugraph/pull/5205)) @gforsyth](https://github.com/v5 ([#5205](https://github.com/rapidsai/cugraph/pull/5205)) @gforsyth)
- Allows Dataset method `get_edgelist()` to be called on a CPU-only system ([#5196](https://github.com/rapidsai/cugraph/pull/5196)) [@rlratzel](https://github.com/rlratzel)
- cugraph RAPIDS dependency now use the new rapids-cmake branch info ([#5195](https://github.com/rapidsai/cugraph/pull/5195)) [@robertmaynard](https://github.com/robertmaynard)
- cleanup and dropping NX ([#5194](https://github.com/rapidsai/cugraph/pull/5194)) [@BradReesWork](https://github.com/BradReesWork)
- Allow latest OS in devcontainers ([#5188](https://github.com/rapidsai/cugraph/pull/5188)) [@bdice](https://github.com/bdice)
- Update build infra to support new branching strategy ([#5172](https://github.com/rapidsai/cugraph/pull/5172)) [@robertmaynard](https://github.com/robertmaynard)
- Temporal Graph Construction C API ([#5161](https://github.com/rapidsai/cugraph/pull/5161)) [@ChuckHastings](https://github.com/ChuckHastings)
- Re-enable spectral clustering ([#5151](https://github.com/rapidsai/cugraph/pull/5151)) [@jnke2016](https://github.com/jnke2016)
- Improve betweenness centrality performance ([#5146](https://github.com/rapidsai/cugraph/pull/5146)) [@HowardHuang1](https://github.com/HowardHuang1)
- Use GCC 14 in conda builds. ([#5124](https://github.com/rapidsai/cugraph/pull/5124)) [@vyasr](https://github.com/vyasr)

# cugraph 25.08.00 (6 Aug 2025)

## 🚨 Breaking Changes

- Move `gnn.comms` to PLC ([#5166](https://github.com/rapidsai/cugraph/pull/5166)) [@nv-rliu](https://github.com/nv-rliu)
- Update decompress_to_edgelist to take an optional large buffer type as an input parameter. ([#5165](https://github.com/rapidsai/cugraph/pull/5165)) [@seunghwak](https://github.com/seunghwak)
- Optionally create a graph object in a large memory buffer ([#5148](https://github.com/rapidsai/cugraph/pull/5148)) [@seunghwak](https://github.com/seunghwak)
- Compile Optimizations - batch 3 ([#5119](https://github.com/rapidsai/cugraph/pull/5119)) [@ChuckHastings](https://github.com/ChuckHastings)
- Optionally store the generated edge list in pinned memory buffer ([#5116](https://github.com/rapidsai/cugraph/pull/5116)) [@seunghwak](https://github.com/seunghwak)
- Resolve inconsistencies in algorithms that do not support self-loops &amp; multi-edges. ([#5109](https://github.com/rapidsai/cugraph/pull/5109)) [@seunghwak](https://github.com/seunghwak)
- Use `pytest-xdist` on Python Tests ([#5102](https://github.com/rapidsai/cugraph/pull/5102)) [@nv-rliu](https://github.com/nv-rliu)
- Remove CUDA 11 from dependencies.yaml ([#5101](https://github.com/rapidsai/cugraph/pull/5101)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- stop uploading packages to downloads.rapids.ai ([#5096](https://github.com/rapidsai/cugraph/pull/5096)) [@jameslamb](https://github.com/jameslamb)

## 🐛 Bug Fixes

- [HOTFIX] Skips PG benchmarks for cyber datasets ([#5209](https://github.com/rapidsai/cugraph/pull/5209)) [@rlratzel](https://github.com/rlratzel)
- Fix sampling bug introduced by compile time optimizations ([#5199](https://github.com/rapidsai/cugraph/pull/5199)) [@ChuckHastings](https://github.com/ChuckHastings)
- [BUG] Fix Broken gnn.comms Import ([#5183](https://github.com/rapidsai/cugraph/pull/5183)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Bug fix in assert() ([#5142](https://github.com/rapidsai/cugraph/pull/5142)) [@seunghwak](https://github.com/seunghwak)
- Fix build error with gcc 14. ([#5127](https://github.com/rapidsai/cugraph/pull/5127)) [@seunghwak](https://github.com/seunghwak)
- Fix Resultset Tests for Compat with `xdist` ([#5125](https://github.com/rapidsai/cugraph/pull/5125)) [@nv-rliu](https://github.com/nv-rliu)
- Allow Graph.from_numpy_array to accept nodes that are types not supported by cupy ([#5123](https://github.com/rapidsai/cugraph/pull/5123)) [@mroeschke](https://github.com/mroeschke)
- Adding GH_TOKEN pass-through to summarize job ([#5118](https://github.com/rapidsai/cugraph/pull/5118)) [@msarahan](https://github.com/msarahan)
- [BUG] Fix Comms Shutdown Function ([#5115](https://github.com/rapidsai/cugraph/pull/5115)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add support for isolated vertices and fix bug in the link prediction algorithms ([#5110](https://github.com/rapidsai/cugraph/pull/5110)) [@jnke2016](https://github.com/jnke2016)
- Update BC computation to address normalization edge conditions ([#5105](https://github.com/rapidsai/cugraph/pull/5105)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix pylibcudf dependency ([#5085](https://github.com/rapidsai/cugraph/pull/5085)) [@vyasr](https://github.com/vyasr)

## 📖 Documentation

- remove references to DGL ([#5197](https://github.com/rapidsai/cugraph/pull/5197)) [@jameslamb](https://github.com/jameslamb)
- redirecting GNN content to the docs pages and fixed libcugraph link ([#5168](https://github.com/rapidsai/cugraph/pull/5168)) [@acostadon](https://github.com/acostadon)
- [DOC] Remove DGL Reference from README ([#5167](https://github.com/rapidsai/cugraph/pull/5167)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- removed cuda 11 reference ([#5163](https://github.com/rapidsai/cugraph/pull/5163)) [@acostadon](https://github.com/acostadon)
- add docs on CI workflow inputs ([#5139](https://github.com/rapidsai/cugraph/pull/5139)) [@jameslamb](https://github.com/jameslamb)

## 🚀 New Features

- Optionally create a graph object in a large memory buffer ([#5148](https://github.com/rapidsai/cugraph/pull/5148)) [@seunghwak](https://github.com/seunghwak)
- Optionally store the generated edge list in pinned memory buffer ([#5116](https://github.com/rapidsai/cugraph/pull/5116)) [@seunghwak](https://github.com/seunghwak)
- Implement transform_gather_e ([#5106](https://github.com/rapidsai/cugraph/pull/5106)) [@seunghwak](https://github.com/seunghwak)
- Add edge_multi_index_property_t ([#5104](https://github.com/rapidsai/cugraph/pull/5104)) [@seunghwak](https://github.com/seunghwak)
- added new benchmark nb to run mg or sg with more algorithms ([#4933](https://github.com/rapidsai/cugraph/pull/4933)) [@acostadon](https://github.com/acostadon)

## 🛠️ Improvements

- Drop old CUDA pre-10 logic ([#5187](https://github.com/rapidsai/cugraph/pull/5187)) [@jakirkham](https://github.com/jakirkham)
- Disable codecov comments ([#5185](https://github.com/rapidsai/cugraph/pull/5185)) [@bdice](https://github.com/bdice)
- Updates UCX test scripts and Dockerfile for CUDA 12.x ([#5174](https://github.com/rapidsai/cugraph/pull/5174)) [@rlratzel](https://github.com/rlratzel)
- Update update_edge_src|dst_property behavior (with vertex list) ([#5173](https://github.com/rapidsai/cugraph/pull/5173)) [@seunghwak](https://github.com/seunghwak)
- Move `gnn.comms` to PLC ([#5166](https://github.com/rapidsai/cugraph/pull/5166)) [@nv-rliu](https://github.com/nv-rliu)
- Update decompress_to_edgelist to take an optional large buffer type as an input parameter. ([#5165](https://github.com/rapidsai/cugraph/pull/5165)) [@seunghwak](https://github.com/seunghwak)
- fix(docker): use versioned `-latest` tag for all `rapidsai` images ([#5164](https://github.com/rapidsai/cugraph/pull/5164)) [@gforsyth](https://github.com/gforsyth)
- Remove cuda11 reference from CMake file ([#5162](https://github.com/rapidsai/cugraph/pull/5162)) [@ChuckHastings](https://github.com/ChuckHastings)
- Relax PyTorch pinning to &gt;=2.3. ([#5159](https://github.com/rapidsai/cugraph/pull/5159)) [@bdice](https://github.com/bdice)
- [IMP] Allow Metadata Specification in Distributed Sampler ([#5152](https://github.com/rapidsai/cugraph/pull/5152)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add test for Cosine Similarity algorithm ([#5150](https://github.com/rapidsai/cugraph/pull/5150)) [@jnke2016](https://github.com/jnke2016)
- Fix calls to Client.scheduler_info ([#5147](https://github.com/rapidsai/cugraph/pull/5147)) [@TomAugspurger](https://github.com/TomAugspurger)
- Update MST test ([#5143](https://github.com/rapidsai/cugraph/pull/5143)) [@jnke2016](https://github.com/jnke2016)
- Use CUDA 12.9 in Conda, Devcontainers, Spark, GHA, etc. ([#5137](https://github.com/rapidsai/cugraph/pull/5137)) [@jakirkham](https://github.com/jakirkham)
- Correct C API test for uniform neighborhood sampling ([#5136](https://github.com/rapidsai/cugraph/pull/5136)) [@ChuckHastings](https://github.com/ChuckHastings)
- Re-enable cugraph service test ([#5134](https://github.com/rapidsai/cugraph/pull/5134)) [@jnke2016](https://github.com/jnke2016)
- First set of updates - Centrality and community ([#5133](https://github.com/rapidsai/cugraph/pull/5133)) [@BradReesWork](https://github.com/BradReesWork)
- Compile Optimizations - batch 4 ([#5132](https://github.com/rapidsai/cugraph/pull/5132)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove nvidia and dask channels ([#5129](https://github.com/rapidsai/cugraph/pull/5129)) [@vyasr](https://github.com/vyasr)
- Temporarily Disable Cugraph Service test ([#5128](https://github.com/rapidsai/cugraph/pull/5128)) [@jnke2016](https://github.com/jnke2016)
- refactor(rattler): remove cuda11 options and general cleanup ([#5126](https://github.com/rapidsai/cugraph/pull/5126)) [@gforsyth](https://github.com/gforsyth)
- Remove the deprecated random walks API ([#5122](https://github.com/rapidsai/cugraph/pull/5122)) [@jnke2016](https://github.com/jnke2016)
- Remove deprecation warning when symmetrizing the edgelist ([#5121](https://github.com/rapidsai/cugraph/pull/5121)) [@jnke2016](https://github.com/jnke2016)
- Compile Optimizations - batch 3 ([#5119](https://github.com/rapidsai/cugraph/pull/5119)) [@ChuckHastings](https://github.com/ChuckHastings)
- Compile optimizations - batch 2 ([#5117](https://github.com/rapidsai/cugraph/pull/5117)) [@ChuckHastings](https://github.com/ChuckHastings)
- Refactor `cugraph.datasets` tests to be `xdist` compatible ([#5114](https://github.com/rapidsai/cugraph/pull/5114)) [@nv-rliu](https://github.com/nv-rliu)
- Compilation optimizations - batch 1 ([#5112](https://github.com/rapidsai/cugraph/pull/5112)) [@ChuckHastings](https://github.com/ChuckHastings)
- Resolve inconsistencies in algorithms that do not support self-loops &amp; multi-edges. ([#5109](https://github.com/rapidsai/cugraph/pull/5109)) [@seunghwak](https://github.com/seunghwak)
- Use `pytest-xdist` on Python Tests ([#5102](https://github.com/rapidsai/cugraph/pull/5102)) [@nv-rliu](https://github.com/nv-rliu)
- Remove CUDA 11 from dependencies.yaml ([#5101](https://github.com/rapidsai/cugraph/pull/5101)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Remove CUDA 11 devcontainers and update CI scripts ([#5100](https://github.com/rapidsai/cugraph/pull/5100)) [@bdice](https://github.com/bdice)
- Require Cython&gt;=3.1.2 ([#5097](https://github.com/rapidsai/cugraph/pull/5097)) [@vyasr](https://github.com/vyasr)
- stop uploading packages to downloads.rapids.ai ([#5096](https://github.com/rapidsai/cugraph/pull/5096)) [@jameslamb](https://github.com/jameslamb)
- Branch 25.08 merge 25.06 ([#5090](https://github.com/rapidsai/cugraph/pull/5090)) [@rlratzel](https://github.com/rlratzel)
- Forward-merge branch-25.06 into branch-25.08 ([#5079](https://github.com/rapidsai/cugraph/pull/5079)) [@gforsyth](https://github.com/gforsyth)
- Forward-merge branch-25.06 into branch-25.08 ([#5062](https://github.com/rapidsai/cugraph/pull/5062)) [@gforsyth](https://github.com/gforsyth)
- Temporal sampling implementation ([#4994](https://github.com/rapidsai/cugraph/pull/4994)) [@ChuckHastings](https://github.com/ChuckHastings)

# cugraph 25.06.00 (5 Jun 2025)

## 🚨 Breaking Changes

- Convert non-type template parameter store_transposed in edge_src|dst_property_t to a runtime parameter ([#5074](https://github.com/rapidsai/cugraph/pull/5074)) [@seunghwak](https://github.com/seunghwak)
- Remove Remaining cuGraph-DGL Code ([#5061](https://github.com/rapidsai/cugraph/pull/5061)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Simplify edge_property_t ([#5053](https://github.com/rapidsai/cugraph/pull/5053)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add support for random state to FA2 ([#5052](https://github.com/rapidsai/cugraph/pull/5052)) [@jnke2016](https://github.com/jnke2016)

## 🐛 Bug Fixes

- Adds `test_node2vec` to temporary non-xdist test list ([#5084](https://github.com/rapidsai/cugraph/pull/5084)) [@rlratzel](https://github.com/rlratzel)
- Update method retrieving the edgelist ([#5082](https://github.com/rapidsai/cugraph/pull/5082)) [@jnke2016](https://github.com/jnke2016)
- Pin cython to avoid version 3.1.0 because of bug (cython issue 6841) ([#5068](https://github.com/rapidsai/cugraph/pull/5068)) [@rlratzel](https://github.com/rlratzel)
- Fix MSBFS Test Failure ([#5051](https://github.com/rapidsai/cugraph/pull/5051)) [@jnke2016](https://github.com/jnke2016)
- Temporarily disable test so we can upgrade to CCCL 2.8.x ([#5047](https://github.com/rapidsai/cugraph/pull/5047)) [@ChuckHastings](https://github.com/ChuckHastings)
- Added  #include &lt;cuda/std/cmath&gt; for correct cuda::std::log reference ([#5039](https://github.com/rapidsai/cugraph/pull/5039)) [@SagaciousFish](https://github.com/SagaciousFish)
- Fix ForceAtlas2 incorrect loop conditions ([#5030](https://github.com/rapidsai/cugraph/pull/5030)) [@MathisHammel](https://github.com/MathisHammel)
- Fix sampling primitive build error. ([#5004](https://github.com/rapidsai/cugraph/pull/5004)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Test WCC with edge masking ([#5093](https://github.com/rapidsai/cugraph/pull/5093)) [@seunghwak](https://github.com/seunghwak)
- use &#39;rapids-init-pip&#39; in wheel CI, other CI changes ([#5089](https://github.com/rapidsai/cugraph/pull/5089)) [@jameslamb](https://github.com/jameslamb)
- Removes unnecessary dependencies from cugraph-service ([#5087](https://github.com/rapidsai/cugraph/pull/5087)) [@rlratzel](https://github.com/rlratzel)
- Utility functions to create an edge_src|dst_property view objects. ([#5078](https://github.com/rapidsai/cugraph/pull/5078)) [@seunghwak](https://github.com/seunghwak)
- Test code for Graph 500 BFS ([#5077](https://github.com/rapidsai/cugraph/pull/5077)) [@seunghwak](https://github.com/seunghwak)
- Remove pure=False from client.compute calls ([#5076](https://github.com/rapidsai/cugraph/pull/5076)) [@TomAugspurger](https://github.com/TomAugspurger)
- Finish CUDA 12.9 migration and use branch-25.06 workflows ([#5075](https://github.com/rapidsai/cugraph/pull/5075)) [@bdice](https://github.com/bdice)
- Convert non-type template parameter store_transposed in edge_src|dst_property_t to a runtime parameter ([#5074](https://github.com/rapidsai/cugraph/pull/5074)) [@seunghwak](https://github.com/seunghwak)
- Update to clang 20 ([#5073](https://github.com/rapidsai/cugraph/pull/5073)) [@bdice](https://github.com/bdice)
- Remove get_test_data before tests run. ([#5072](https://github.com/rapidsai/cugraph/pull/5072)) [@bdice](https://github.com/bdice)
- Make thrust_tuple_cat device callable. ([#5070](https://github.com/rapidsai/cugraph/pull/5070)) [@seunghwak](https://github.com/seunghwak)
- Quote head_rev in conda recipes ([#5069](https://github.com/rapidsai/cugraph/pull/5069)) [@bdice](https://github.com/bdice)
- fix(rattler): add librmm to host to fix overlinking errors ([#5065](https://github.com/rapidsai/cugraph/pull/5065)) [@gforsyth](https://github.com/gforsyth)
- CUDA 12.9 use updated compression flags ([#5064](https://github.com/rapidsai/cugraph/pull/5064)) [@robertmaynard](https://github.com/robertmaynard)
- Remove Remaining cuGraph-DGL Code ([#5061](https://github.com/rapidsai/cugraph/pull/5061)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Exclude librmm.so from auditwheel ([#5058](https://github.com/rapidsai/cugraph/pull/5058)) [@bdice](https://github.com/bdice)
- Add support for Python 3.13 ([#5057](https://github.com/rapidsai/cugraph/pull/5057)) [@gforsyth](https://github.com/gforsyth)
- Simplify edge_property_t ([#5053](https://github.com/rapidsai/cugraph/pull/5053)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add support for random state to FA2 ([#5052](https://github.com/rapidsai/cugraph/pull/5052)) [@jnke2016](https://github.com/jnke2016)
- [BUGFIX] Fixed quoting in wheel paths in cugraph and pylibcugraph tests ([#5049](https://github.com/rapidsai/cugraph/pull/5049)) [@VenkateshJaya](https://github.com/VenkateshJaya)
- Fix failing test with new cccl ([#5046](https://github.com/rapidsai/cugraph/pull/5046)) [@ChuckHastings](https://github.com/ChuckHastings)
- add C implementation of MST ([#5044](https://github.com/rapidsai/cugraph/pull/5044)) [@jnke2016](https://github.com/jnke2016)
- Download build artifacts from GitHub for CI ([#5043](https://github.com/rapidsai/cugraph/pull/5043)) [@VenkateshJaya](https://github.com/VenkateshJaya)
- Avoid unnecessary libcugraph wheel builds ([#5037](https://github.com/rapidsai/cugraph/pull/5037)) [@VenkateshJaya](https://github.com/VenkateshJaya)
- Use public pylibcudf APIs in graph_primtypes ([#5036](https://github.com/rapidsai/cugraph/pull/5036)) [@mroeschke](https://github.com/mroeschke)
- refactor(rattler): enable strict channel priority for builds ([#5035](https://github.com/rapidsai/cugraph/pull/5035)) [@gforsyth](https://github.com/gforsyth)
- Reduce peak memory usage ([#5031](https://github.com/rapidsai/cugraph/pull/5031)) [@seunghwak](https://github.com/seunghwak)
- Avoid private cuDF Python APIs ([#5028](https://github.com/rapidsai/cugraph/pull/5028)) [@mroeschke](https://github.com/mroeschke)
- Use pytest-xdist for parallel testing ([#5027](https://github.com/rapidsai/cugraph/pull/5027)) [@bdice](https://github.com/bdice)
- Vendor RAPIDS.cmake ([#5024](https://github.com/rapidsai/cugraph/pull/5024)) [@bdice](https://github.com/bdice)
- Add missing thrust headers &amp; Pass dtype objects to cuDF as_column ([#5023](https://github.com/rapidsai/cugraph/pull/5023)) [@alliepiper](https://github.com/alliepiper)
- Add ARM conda environments ([#5021](https://github.com/rapidsai/cugraph/pull/5021)) [@bdice](https://github.com/bdice)
- Add missing shuffle function declarations in shuffle_funcstions.hpp ([#5018](https://github.com/rapidsai/cugraph/pull/5018)) [@seunghwak](https://github.com/seunghwak)
- Do not pretend to default initialize a device lambda ([#5015](https://github.com/rapidsai/cugraph/pull/5015)) [@miscco](https://github.com/miscco)
- Update C++ test binary file output directory from build/tests to build/gtests ([#5014](https://github.com/rapidsai/cugraph/pull/5014)) [@seunghwak](https://github.com/seunghwak)
- Replace `Thrust` iterator facilities with `libcu++` ones ([#5013](https://github.com/rapidsai/cugraph/pull/5013)) [@miscco](https://github.com/miscco)
- Branch 25.06 merge 25.04 ([#5007](https://github.com/rapidsai/cugraph/pull/5007)) [@rlratzel](https://github.com/rlratzel)
- Fixes Failing Cugraph Uniform Neighbor Sample Benchmark ([#5001](https://github.com/rapidsai/cugraph/pull/5001)) [@nv-rliu](https://github.com/nv-rliu)
- Port all conda recipes to `rattler-build` ([#4999](https://github.com/rapidsai/cugraph/pull/4999)) [@gforsyth](https://github.com/gforsyth)
- Moving wheel builds to specified location and uploading build artifacts to Github ([#4993](https://github.com/rapidsai/cugraph/pull/4993)) [@VenkateshJaya](https://github.com/VenkateshJaya)
- Refactor Python Neighborhood Sample ([#4988](https://github.com/rapidsai/cugraph/pull/4988)) [@jnke2016](https://github.com/jnke2016)
- Add shellcheck to pre-commit and fix warnings ([#4954](https://github.com/rapidsai/cugraph/pull/4954)) [@gforsyth](https://github.com/gforsyth)

# cugraph 25.04.00 (9 Apr 2025)

## 🚨 Breaking Changes

- Take vertex_partition_range_offsets(_lasts) using a raft::host_span instead of std::vector constant reference. ([#4959](https://github.com/rapidsai/cugraph/pull/4959)) [@seunghwak](https://github.com/seunghwak)
- Use raft::host_span instead of const reference to std::vector ([#4931](https://github.com/rapidsai/cugraph/pull/4931)) [@seunghwak](https://github.com/seunghwak)
- Remove Obsolete GNN Benchmarks ([#4929](https://github.com/rapidsai/cugraph/pull/4929)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update heterogeneous sampling algorithm code to use the newly developed heterogeneous sampling primitve. ([#4922](https://github.com/rapidsai/cugraph/pull/4922)) [@seunghwak](https://github.com/seunghwak)
- Use new rapids-logger library ([#4911](https://github.com/rapidsai/cugraph/pull/4911)) [@vyasr](https://github.com/vyasr)
- Forward-merge branch-25.02 into branch-25.04 ([#4907](https://github.com/rapidsai/cugraph/pull/4907)) [@nv-rliu](https://github.com/nv-rliu)

## 🐛 Bug Fixes

- Fix compiler dependency on ARM ([#4980](https://github.com/rapidsai/cugraph/pull/4980)) [@bdice](https://github.com/bdice)
- Update Betweenness Centrality normalization ([#4974](https://github.com/rapidsai/cugraph/pull/4974)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix update-version script ([#4972](https://github.com/rapidsai/cugraph/pull/4972)) [@raydouglass](https://github.com/raydouglass)
- Updates call to `as_column` for new requirement on `dtype` arg ([#4965](https://github.com/rapidsai/cugraph/pull/4965)) [@rlratzel](https://github.com/rlratzel)
- Fix datasets API (no longer experimental) ([#4964](https://github.com/rapidsai/cugraph/pull/4964)) [@bdice](https://github.com/bdice)
- remove_multi_edges bug fix. ([#4961](https://github.com/rapidsai/cugraph/pull/4961)) [@seunghwak](https://github.com/seunghwak)
- temporarily increase the timeout for nightly test failures ([#4957](https://github.com/rapidsai/cugraph/pull/4957)) [@ChuckHastings](https://github.com/ChuckHastings)
- CUDF changed API to assume the dtype is already converted to a cudf type ([#4955](https://github.com/rapidsai/cugraph/pull/4955)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix devcontainer names ([#4908](https://github.com/rapidsai/cugraph/pull/4908)) [@bdice](https://github.com/bdice)
- Remove Redundant Sort in BC test ([#4899](https://github.com/rapidsai/cugraph/pull/4899)) [@nv-rliu](https://github.com/nv-rliu)

## 📖 Documentation

- Remove Obsolete GNN Benchmarks ([#4929](https://github.com/rapidsai/cugraph/pull/4929)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🚀 New Features

- Add local edge source/destination shuffle functions and clean up shuffle utility functions. ([#4936](https://github.com/rapidsai/cugraph/pull/4936)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Revert &quot;ci: pre-filter 11.4 jobs before they are enabled in shared workflows ([#4975)&quot; (#4995](https://github.com/rapidsai/cugraph/pull/4975)&quot; (#4995)) [@divyegala](https://github.com/divyegala)
- Reduce peak memory requirement of WCC ([#4990](https://github.com/rapidsai/cugraph/pull/4990)) [@seunghwak](https://github.com/seunghwak)
- Revert hacks around compile issue with host device deduction ([#4985](https://github.com/rapidsai/cugraph/pull/4985)) [@miscco](https://github.com/miscco)
- Remove largest property graph test to avoid OOM in CI ([#4981](https://github.com/rapidsai/cugraph/pull/4981)) [@ChuckHastings](https://github.com/ChuckHastings)
- Revert &quot;temporarily increase the timeout for nightly test failures&quot; ([#4957) (#4979](https://github.com/rapidsai/cugraph/pull/4957) (#4979)) [@divyegala](https://github.com/divyegala)
- ci: pre-filter 11.4 jobs before they are enabled in shared workflows ([#4975](https://github.com/rapidsai/cugraph/pull/4975)) [@gforsyth](https://github.com/gforsyth)
- [CTK 12.5]: Avoid another compiler issue with host device detection ([#4971](https://github.com/rapidsai/cugraph/pull/4971)) [@miscco](https://github.com/miscco)
- Update remove_multi_edges to support edge list in multiple chunks. ([#4970](https://github.com/rapidsai/cugraph/pull/4970)) [@seunghwak](https://github.com/seunghwak)
- Refactor Force Atlas 2 ([#4969](https://github.com/rapidsai/cugraph/pull/4969)) [@jnke2016](https://github.com/jnke2016)
- Optimize check for vertex existence ([#4966](https://github.com/rapidsai/cugraph/pull/4966)) [@jnke2016](https://github.com/jnke2016)
- Reduce memory footprint of core number computation. ([#4963](https://github.com/rapidsai/cugraph/pull/4963)) [@seunghwak](https://github.com/seunghwak)
- Silence compiler warnings about host device destructor ([#4960](https://github.com/rapidsai/cugraph/pull/4960)) [@miscco](https://github.com/miscco)
- Take vertex_partition_range_offsets(_lasts) using a raft::host_span instead of std::vector constant reference. ([#4959](https://github.com/rapidsai/cugraph/pull/4959)) [@seunghwak](https://github.com/seunghwak)
- Use CuPy for arrays &amp; CUDA Python for low-level CUDA functions ([#4958](https://github.com/rapidsai/cugraph/pull/4958)) [@jakirkham](https://github.com/jakirkham)
- Reduce downloaded test data in CI ([#4951](https://github.com/rapidsai/cugraph/pull/4951)) [@ChuckHastings](https://github.com/ChuckHastings)
- Use conda-build instead of conda-mambabuild ([#4950](https://github.com/rapidsai/cugraph/pull/4950)) [@bdice](https://github.com/bdice)
- add cugraph-notebook-codeowners to CODEOWNERS ([#4949](https://github.com/rapidsai/cugraph/pull/4949)) [@AyodeAwe](https://github.com/AyodeAwe)
- Replace `cub::Min` with `cuda::minimum` ([#4948](https://github.com/rapidsai/cugraph/pull/4948)) [@miscco](https://github.com/miscco)
- update handling of GNN dependencies ([#4947](https://github.com/rapidsai/cugraph/pull/4947)) [@jameslamb](https://github.com/jameslamb)
- Update primitives to better follow STL/thrust conventions in supporting predicate operations ([#4946](https://github.com/rapidsai/cugraph/pull/4946)) [@seunghwak](https://github.com/seunghwak)
- Require CMake 3.30.4 ([#4938](https://github.com/rapidsai/cugraph/pull/4938)) [@robertmaynard](https://github.com/robertmaynard)
- Create Conda CI test env in one step ([#4935](https://github.com/rapidsai/cugraph/pull/4935)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Account for breaking changes in RAFT API ([#4934](https://github.com/rapidsai/cugraph/pull/4934)) [@divyegala](https://github.com/divyegala)
- Use raft::host_span instead of const reference to std::vector ([#4931](https://github.com/rapidsai/cugraph/pull/4931)) [@seunghwak](https://github.com/seunghwak)
- Use shared-workflows branch-25.04 ([#4927](https://github.com/rapidsai/cugraph/pull/4927)) [@bdice](https://github.com/bdice)
- Replace `thrust::identity` with `cuda::std::identity` ([#4925](https://github.com/rapidsai/cugraph/pull/4925)) [@miscco](https://github.com/miscco)
- Fix CUDA 12.8 build compiler warnings ([#4924](https://github.com/rapidsai/cugraph/pull/4924)) [@seunghwak](https://github.com/seunghwak)
- Enable MTMG tests in CI ([#4923](https://github.com/rapidsai/cugraph/pull/4923)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update heterogeneous sampling algorithm code to use the newly developed heterogeneous sampling primitve. ([#4922](https://github.com/rapidsai/cugraph/pull/4922)) [@seunghwak](https://github.com/seunghwak)
- [FIX] Improve the Warning Displayed for Uneven Batch Distributions ([#4920](https://github.com/rapidsai/cugraph/pull/4920)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add build_type input field for `test.yaml` ([#4918](https://github.com/rapidsai/cugraph/pull/4918)) [@gforsyth](https://github.com/gforsyth)
- Use `rapids-pip-retry` in CI jobs that might need retries ([#4913](https://github.com/rapidsai/cugraph/pull/4913)) [@bdice](https://github.com/bdice)
- Use new rapids-logger library ([#4911](https://github.com/rapidsai/cugraph/pull/4911)) [@vyasr](https://github.com/vyasr)
- Forward-merge branch-25.02 into branch-25.04 ([#4907](https://github.com/rapidsai/cugraph/pull/4907)) [@nv-rliu](https://github.com/nv-rliu)
- Migrate to NVKS for amd64 CI runners ([#4905](https://github.com/rapidsai/cugraph/pull/4905)) [@bdice](https://github.com/bdice)
- Do not rely on `thrust::null_type` ([#4904](https://github.com/rapidsai/cugraph/pull/4904)) [@miscco](https://github.com/miscco)
- Add `verify-codeowners` hook ([#4900](https://github.com/rapidsai/cugraph/pull/4900)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)

# cugraph 25.02.00 (13 Feb 2025)

## 🚨 Breaking Changes

- Update MG negative sampling to return random samples distributed as specified ([#4885](https://github.com/rapidsai/cugraph/pull/4885)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove unnecessary CUDA utilities ([#4855](https://github.com/rapidsai/cugraph/pull/4855)) [@bdice](https://github.com/bdice)
- Add support to create temporal graphs ([#4819](https://github.com/rapidsai/cugraph/pull/4819)) [@ChuckHastings](https://github.com/ChuckHastings)
- [FEA] Heterogeneous Distributed Sampling ([#4795](https://github.com/rapidsai/cugraph/pull/4795)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add `amazon0302.txt.gz` Benchmarking Dataset to Datasets API ([#4790](https://github.com/rapidsai/cugraph/pull/4790)) [@nv-rliu](https://github.com/nv-rliu)

## 🐛 Bug Fixes

- [BUG] Output Edge Labels in the Distributed Sampler ([#4898](https://github.com/rapidsai/cugraph/pull/4898)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Temporarily skip CUDA 11 wheel CI ([#4876](https://github.com/rapidsai/cugraph/pull/4876)) [@bdice](https://github.com/bdice)
- Fix &quot;cudaErrorInvalidDevice: invalid device ordinal&quot; in debug  runs ([#4875](https://github.com/rapidsai/cugraph/pull/4875)) [@seunghwak](https://github.com/seunghwak)
- pylibcugraph: declare cupy and numpy hard dependencies ([#4854](https://github.com/rapidsai/cugraph/pull/4854)) [@jameslamb](https://github.com/jameslamb)
- Remove thrust::get&lt;0&gt;() calls on a scalar variable. ([#4851](https://github.com/rapidsai/cugraph/pull/4851)) [@seunghwak](https://github.com/seunghwak)
- Address Leiden numbering issue ([#4845](https://github.com/rapidsai/cugraph/pull/4845)) [@jnke2016](https://github.com/jnke2016)
- Add cuda-python dependency ([#4829](https://github.com/rapidsai/cugraph/pull/4829)) [@bdice](https://github.com/bdice)
- Fix bug in MG Neighborhood sampling ([#4827](https://github.com/rapidsai/cugraph/pull/4827)) [@jnke2016](https://github.com/jnke2016)
- [BUG] Skip WholeGraph Tests if GPU PyTorch Unavailable ([#4820](https://github.com/rapidsai/cugraph/pull/4820)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Bug fix in packed bool compare &amp; swap ([#4814](https://github.com/rapidsai/cugraph/pull/4814)) [@seunghwak](https://github.com/seunghwak)

## 📖 Documentation

- Fixed links that pointed to old docs/source and removed perf page ([#4903](https://github.com/rapidsai/cugraph/pull/4903)) [@acostadon](https://github.com/acostadon)
- Added more doxygen groups and fixed some existing ones ([#4870](https://github.com/rapidsai/cugraph/pull/4870)) [@acostadon](https://github.com/acostadon)
- added doxygen instrumentation to various cpp include files to use in doxygen ([#4864](https://github.com/rapidsai/cugraph/pull/4864)) [@acostadon](https://github.com/acostadon)
- Adds the refactored Repository information ([#4860](https://github.com/rapidsai/cugraph/pull/4860)) [@acostadon](https://github.com/acostadon)
- added doxygen groups so docs can clean up the API ([#4857](https://github.com/rapidsai/cugraph/pull/4857)) [@acostadon](https://github.com/acostadon)
- removes docs and fixed build_docs.sh to only build xml for doxygen ([#4837](https://github.com/rapidsai/cugraph/pull/4837)) [@acostadon](https://github.com/acostadon)
- Changed ci build_docs to just upload the xml so the cugraph-docs can create the docs ([#4662](https://github.com/rapidsai/cugraph/pull/4662)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Support C API Arbitrary Renumbering in PLC ([#4895](https://github.com/rapidsai/cugraph/pull/4895)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Remove upper bounds on cuda-python to allow 12.6.2 and 11.8.5 ([#4798](https://github.com/rapidsai/cugraph/pull/4798)) [@bdice](https://github.com/bdice)
- [FEA] Heterogeneous Distributed Sampling ([#4795](https://github.com/rapidsai/cugraph/pull/4795)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add `amazon0302.txt.gz` Benchmarking Dataset to Datasets API ([#4790](https://github.com/rapidsai/cugraph/pull/4790)) [@nv-rliu](https://github.com/nv-rliu)

## 🛠️ Improvements

- Revert CUDA 12.8 shared workflow branch changes ([#4906](https://github.com/rapidsai/cugraph/pull/4906)) [@vyasr](https://github.com/vyasr)
- Build and test with CUDA 12.8.0 ([#4896](https://github.com/rapidsai/cugraph/pull/4896)) [@bdice](https://github.com/bdice)
- remove ucx-proc dependency ([#4894](https://github.com/rapidsai/cugraph/pull/4894)) [@jameslamb](https://github.com/jameslamb)
- Replace all uses of `thrust::optional` with `cuda::std::optional` ([#4891](https://github.com/rapidsai/cugraph/pull/4891)) [@miscco](https://github.com/miscco)
- update pip devcontainers to UCX 1.18 ([#4890](https://github.com/rapidsai/cugraph/pull/4890)) [@jameslamb](https://github.com/jameslamb)
- Fix issues when building with upcoming cccl ([#4888](https://github.com/rapidsai/cugraph/pull/4888)) [@miscco](https://github.com/miscco)
- Update MG negative sampling to return random samples distributed as specified ([#4885](https://github.com/rapidsai/cugraph/pull/4885)) [@ChuckHastings](https://github.com/ChuckHastings)
- Revert &quot;Temporarily skip CUDA 11 wheel CI&quot; ([#4879](https://github.com/rapidsai/cugraph/pull/4879)) [@bdice](https://github.com/bdice)
- Add upper bound to prevent usage of numba 0.61.0 ([#4878](https://github.com/rapidsai/cugraph/pull/4878)) [@galipremsagar](https://github.com/galipremsagar)
- use wildcards in auditwheel exclusions ([#4877](https://github.com/rapidsai/cugraph/pull/4877)) [@jameslamb](https://github.com/jameslamb)
- Replace thrust::min/max with cuda::std::min/max ([#4871](https://github.com/rapidsai/cugraph/pull/4871)) [@seunghwak](https://github.com/seunghwak)
- Removes unused benchmark infra: rapids-pytest-benchmark and asvdb ([#4865](https://github.com/rapidsai/cugraph/pull/4865)) [@rlratzel](https://github.com/rlratzel)
- Switch to `pynvml_utils.smi` for PyNVML 12 ([#4863](https://github.com/rapidsai/cugraph/pull/4863)) [@jakirkham](https://github.com/jakirkham)
- cugraph: declare pylibraft dependency for wheels ([#4862](https://github.com/rapidsai/cugraph/pull/4862)) [@jameslamb](https://github.com/jameslamb)
- Use GCC 13 in CUDA 12 conda builds. ([#4861](https://github.com/rapidsai/cugraph/pull/4861)) [@bdice](https://github.com/bdice)
- Renumber with global renumber map too big for GPU ([#4856](https://github.com/rapidsai/cugraph/pull/4856)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove unnecessary CUDA utilities ([#4855](https://github.com/rapidsai/cugraph/pull/4855)) [@bdice](https://github.com/bdice)
- Support raft&#39;s logger targets ([#4848](https://github.com/rapidsai/cugraph/pull/4848)) [@vyasr](https://github.com/vyasr)
- move wheel installs into per-project test scripts, other packaging changes ([#4847](https://github.com/rapidsai/cugraph/pull/4847)) [@jameslamb](https://github.com/jameslamb)
- Get breathe from conda ([#4842](https://github.com/rapidsai/cugraph/pull/4842)) [@vyasr](https://github.com/vyasr)
- Update API for node2vec and biased random walks ([#4841](https://github.com/rapidsai/cugraph/pull/4841)) [@jnke2016](https://github.com/jnke2016)
- Check if nightlies have succeeded recently enough ([#4840](https://github.com/rapidsai/cugraph/pull/4840)) [@vyasr](https://github.com/vyasr)
- Remove sphinx pinning ([#4839](https://github.com/rapidsai/cugraph/pull/4839)) [@vyasr](https://github.com/vyasr)
- Adds utility scripts and initial docs for managing multi-GPU Dask clusters for cuGraph ([#4838](https://github.com/rapidsai/cugraph/pull/4838)) [@rlratzel](https://github.com/rlratzel)
- heterogeneous sampling primitive ([#4836](https://github.com/rapidsai/cugraph/pull/4836)) [@seunghwak](https://github.com/seunghwak)
- Update for raft logger changes ([#4835](https://github.com/rapidsai/cugraph/pull/4835)) [@vyasr](https://github.com/vyasr)
- update telemetry actions to fluent-bit friendly style ([#4834](https://github.com/rapidsai/cugraph/pull/4834)) [@msarahan](https://github.com/msarahan)
- Use cuda-python bindings for getting device properties. ([#4830](https://github.com/rapidsai/cugraph/pull/4830)) [@bdice](https://github.com/bdice)
- Update version references in workflow ([#4824](https://github.com/rapidsai/cugraph/pull/4824)) [@AyodeAwe](https://github.com/AyodeAwe)
- Add support to create temporal graphs ([#4819](https://github.com/rapidsai/cugraph/pull/4819)) [@ChuckHastings](https://github.com/ChuckHastings)
- gate telemetry dispatch calls on TELEMETRY_ENABLED env var ([#4816](https://github.com/rapidsai/cugraph/pull/4816)) [@msarahan](https://github.com/msarahan)
- Update cuda-python lower bounds to 12.6.2 / 11.8.5 ([#4813](https://github.com/rapidsai/cugraph/pull/4813)) [@bdice](https://github.com/bdice)
- remove &#39;wget&#39; conda dependency, re-organize dependencies.yaml ([#4805](https://github.com/rapidsai/cugraph/pull/4805)) [@jameslamb](https://github.com/jameslamb)
- introduce libcugraph wheels ([#4804](https://github.com/rapidsai/cugraph/pull/4804)) [@jameslamb](https://github.com/jameslamb)
- PR CI: make cugraph builds depend on pylibcugraph builds ([#4801](https://github.com/rapidsai/cugraph/pull/4801)) [@jameslamb](https://github.com/jameslamb)
- Adapt to rmm logger changes ([#4794](https://github.com/rapidsai/cugraph/pull/4794)) [@vyasr](https://github.com/vyasr)
- pip devcontainers: use UCX 1.17, prefer system installation ([#4792](https://github.com/rapidsai/cugraph/pull/4792)) [@jameslamb](https://github.com/jameslamb)
- Require approval to run CI on draft PRs ([#4789](https://github.com/rapidsai/cugraph/pull/4789)) [@bdice](https://github.com/bdice)
- Forward-merge branch-24.12 to branch-25.02 ([#4785](https://github.com/rapidsai/cugraph/pull/4785)) [@bdice](https://github.com/bdice)
- remove all remaining uses of cugraph-ops ([#4784](https://github.com/rapidsai/cugraph/pull/4784)) [@jameslamb](https://github.com/jameslamb)
- Forward-merge branch-24.12 to branch-25.02 ([#4780](https://github.com/rapidsai/cugraph/pull/4780)) [@bdice](https://github.com/bdice)
- Avoid private mask cudf API in favor of Column.as_mask ([#4758](https://github.com/rapidsai/cugraph/pull/4758)) [@mroeschke](https://github.com/mroeschke)
- Add breaking change workflow trigger ([#4746](https://github.com/rapidsai/cugraph/pull/4746)) [@AyodeAwe](https://github.com/AyodeAwe)
- Optimize K-Truss ([#4742](https://github.com/rapidsai/cugraph/pull/4742)) [@jnke2016](https://github.com/jnke2016)

# cugraph 24.12.00 (11 Dec 2024)

## 🚨 Breaking Changes

- Fix SSL Error ([#4825](https://github.com/rapidsai/cugraph/pull/4825)) [@nv-rliu](https://github.com/nv-rliu)
- [BUG] Set Max PyTorch Version, Skip 11.4 Tests Using WholeGraph ([#4808](https://github.com/rapidsai/cugraph/pull/4808)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Remove GNN Packages ([#4765](https://github.com/rapidsai/cugraph/pull/4765)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- remove cugraph-dgl and cugraph-pyg building/testing/publishing ([#4752](https://github.com/rapidsai/cugraph/pull/4752)) [@jameslamb](https://github.com/jameslamb)
- Remove `nx-cugraph` build/test/publish from cugraph ([#4748](https://github.com/rapidsai/cugraph/pull/4748)) [@nv-rliu](https://github.com/nv-rliu)
- Remove CMake/C++ references to cugraph-ops ([#4744](https://github.com/rapidsai/cugraph/pull/4744)) [@ChuckHastings](https://github.com/ChuckHastings)
- Delete the deprecated data_type_id_t enum ([#4737](https://github.com/rapidsai/cugraph/pull/4737)) [@ChuckHastings](https://github.com/ChuckHastings)
- Don&#39;t compile int32_t/int64_t vertex_t/edge_t combinations ([#4720](https://github.com/rapidsai/cugraph/pull/4720)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove deprecated C API functions for graph creation/graph free ([#4718](https://github.com/rapidsai/cugraph/pull/4718)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🐛 Bug Fixes

- Fix SSL Error ([#4825](https://github.com/rapidsai/cugraph/pull/4825)) [@nv-rliu](https://github.com/nv-rliu)
- [BUG] Set Max PyTorch Version, Skip 11.4 Tests Using WholeGraph ([#4808](https://github.com/rapidsai/cugraph/pull/4808)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix CCCL 2.7.0-rc2 compile issue by removing reference from values. ([#4799](https://github.com/rapidsai/cugraph/pull/4799)) [@bdice](https://github.com/bdice)
- Re-enable balanced edge cut test ([#4781](https://github.com/rapidsai/cugraph/pull/4781)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix debug build failure ([#4774](https://github.com/rapidsai/cugraph/pull/4774)) [@seunghwak](https://github.com/seunghwak)
- Add sphinx-lint pre-commit and some docs fixes ([#4771](https://github.com/rapidsai/cugraph/pull/4771)) [@eriknw](https://github.com/eriknw)
- Fix improper initialization of degree_type ([#4755](https://github.com/rapidsai/cugraph/pull/4755)) [@ChuckHastings](https://github.com/ChuckHastings)
- Put a ceiling on cuda-python ([#4747](https://github.com/rapidsai/cugraph/pull/4747)) [@bdice](https://github.com/bdice)
- Fix MG similarity issues ([#4741](https://github.com/rapidsai/cugraph/pull/4741)) [@ChuckHastings](https://github.com/ChuckHastings)
- Address Leiden clustering generating too many clusters ([#4730](https://github.com/rapidsai/cugraph/pull/4730)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add support for storing results for all k-values ([#4728](https://github.com/rapidsai/cugraph/pull/4728)) [@nv-rliu](https://github.com/nv-rliu)
- Remove `--collect-only` Option Left by Accident ([#4727](https://github.com/rapidsai/cugraph/pull/4727)) [@nv-rliu](https://github.com/nv-rliu)
- Update nx-cugraph to NetworkX 3.4 ([#4717](https://github.com/rapidsai/cugraph/pull/4717)) [@eriknw](https://github.com/eriknw)
- Symmetrize edgelist when creating a CSR graph ([#4716](https://github.com/rapidsai/cugraph/pull/4716)) [@jnke2016](https://github.com/jnke2016)

## 📖 Documentation

- nx-cugraph: add `bipartite_betweenness_centrality` to supported algorithms ([#4778](https://github.com/rapidsai/cugraph/pull/4778)) [@eriknw](https://github.com/eriknw)
- Notebook to run Centrality against PatentsView data for Medium Blog ([#4769](https://github.com/rapidsai/cugraph/pull/4769)) [@acostadon](https://github.com/acostadon)
- Drop support for NetworkX 3.0 and 3.1 for nx-cugraph ([#4766](https://github.com/rapidsai/cugraph/pull/4766)) [@eriknw](https://github.com/eriknw)
- Update nx-cugraph Docs URLs ([#4761](https://github.com/rapidsai/cugraph/pull/4761)) [@nv-rliu](https://github.com/nv-rliu)
- Update `nx-cugraph` README with New Env Variable ([#4705](https://github.com/rapidsai/cugraph/pull/4705)) [@nv-rliu](https://github.com/nv-rliu)

## 🚀 New Features

- [FEA] Support Edge ID Lookup in PyLibcuGraph ([#4687](https://github.com/rapidsai/cugraph/pull/4687)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🛠️ Improvements

- Increase max_iterations in MG HITS TEST ([#4783](https://github.com/rapidsai/cugraph/pull/4783)) [@seunghwak](https://github.com/seunghwak)
- Updates READMEs, updates `core_number` to properly ignore `degree_type`, minor cleanup ([#4776](https://github.com/rapidsai/cugraph/pull/4776)) [@rlratzel](https://github.com/rlratzel)
- Remove edge renumber map from the homogeneous sampling API ([#4775](https://github.com/rapidsai/cugraph/pull/4775)) [@jnke2016](https://github.com/jnke2016)
- Remove GNN Packages ([#4765](https://github.com/rapidsai/cugraph/pull/4765)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Remove cugraph-equivariance ([#4762](https://github.com/rapidsai/cugraph/pull/4762)) [@BradReesWork](https://github.com/BradReesWork)
- deprecate NetworkX Graph as input ([#4759](https://github.com/rapidsai/cugraph/pull/4759)) [@BradReesWork](https://github.com/BradReesWork)
- Remove `nx-cugraph` from this repo ([#4756](https://github.com/rapidsai/cugraph/pull/4756)) [@eriknw](https://github.com/eriknw)
- enforce wheel size limits, README formatting in CI ([#4754](https://github.com/rapidsai/cugraph/pull/4754)) [@jameslamb](https://github.com/jameslamb)
- remove cugraph-dgl and cugraph-pyg building/testing/publishing ([#4752](https://github.com/rapidsai/cugraph/pull/4752)) [@jameslamb](https://github.com/jameslamb)
- Primitives &amp; BFS performance improvements ([#4751](https://github.com/rapidsai/cugraph/pull/4751)) [@seunghwak](https://github.com/seunghwak)
- extract the edgelist from the graph ([#4750](https://github.com/rapidsai/cugraph/pull/4750)) [@jnke2016](https://github.com/jnke2016)
- Remove `nx-cugraph` build/test/publish from cugraph ([#4748](https://github.com/rapidsai/cugraph/pull/4748)) [@nv-rliu](https://github.com/nv-rliu)
- Remove CMake/C++ references to cugraph-ops ([#4744](https://github.com/rapidsai/cugraph/pull/4744)) [@ChuckHastings](https://github.com/ChuckHastings)
- add telemetry ([#4740](https://github.com/rapidsai/cugraph/pull/4740)) [@msarahan](https://github.com/msarahan)
- Delete the deprecated data_type_id_t enum ([#4737](https://github.com/rapidsai/cugraph/pull/4737)) [@ChuckHastings](https://github.com/ChuckHastings)
- Updates README with new dataset, removes mention of script no longer used ([#4736](https://github.com/rapidsai/cugraph/pull/4736)) [@rlratzel](https://github.com/rlratzel)
- devcontainer: replace `VAULT_HOST` with `AWS_ROLE_ARN` ([#4732](https://github.com/rapidsai/cugraph/pull/4732)) [@jjacobelli](https://github.com/jjacobelli)
- Adds new dataset for benchmarking in the 100k node 1M edge range, adds additional k-values for BC benchmarks ([#4726](https://github.com/rapidsai/cugraph/pull/4726)) [@rlratzel](https://github.com/rlratzel)
- re-run all CI when files in .github/workflows change ([#4723](https://github.com/rapidsai/cugraph/pull/4723)) [@jameslamb](https://github.com/jameslamb)
- Don&#39;t compile int32_t/int64_t vertex_t/edge_t combinations ([#4720](https://github.com/rapidsai/cugraph/pull/4720)) [@ChuckHastings](https://github.com/ChuckHastings)
- print sccache stats in builds ([#4719](https://github.com/rapidsai/cugraph/pull/4719)) [@jameslamb](https://github.com/jameslamb)
- Remove deprecated C API functions for graph creation/graph free ([#4718](https://github.com/rapidsai/cugraph/pull/4718)) [@ChuckHastings](https://github.com/ChuckHastings)
- Clean up the use of cuco hash functions ([#4707](https://github.com/rapidsai/cugraph/pull/4707)) [@PointKernel](https://github.com/PointKernel)
- Relax PyTorch upper bound (allowing 2.4) ([#4703](https://github.com/rapidsai/cugraph/pull/4703)) [@jakirkham](https://github.com/jakirkham)
- combine pip install calls in wheel-testing scripts ([#4701](https://github.com/rapidsai/cugraph/pull/4701)) [@jameslamb](https://github.com/jameslamb)
- Merge branch-24.10 into branch-24.12 ([#4697](https://github.com/rapidsai/cugraph/pull/4697)) [@jameslamb](https://github.com/jameslamb)
- Merge branch-24.10 into branch-24.12 ([#4682](https://github.com/rapidsai/cugraph/pull/4682)) [@jameslamb](https://github.com/jameslamb)
- Update all rmm imports to use pylibrmm/librmm ([#4671](https://github.com/rapidsai/cugraph/pull/4671)) [@Matt711](https://github.com/Matt711)
- Prune workflows based on changed files ([#4634](https://github.com/rapidsai/cugraph/pull/4634)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- support heterogenous fanout type ([#4608](https://github.com/rapidsai/cugraph/pull/4608)) [@jnke2016](https://github.com/jnke2016)

# cugraph 24.10.00 (9 Oct 2024)

## 🚨 Breaking Changes

- Add Additional Check for `NetworkX` Release Candidate Versions ([#4613](https://github.com/rapidsai/cugraph/pull/4613)) [@nv-rliu](https://github.com/nv-rliu)
- Updates to `cugraph.hypergraph` (Duplicate Col Labels Bug) ([#4610](https://github.com/rapidsai/cugraph/pull/4610)) [@nv-rliu](https://github.com/nv-rliu)
- Heterogeneous renumbering implementation ([#4602](https://github.com/rapidsai/cugraph/pull/4602)) [@seunghwak](https://github.com/seunghwak)
- [FEA] DGL Examples ([#4583](https://github.com/rapidsai/cugraph/pull/4583)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🐛 Bug Fixes

- Updates docs to describe nx-cugraph based on latest updates for 24.10 ([#4694](https://github.com/rapidsai/cugraph/pull/4694)) [@nv-rliu](https://github.com/nv-rliu)
- Constrain versions of PyTorch and CI artifacts in CI Runs, upgrade to dgl 2.4 ([#4690](https://github.com/rapidsai/cugraph/pull/4690)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Drops duplicate edges in non-MultiGraph PLC `SGGraph` instances ([#4658](https://github.com/rapidsai/cugraph/pull/4658)) [@rlratzel](https://github.com/rlratzel)
- Install mg test executables ([#4656](https://github.com/rapidsai/cugraph/pull/4656)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Fix build strings in nx-cugraph ([#4639](https://github.com/rapidsai/cugraph/pull/4639)) [@bdice](https://github.com/bdice)
- Set CUDA_STATIC_MATH_LIBRARIES in Python builds ([#4612](https://github.com/rapidsai/cugraph/pull/4612)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Updates to `cugraph.hypergraph` (Duplicate Col Labels Bug) ([#4610](https://github.com/rapidsai/cugraph/pull/4610)) [@nv-rliu](https://github.com/nv-rliu)
- Biased sampling primitive bug fix ([#4607](https://github.com/rapidsai/cugraph/pull/4607)) [@seunghwak](https://github.com/seunghwak)
- Fix `test_property_graph_mg` Usage of Util Function ([#4600](https://github.com/rapidsai/cugraph/pull/4600)) [@nv-rliu](https://github.com/nv-rliu)
- Re-configure benchmarking devices &amp; add markers to `bench_cugraph_uniform_neighbor_sample` ([#4561](https://github.com/rapidsai/cugraph/pull/4561)) [@nv-rliu](https://github.com/nv-rliu)

## 📖 Documentation

- Implementing some of the VDR feedback ([#4674](https://github.com/rapidsai/cugraph/pull/4674)) [@acostadon](https://github.com/acostadon)
- Add `nx-cugraph` Docs Pages ([#4669](https://github.com/rapidsai/cugraph/pull/4669)) [@nv-rliu](https://github.com/nv-rliu)
- Recommending `miniforge` for conda install ([#4650](https://github.com/rapidsai/cugraph/pull/4650)) [@mmccarty](https://github.com/mmccarty)

## 🚀 New Features

- Add `nx-cugraph` introduction notebook to repo ([#4677](https://github.com/rapidsai/cugraph/pull/4677)) [@nv-rliu](https://github.com/nv-rliu)
- Support Negative Sampling in pylibcugraph and cuGraph-PyG ([#4660](https://github.com/rapidsai/cugraph/pull/4660)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Heterogeneous renumbering implementation ([#4602](https://github.com/rapidsai/cugraph/pull/4602)) [@seunghwak](https://github.com/seunghwak)
- [FEA] Biased Sampling in cuGraph-DGL ([#4595](https://github.com/rapidsai/cugraph/pull/4595)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [FEA] Biased Sampling in cuGraph-PyG ([#4586](https://github.com/rapidsai/cugraph/pull/4586)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [FEA] DGL Examples ([#4583](https://github.com/rapidsai/cugraph/pull/4583)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🛠️ Improvements

- `nx-cugraph`: add `NX_CUGRAPH_AUTOCONFIG=True` env var to enable full zero-code change ([#4685](https://github.com/rapidsai/cugraph/pull/4685)) [@eriknw](https://github.com/eriknw)
- Fix `cit-patents` Dataset for `nx-cugraph` Benchmark ([#4666](https://github.com/rapidsai/cugraph/pull/4666)) [@nv-rliu](https://github.com/nv-rliu)
- Update update-version.sh to use packaging lib ([#4664](https://github.com/rapidsai/cugraph/pull/4664)) [@AyodeAwe](https://github.com/AyodeAwe)
- Swtch traceback to `--native` in `cugraph` ([#4663](https://github.com/rapidsai/cugraph/pull/4663)) [@galipremsagar](https://github.com/galipremsagar)
- bump NCCL floor to 2.18.1.1, include nccl.h where it&#39;s needed ([#4661](https://github.com/rapidsai/cugraph/pull/4661)) [@jameslamb](https://github.com/jameslamb)
- Use CI workflow branch &#39;branch-24.10&#39; again ([#4654](https://github.com/rapidsai/cugraph/pull/4654)) [@jameslamb](https://github.com/jameslamb)
- Update flake8 to 7.1.1. ([#4652](https://github.com/rapidsai/cugraph/pull/4652)) [@bdice](https://github.com/bdice)
- reduce pip verbosity in wheel builds ([#4651](https://github.com/rapidsai/cugraph/pull/4651)) [@jameslamb](https://github.com/jameslamb)
- Refactor the python function symmetrizing the edgelist ([#4649](https://github.com/rapidsai/cugraph/pull/4649)) [@jnke2016](https://github.com/jnke2016)
- Add `--cpu-only` or `--gpu-only` Arguments to `nx-cugraph` Benchmark ([#4648](https://github.com/rapidsai/cugraph/pull/4648)) [@nv-rliu](https://github.com/nv-rliu)
- Add support for Python 3.12 ([#4647](https://github.com/rapidsai/cugraph/pull/4647)) [@jameslamb](https://github.com/jameslamb)
- Biased Random Walks and Node2Vec implementation ([#4645](https://github.com/rapidsai/cugraph/pull/4645)) [@ChuckHastings](https://github.com/ChuckHastings)
- update a few more Python references to Python 3.10 ([#4637](https://github.com/rapidsai/cugraph/pull/4637)) [@jameslamb](https://github.com/jameslamb)
- Negative Sampling test needs whole GPU ([#4636](https://github.com/rapidsai/cugraph/pull/4636)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update rapidsai/pre-commit-hooks ([#4633](https://github.com/rapidsai/cugraph/pull/4633)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Update examples to build with latest changes to cugraph ([#4632](https://github.com/rapidsai/cugraph/pull/4632)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove Warnings and Timeout from `bench_cugraph_uniform_neighbor_sample.py` ([#4631](https://github.com/rapidsai/cugraph/pull/4631)) [@nv-rliu](https://github.com/nv-rliu)
- Update edge triangle count to call a non detail primitive ([#4630](https://github.com/rapidsai/cugraph/pull/4630)) [@jnke2016](https://github.com/jnke2016)
- nx-cugraph: Updates nxcg.Graph classes for API-compatibility with NetworkX Graph classes, needed for zero code change graph generators ([#4629](https://github.com/rapidsai/cugraph/pull/4629)) [@eriknw](https://github.com/eriknw)
- Drop Python 3.9 support ([#4625](https://github.com/rapidsai/cugraph/pull/4625)) [@jameslamb](https://github.com/jameslamb)
- Download fewer datasets for C/C++ unit tests ([#4624](https://github.com/rapidsai/cugraph/pull/4624)) [@ChuckHastings](https://github.com/ChuckHastings)
- Use CUDA math wheels ([#4621](https://github.com/rapidsai/cugraph/pull/4621)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Fix ListColumn constructor argument ([#4620](https://github.com/rapidsai/cugraph/pull/4620)) [@mroeschke](https://github.com/mroeschke)
- Use CategoricalColumn instead of build_categorical_column ([#4618](https://github.com/rapidsai/cugraph/pull/4618)) [@mroeschke](https://github.com/mroeschke)
- Add `nx-cugraph` Benchmarking Scripts ([#4616](https://github.com/rapidsai/cugraph/pull/4616)) [@nv-rliu](https://github.com/nv-rliu)
- Remove NumPy &lt;2 pin ([#4615](https://github.com/rapidsai/cugraph/pull/4615)) [@seberg](https://github.com/seberg)
- Add Additional Check for `NetworkX` Release Candidate Versions ([#4613](https://github.com/rapidsai/cugraph/pull/4613)) [@nv-rliu](https://github.com/nv-rliu)
- Remove a bunch of legacy code that&#39;s no longer used ([#4609](https://github.com/rapidsai/cugraph/pull/4609)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update pre-commit hooks ([#4605](https://github.com/rapidsai/cugraph/pull/4605)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Improve update-version.sh ([#4599](https://github.com/rapidsai/cugraph/pull/4599)) [@bdice](https://github.com/bdice)
- Use tool.scikit-build.cmake.version, set scikit-build-core minimum-version ([#4597](https://github.com/rapidsai/cugraph/pull/4597)) [@jameslamb](https://github.com/jameslamb)
- Migrate get_sampling_index function from cugraph-ops to cugraph ([#4594](https://github.com/rapidsai/cugraph/pull/4594)) [@ChuckHastings](https://github.com/ChuckHastings)
- Merge branch-24.08 into branch-24.10 ([#4565](https://github.com/rapidsai/cugraph/pull/4565)) [@jameslamb](https://github.com/jameslamb)
- Fix ucx-py version, use UCX 1.17.0 in pip devcontainers ([#4562](https://github.com/rapidsai/cugraph/pull/4562)) [@bdice](https://github.com/bdice)
- Use stream_allocator_adaptor constructor instead of factory. ([#4557](https://github.com/rapidsai/cugraph/pull/4557)) [@bdice](https://github.com/bdice)
- Add an Explanatory Error Message for uint Types ([#4556](https://github.com/rapidsai/cugraph/pull/4556)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Define and Implement C++ API for negative sampling ([#4523](https://github.com/rapidsai/cugraph/pull/4523)) [@ChuckHastings](https://github.com/ChuckHastings)

# cugraph 24.08.00 (7 Aug 2024)

## 🚨 Breaking Changes

- Use MNMG version of ECG in python layer instead, and remove legacy ECG and Louvain ([#4514](https://github.com/rapidsai/cugraph/pull/4514)) [@naimnv](https://github.com/naimnv)

## 🐛 Bug Fixes

- add setuptools to host requirements for conda packages that need it ([#4582](https://github.com/rapidsai/cugraph/pull/4582)) [@jameslamb](https://github.com/jameslamb)
- Add pylibcugraph dependency on pylibraft. ([#4570](https://github.com/rapidsai/cugraph/pull/4570)) [@bdice](https://github.com/bdice)
- Fix build error with NO_CUGRAPH_OPS ([#4563](https://github.com/rapidsai/cugraph/pull/4563)) [@seunghwak](https://github.com/seunghwak)
- [BUG] Fix Failing WholeGraph Tests ([#4560](https://github.com/rapidsai/cugraph/pull/4560)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Temporarily Disable Feature Store Tests with WholeGraph ([#4559](https://github.com/rapidsai/cugraph/pull/4559)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix MG `katz_centrality`: Check if DataFrame Arg is Not None ([#4555](https://github.com/rapidsai/cugraph/pull/4555)) [@nv-rliu](https://github.com/nv-rliu)
- nx-cugraph: fix `from_pandas_edgekey` given edgekey but not edgeattr ([#4550](https://github.com/rapidsai/cugraph/pull/4550)) [@eriknw](https://github.com/eriknw)
- Fix triangle count test bug ([#4549](https://github.com/rapidsai/cugraph/pull/4549)) [@jnke2016](https://github.com/jnke2016)
- [BUG] Use the Correct WG Communicator ([#4548](https://github.com/rapidsai/cugraph/pull/4548)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add Additional Check For SSSP Source Vertex &amp; Fix SSSP Benchmark ([#4541](https://github.com/rapidsai/cugraph/pull/4541)) [@nv-rliu](https://github.com/nv-rliu)
- Fix OOM Bug for Jaccard, Sorensen, and Overlap benchmarks ([#4524](https://github.com/rapidsai/cugraph/pull/4524)) [@nv-rliu](https://github.com/nv-rliu)
- Distribute start_list across ranks ([#4519](https://github.com/rapidsai/cugraph/pull/4519)) [@jnke2016](https://github.com/jnke2016)
- [FIX] Skip Distributed Sampler Tests if PyTorch with CUDA is not Available ([#4518](https://github.com/rapidsai/cugraph/pull/4518)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [BUG] Fix a hang issue in MG triangle counts (when invoked with a small number of vertices to update triangle counts) ([#4517](https://github.com/rapidsai/cugraph/pull/4517)) [@seunghwak](https://github.com/seunghwak)
- Update MG Benchmark List ([#4516](https://github.com/rapidsai/cugraph/pull/4516)) [@nv-rliu](https://github.com/nv-rliu)
- Fix TensorProductConv test and improve docs ([#4480](https://github.com/rapidsai/cugraph/pull/4480)) [@tingyu66](https://github.com/tingyu66)
- Test nx-cugraph package instead of editable install ([#4442](https://github.com/rapidsai/cugraph/pull/4442)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)

## 📖 Documentation

- DOC: typo in nx_transition.rst ([#4491](https://github.com/rapidsai/cugraph/pull/4491)) [@raybellwaves](https://github.com/raybellwaves)
- Doc cleanup for nx-cugraph: fixed typos, cleaned up various descriptions, renamed notebook to match naming convetion. ([#4478](https://github.com/rapidsai/cugraph/pull/4478)) [@rlratzel](https://github.com/rlratzel)
- [DOC] Minor Improvements to cuGraph-PyG Documentation ([#4460](https://github.com/rapidsai/cugraph/pull/4460)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🚀 New Features

- Use MNMG version of ECG in python layer instead, and remove legacy ECG and Louvain ([#4514](https://github.com/rapidsai/cugraph/pull/4514)) [@naimnv](https://github.com/naimnv)
- c_api and plc binding for lookup src dst using edge ids and type(s) ([#4494](https://github.com/rapidsai/cugraph/pull/4494)) [@naimnv](https://github.com/naimnv)
- Forward merge branch-24.06 into branch-24.08 ([#4489](https://github.com/rapidsai/cugraph/pull/4489)) [@nv-rliu](https://github.com/nv-rliu)
- [FEA] New Graph Interface and Loaders for Distributed Sampling in DGL ([#4486](https://github.com/rapidsai/cugraph/pull/4486)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- compute cosine similarity for vertex pairs ([#4482](https://github.com/rapidsai/cugraph/pull/4482)) [@naimnv](https://github.com/naimnv)
- Define heterogeneous renumbering API ([#4463](https://github.com/rapidsai/cugraph/pull/4463)) [@seunghwak](https://github.com/seunghwak)
- Lookup edge src dst using edge id and type ([#4449](https://github.com/rapidsai/cugraph/pull/4449)) [@naimnv](https://github.com/naimnv)
- Biased sampling ([#4443](https://github.com/rapidsai/cugraph/pull/4443)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- nx-cugraph: check networkx version ([#4571](https://github.com/rapidsai/cugraph/pull/4571)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: add `G.__networkx_cache__` to enable graph conversion caching ([#4567](https://github.com/rapidsai/cugraph/pull/4567)) [@eriknw](https://github.com/eriknw)
- split up CUDA-suffixed dependencies in dependencies.yaml ([#4552](https://github.com/rapidsai/cugraph/pull/4552)) [@jameslamb](https://github.com/jameslamb)
- Use workflow branch 24.08 again ([#4544](https://github.com/rapidsai/cugraph/pull/4544)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Support non p2p configuration when initializing the comms ([#4543](https://github.com/rapidsai/cugraph/pull/4543)) [@jnke2016](https://github.com/jnke2016)
- Fix Warning from `simpleDistributedGraph.py` ([#4540](https://github.com/rapidsai/cugraph/pull/4540)) [@nv-rliu](https://github.com/nv-rliu)
- Create a graph from the edge list in multiple chunks ([#4539](https://github.com/rapidsai/cugraph/pull/4539)) [@seunghwak](https://github.com/seunghwak)
- nx-cugraph: add dijkstra sssp functions ([#4538](https://github.com/rapidsai/cugraph/pull/4538)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: add `from_dict_of_lists` and `to_dict_of_lists` ([#4537](https://github.com/rapidsai/cugraph/pull/4537)) [@eriknw](https://github.com/eriknw)
- Ensure `get_test_data.sh` doesn&#39;t re-download datasets ([#4536](https://github.com/rapidsai/cugraph/pull/4536)) [@trxcllnt](https://github.com/trxcllnt)
- Define and Implement C API for biased sampling ([#4535](https://github.com/rapidsai/cugraph/pull/4535)) [@ChuckHastings](https://github.com/ChuckHastings)
- Build and test with CUDA 12.5.1 ([#4534](https://github.com/rapidsai/cugraph/pull/4534)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Refactor C++ unit tests to allow finer grained filtering ([#4533](https://github.com/rapidsai/cugraph/pull/4533)) [@ChuckHastings](https://github.com/ChuckHastings)
- [IMP] Set the Default WG Memory Type to &#39;distributed&#39; for the MNMG PyG Example ([#4532](https://github.com/rapidsai/cugraph/pull/4532)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- nx-cugraph: add `relabel_nodes` and `convert_node_labels_to_integers` ([#4531](https://github.com/rapidsai/cugraph/pull/4531)) [@eriknw](https://github.com/eriknw)
- Add `-cuXX` suffixed versions of cugraph-service-client dependency to pyproject.toml&#39;s project.dependencies list ([#4530](https://github.com/rapidsai/cugraph/pull/4530)) [@trxcllnt](https://github.com/trxcllnt)
- Further optimize `from_pandas_edgelist` with cudf ([#4528](https://github.com/rapidsai/cugraph/pull/4528)) [@eriknw](https://github.com/eriknw)
- Performance optimize BFS (including direction optimizing BFS implementation, mainly for single-GPU) ([#4527](https://github.com/rapidsai/cugraph/pull/4527)) [@seunghwak](https://github.com/seunghwak)
- Add CUDA_STATIC_MATH_LIBRARIES ([#4526](https://github.com/rapidsai/cugraph/pull/4526)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Better handle cudf.pandas in `from_pandas_edgelist` ([#4525](https://github.com/rapidsai/cugraph/pull/4525)) [@eriknw](https://github.com/eriknw)
- Skip the benchmark ctests within CI ([#4522](https://github.com/rapidsai/cugraph/pull/4522)) [@ChuckHastings](https://github.com/ChuckHastings)
- remove thriftpy2 ceiling ([#4521](https://github.com/rapidsai/cugraph/pull/4521)) [@jameslamb](https://github.com/jameslamb)
- Avoid --find-links in wheel jobs ([#4509](https://github.com/rapidsai/cugraph/pull/4509)) [@jameslamb](https://github.com/jameslamb)
- Refactor code base to reduce memory requirement for building libcugraph ([#4506](https://github.com/rapidsai/cugraph/pull/4506)) [@naimnv](https://github.com/naimnv)
- Tweak rmm configuration for C++ unit tests ([#4503](https://github.com/rapidsai/cugraph/pull/4503)) [@ChuckHastings](https://github.com/ChuckHastings)
- Expose new all-pairs Similarity algorithms ([#4502](https://github.com/rapidsai/cugraph/pull/4502)) [@jnke2016](https://github.com/jnke2016)
- remove openmpi ceiling ([#4496](https://github.com/rapidsai/cugraph/pull/4496)) [@jameslamb](https://github.com/jameslamb)
- Cut peak memory footprint in per_v_transform_reduce_dst_key_aggregated_outgoing_e ([#4484](https://github.com/rapidsai/cugraph/pull/4484)) [@seunghwak](https://github.com/seunghwak)
- Skip MG `dgl_uniform_sampler` test in nightlies ([#4479](https://github.com/rapidsai/cugraph/pull/4479)) [@nv-rliu](https://github.com/nv-rliu)
- Remove text builds of documentation ([#4468](https://github.com/rapidsai/cugraph/pull/4468)) [@vyasr](https://github.com/vyasr)
- [IMP] Limit the Test Data Size when Running CI in `gcn_dist_sg.py` ([#4461](https://github.com/rapidsai/cugraph/pull/4461)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Forward Merge branch-24.06 into branch-24.08 ([#4454](https://github.com/rapidsai/cugraph/pull/4454)) [@nv-rliu](https://github.com/nv-rliu)
- Properly clean up python directories ([#4453](https://github.com/rapidsai/cugraph/pull/4453)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fixes for On-Going MG Test Failures ([#4450](https://github.com/rapidsai/cugraph/pull/4450)) [@nv-rliu](https://github.com/nv-rliu)
- remove unnecessary &#39;setuptools&#39; and &#39;wheel&#39; dependencies ([#4448](https://github.com/rapidsai/cugraph/pull/4448)) [@jameslamb](https://github.com/jameslamb)
- MG Implementation K-Truss ([#4438](https://github.com/rapidsai/cugraph/pull/4438)) [@jnke2016](https://github.com/jnke2016)
- Overhaul ops-codeowners ([#4409](https://github.com/rapidsai/cugraph/pull/4409)) [@raydouglass](https://github.com/raydouglass)
- Use rapids-build-backend ([#4393](https://github.com/rapidsai/cugraph/pull/4393)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Optimize K-Truss ([#4375](https://github.com/rapidsai/cugraph/pull/4375)) [@jnke2016](https://github.com/jnke2016)

# cugraph 24.06.00 (5 Jun 2024)

## 🚨 Breaking Changes

- Call New `replicate_edgelist` Function ([#4441](https://github.com/rapidsai/cugraph/pull/4441)) [@nv-rliu](https://github.com/nv-rliu)
- Enable FutureWarnings and DeprecationWarnings as errors in cugraph ([#4415](https://github.com/rapidsai/cugraph/pull/4415)) [@mroeschke](https://github.com/mroeschke)
- Distributed Sampling in cuGraph-PyG ([#4384](https://github.com/rapidsai/cugraph/pull/4384)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Move edge triangle count to the stable API ([#4382](https://github.com/rapidsai/cugraph/pull/4382)) [@jnke2016](https://github.com/jnke2016)
- Address dask_cudf.read_csv chunksize deprecation ([#4379](https://github.com/rapidsai/cugraph/pull/4379)) [@mroeschke](https://github.com/mroeschke)
- Convert device_memory_resource* to device_async_resource_ref ([#4365](https://github.com/rapidsai/cugraph/pull/4365)) [@harrism](https://github.com/harrism)
- Update cugraph-pyg models for PyG 2.5 ([#4335](https://github.com/rapidsai/cugraph/pull/4335)) [@tingyu66](https://github.com/tingyu66)

## 🐛 Bug Fixes

- Fix bug in kv_store_t&#39;s insertion methods ([#4444](https://github.com/rapidsai/cugraph/pull/4444)) [@naimnv](https://github.com/naimnv)
- Fix a bug in kv_store_t implementation ([#4434](https://github.com/rapidsai/cugraph/pull/4434)) [@naimnv](https://github.com/naimnv)
- [FIX] Remove Unintentional Expensive Check from SG Uniform Neighbor Sample ([#4421](https://github.com/rapidsai/cugraph/pull/4421)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- BFS fix for exec_policy ([#4417](https://github.com/rapidsai/cugraph/pull/4417)) [@ChuckHastings](https://github.com/ChuckHastings)
- Skip/adjust doctests for deprecations ([#4380](https://github.com/rapidsai/cugraph/pull/4380)) [@mroeschke](https://github.com/mroeschke)
- Address dask_cudf.read_csv chunksize deprecation ([#4379](https://github.com/rapidsai/cugraph/pull/4379)) [@mroeschke](https://github.com/mroeschke)
- Fix bad Leiden result ([#4376](https://github.com/rapidsai/cugraph/pull/4376)) [@ChuckHastings](https://github.com/ChuckHastings)
- Erdos-Renyi generator had bad logic in thrust calls ([#4362](https://github.com/rapidsai/cugraph/pull/4362)) [@ChuckHastings](https://github.com/ChuckHastings)
- Change mamba option --force to --yes ([#4357](https://github.com/rapidsai/cugraph/pull/4357)) [@naimnv](https://github.com/naimnv)
- Fix false C++ HITS test failure on H100 ([#4352](https://github.com/rapidsai/cugraph/pull/4352)) [@seunghwak](https://github.com/seunghwak)
- Bug fix in cugraph::detail::extract_transform_v_froniter_e ([#4320](https://github.com/rapidsai/cugraph/pull/4320)) [@seunghwak](https://github.com/seunghwak)
- Refactor CMakeLists.txt to better express usage requirements ([#4309](https://github.com/rapidsai/cugraph/pull/4309)) [@robertmaynard](https://github.com/robertmaynard)
- [BUG] Always Persist Dask DataFrames in cuGraph-DGL Graph Storage ([#4296](https://github.com/rapidsai/cugraph/pull/4296)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix Bug in MG `ego_graph` ([#4262](https://github.com/rapidsai/cugraph/pull/4262)) [@nv-rliu](https://github.com/nv-rliu)
- [FIX] Remove Unnecessary CUDA Check Causing Deprecation Warning ([#4239](https://github.com/rapidsai/cugraph/pull/4239)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 📖 Documentation

- Fixed links and added c++ docs per issue 4431 ([#4435](https://github.com/rapidsai/cugraph/pull/4435)) [@acostadon](https://github.com/acostadon)
- first copy of general cugraph tutorial. ([#4396](https://github.com/rapidsai/cugraph/pull/4396)) [@acostadon](https://github.com/acostadon)
- adding notebook to demo nx_cugraph ([#4366](https://github.com/rapidsai/cugraph/pull/4366)) [@acostadon](https://github.com/acostadon)
- Update operators.rst ([#4339](https://github.com/rapidsai/cugraph/pull/4339)) [@raybellwaves](https://github.com/raybellwaves)
- Removed obsolete methods from rst file ([#4331](https://github.com/rapidsai/cugraph/pull/4331)) [@acostadon](https://github.com/acostadon)
- Update DGL_support.md ([#4327](https://github.com/rapidsai/cugraph/pull/4327)) [@raybellwaves](https://github.com/raybellwaves)
- test sphinx mapping to networkx ([#4323](https://github.com/rapidsai/cugraph/pull/4323)) [@raybellwaves](https://github.com/raybellwaves)
- Updates the nx-cugraph README.md with the latest upstream URLs ([#4321](https://github.com/rapidsai/cugraph/pull/4321)) [@rlratzel](https://github.com/rlratzel)
- Fix Table for Synthetic Data notebook ([#4311](https://github.com/rapidsai/cugraph/pull/4311)) [@nv-rliu](https://github.com/nv-rliu)
- Fix Docstring for `from_dask_cudf_edgelist` ([#4310](https://github.com/rapidsai/cugraph/pull/4310)) [@nv-rliu](https://github.com/nv-rliu)
- fix PyPI URL in docs ([#4282](https://github.com/rapidsai/cugraph/pull/4282)) [@jameslamb](https://github.com/jameslamb)
- DOC: doc-update-link-for-cugraphops ([#4279](https://github.com/rapidsai/cugraph/pull/4279)) [@raybellwaves](https://github.com/raybellwaves)
- Notebook fixes to formulas and outputs ([#4272](https://github.com/rapidsai/cugraph/pull/4272)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- [FEA] New WholeGraph Feature Store for PyG ([#4432](https://github.com/rapidsai/cugraph/pull/4432)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Biased sampling primitive ([#4430](https://github.com/rapidsai/cugraph/pull/4430)) [@seunghwak](https://github.com/seunghwak)
- Distributed Sampling in cuGraph-PyG ([#4384](https://github.com/rapidsai/cugraph/pull/4384)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [FEA] Support Seed Retention for Sampling with Renumbering ([#4355](https://github.com/rapidsai/cugraph/pull/4355)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Always use a static gtest ([#4344](https://github.com/rapidsai/cugraph/pull/4344)) [@robertmaynard](https://github.com/robertmaynard)
- Update GNN sampling post processing functions to optionally consider seed vertices in renumbering ([#4329](https://github.com/rapidsai/cugraph/pull/4329)) [@seunghwak](https://github.com/seunghwak)
- MNMG Approximation Algorithm for the Weighted Matching Problem ([#4315](https://github.com/rapidsai/cugraph/pull/4315)) [@naimnv](https://github.com/naimnv)
- [FEA] cuGraph GNN NCCL-only Setup and Distributed Sampling ([#4278](https://github.com/rapidsai/cugraph/pull/4278)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🛠️ Improvements

- Adds benchmark for `nx_cugraph.ego_graph` ([#4451](https://github.com/rapidsai/cugraph/pull/4451)) [@rlratzel](https://github.com/rlratzel)
- Pin torch version in `cugraph-dgl` wheel test ([#4447](https://github.com/rapidsai/cugraph/pull/4447)) [@tingyu66](https://github.com/tingyu66)
- Call New `replicate_edgelist` Function ([#4441](https://github.com/rapidsai/cugraph/pull/4441)) [@nv-rliu](https://github.com/nv-rliu)
- Fix MG Betweenness Centrality Test Bug ([#4429](https://github.com/rapidsai/cugraph/pull/4429)) [@nv-rliu](https://github.com/nv-rliu)
- Expose graph_view method to count multi edges through C API and PLC ([#4426](https://github.com/rapidsai/cugraph/pull/4426)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update doxygen comments to specify in,out instead of in/out ([#4425](https://github.com/rapidsai/cugraph/pull/4425)) [@ChuckHastings](https://github.com/ChuckHastings)
- Enable FutureWarnings and DeprecationWarnings as errors in cugraph ([#4415](https://github.com/rapidsai/cugraph/pull/4415)) [@mroeschke](https://github.com/mroeschke)
- Add MTMG support for Similarity and test for all-pairs Jaccard ([#4411](https://github.com/rapidsai/cugraph/pull/4411)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update collect_comm to handle value of tuple type ([#4410](https://github.com/rapidsai/cugraph/pull/4410)) [@naimnv](https://github.com/naimnv)
- Updates SG `PropertyGraph` and `cugraph-service` to apply `DataFrame.fillna()` based on latest cuDF changes ([#4408](https://github.com/rapidsai/cugraph/pull/4408)) [@rlratzel](https://github.com/rlratzel)
- Fix building cugraph with CCCL main ([#4404](https://github.com/rapidsai/cugraph/pull/4404)) [@trxcllnt](https://github.com/trxcllnt)
- Update decompress_to_edgelist to handle edge types ([#4397](https://github.com/rapidsai/cugraph/pull/4397)) [@naimnv](https://github.com/naimnv)
- nx-cugraph: add `ego_graph` ([#4395](https://github.com/rapidsai/cugraph/pull/4395)) [@eriknw](https://github.com/eriknw)
- Remove unused benchmark fixture in test_dask_mg_random_walks ([#4391](https://github.com/rapidsai/cugraph/pull/4391)) [@mroeschke](https://github.com/mroeschke)
- Address do_expensive_check FutureWarnings in Python tests ([#4390](https://github.com/rapidsai/cugraph/pull/4390)) [@mroeschke](https://github.com/mroeschke)
- Address k_truss_subgraph(use_weights=) deprecation ([#4389](https://github.com/rapidsai/cugraph/pull/4389)) [@mroeschke](https://github.com/mroeschke)
- Address PendingDeprecationWarning from _from_edgelist ([#4388](https://github.com/rapidsai/cugraph/pull/4388)) [@mroeschke](https://github.com/mroeschke)
- Adjust deprecated cugraph.subgraph usage in Python tests ([#4386](https://github.com/rapidsai/cugraph/pull/4386)) [@mroeschke](https://github.com/mroeschke)
- Update `k_truss` to work with many connected components ([#4383](https://github.com/rapidsai/cugraph/pull/4383)) [@eriknw](https://github.com/eriknw)
- Move edge triangle count to the stable API ([#4382](https://github.com/rapidsai/cugraph/pull/4382)) [@jnke2016](https://github.com/jnke2016)
- Replace deprecated cupy.sparse with cupyx.scipy.sparse ([#4381](https://github.com/rapidsai/cugraph/pull/4381)) [@mroeschke](https://github.com/mroeschke)
- Migrate to `{{ stdlib(&quot;c&quot;) }}` ([#4374](https://github.com/rapidsai/cugraph/pull/4374)) [@hcho3](https://github.com/hcho3)
- Convert device_memory_resource* to device_async_resource_ref ([#4365](https://github.com/rapidsai/cugraph/pull/4365)) [@harrism](https://github.com/harrism)
- add --rm and --name to devcontainer run args ([#4361](https://github.com/rapidsai/cugraph/pull/4361)) [@trxcllnt](https://github.com/trxcllnt)
- Update pip devcontainers to UCX v1.15.0 ([#4360](https://github.com/rapidsai/cugraph/pull/4360)) [@trxcllnt](https://github.com/trxcllnt)
- Add missing `&lt;optional&gt;` include ([#4353](https://github.com/rapidsai/cugraph/pull/4353)) [@trxcllnt](https://github.com/trxcllnt)
- `nx-cugraph`: support `should_run` that was added in NetworkX 3.3 ([#4348](https://github.com/rapidsai/cugraph/pull/4348)) [@eriknw](https://github.com/eriknw)
- Update generation and flattening of dendrogram in Leiden ([#4347](https://github.com/rapidsai/cugraph/pull/4347)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update cugraph-pyg models for PyG 2.5 ([#4335](https://github.com/rapidsai/cugraph/pull/4335)) [@tingyu66](https://github.com/tingyu66)
- Update pre-commit hooks to include all C and C++ files ([#4332](https://github.com/rapidsai/cugraph/pull/4332)) [@ChuckHastings](https://github.com/ChuckHastings)
- Enable expression-based Dask Dataframe support ([#4325](https://github.com/rapidsai/cugraph/pull/4325)) [@rjzamora](https://github.com/rjzamora)
- Use appropriate edge src and dst properties based on is_multi_gpu flag ([#4319](https://github.com/rapidsai/cugraph/pull/4319)) [@naimnv](https://github.com/naimnv)
- Test GNN Examples and Add CUDA 12 Testing ([#4317](https://github.com/rapidsai/cugraph/pull/4317)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adds missing files to `update-version.sh` ([#4314](https://github.com/rapidsai/cugraph/pull/4314)) [@AyodeAwe](https://github.com/AyodeAwe)
- Fix stream synchronization in MTMG graph construction ([#4275](https://github.com/rapidsai/cugraph/pull/4275)) [@ChuckHastings](https://github.com/ChuckHastings)
- Get rid of sentinel namespace ([#4274](https://github.com/rapidsai/cugraph/pull/4274)) [@PointKernel](https://github.com/PointKernel)
- Update more C++ algorithm tests to include edge masked input graphs. ([#4267](https://github.com/rapidsai/cugraph/pull/4267)) [@seunghwak](https://github.com/seunghwak)
- Update triangle count to internally use edge masking and update Triangle counting &amp; K-hop neighbor tests to include edge masked graph view inputs ([#4261](https://github.com/rapidsai/cugraph/pull/4261)) [@seunghwak](https://github.com/seunghwak)
- Add Additional Checks to `get_edgelist` and `get_dask_edgelist` ([#4256](https://github.com/rapidsai/cugraph/pull/4256)) [@nv-rliu](https://github.com/nv-rliu)
- Refactor Several MG Tests ([#4244](https://github.com/rapidsai/cugraph/pull/4244)) [@nv-rliu](https://github.com/nv-rliu)

# cuGraph 24.04.00 (10 Apr 2024)

## 🚨 Breaking Changes

- C API for MNMG ECG ([#4194](https://github.com/rapidsai/cugraph/pull/4194)) [@naimnv](https://github.com/naimnv)
- Refactor and Fix `test_induced_subgraph_mg` ([#4183](https://github.com/rapidsai/cugraph/pull/4183)) [@nv-rliu](https://github.com/nv-rliu)
- Removes APIs that have been deprecated and have exceeded the grace period, improves *_warning_wrapper performance ([#4176](https://github.com/rapidsai/cugraph/pull/4176)) [@rlratzel](https://github.com/rlratzel)
- Fixes for pandas 2, latest cudf, and wheel building ([#4144](https://github.com/rapidsai/cugraph/pull/4144)) [@vyasr](https://github.com/vyasr)

## 🐛 Bug Fixes

- Update pre-commit-hooks to v0.0.3 ([#4264](https://github.com/rapidsai/cugraph/pull/4264)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Removes (unintentional?) runtime dependency on `packaging` from nx-cugraph ([#4240](https://github.com/rapidsai/cugraph/pull/4240)) [@rlratzel](https://github.com/rlratzel)
- Fix kv_store_t build error when cuCollection is used as a backend and the value type is thrust::tuple ([#4238](https://github.com/rapidsai/cugraph/pull/4238)) [@seunghwak](https://github.com/seunghwak)
- MTMG gather use of streams ([#4237](https://github.com/rapidsai/cugraph/pull/4237)) [@ChuckHastings](https://github.com/ChuckHastings)
- remove NVTX calls in libcugraph_etl ([#4229](https://github.com/rapidsai/cugraph/pull/4229)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update cuGraph-PyG GraphSAGE Examples ([#4224](https://github.com/rapidsai/cugraph/pull/4224)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- transform_e bug fix in edge masking ([#4221](https://github.com/rapidsai/cugraph/pull/4221)) [@seunghwak](https://github.com/seunghwak)
- Remove Usage of Experimental Datasets Package ([#4220](https://github.com/rapidsai/cugraph/pull/4220)) [@nv-rliu](https://github.com/nv-rliu)
- Fix pos_list api for force atlas ([#4219](https://github.com/rapidsai/cugraph/pull/4219)) [@hlinsen](https://github.com/hlinsen)
- Fix `louvain_communities`, `PropertyGraph`, cudf `column.full`, dgl 2.1.0 CI failures ([#4215](https://github.com/rapidsai/cugraph/pull/4215)) [@eriknw](https://github.com/eriknw)
- Remove CUGRAPH_EXPECTS(!(this-&gt;has_edge_mask()), unimplemented.) ([#4214](https://github.com/rapidsai/cugraph/pull/4214)) [@naimnv](https://github.com/naimnv)
- fix scatter to handle empty graphs ([#4193](https://github.com/rapidsai/cugraph/pull/4193)) [@tingyu66](https://github.com/tingyu66)
- Refactor and Fix `test_induced_subgraph_mg` ([#4183](https://github.com/rapidsai/cugraph/pull/4183)) [@nv-rliu](https://github.com/nv-rliu)
- Update SG notebook ([#4169](https://github.com/rapidsai/cugraph/pull/4169)) [@naimnv](https://github.com/naimnv)
- Use input rng_state rather than creating a local one ([#4168](https://github.com/rapidsai/cugraph/pull/4168)) [@naimnv](https://github.com/naimnv)
- Fix `FutureWarnings` in Graph Creation ([#4167](https://github.com/rapidsai/cugraph/pull/4167)) [@nv-rliu](https://github.com/nv-rliu)
- Fixes for pandas 2, latest cudf, and wheel building ([#4144](https://github.com/rapidsai/cugraph/pull/4144)) [@vyasr](https://github.com/vyasr)
- handle more RAPIDS version formats in update-version.sh, refactor dependencies.yaml ([#4109](https://github.com/rapidsai/cugraph/pull/4109)) [@jameslamb](https://github.com/jameslamb)
- Mark kernels as internal ([#4098](https://github.com/rapidsai/cugraph/pull/4098)) [@robertmaynard](https://github.com/robertmaynard)

## 📖 Documentation

- Add Python 3.11 to Conda docs ([#4213](https://github.com/rapidsai/cugraph/pull/4213)) [@jakirkham](https://github.com/jakirkham)
- Update installation docs for CUDA 12. ([#4207](https://github.com/rapidsai/cugraph/pull/4207)) [@bdice](https://github.com/bdice)
- Fix in Docs to address question asked in issue 4182 ([#4204](https://github.com/rapidsai/cugraph/pull/4204)) [@acostadon](https://github.com/acostadon)
- [docs] fix GNN typo ([#4196](https://github.com/rapidsai/cugraph/pull/4196)) [@aMahanna](https://github.com/aMahanna)
- Update README for cugraph notebooks ([#4180](https://github.com/rapidsai/cugraph/pull/4180)) [@naimnv](https://github.com/naimnv)
- Starting work on blog links and nx_cugraph docs ([#4160](https://github.com/rapidsai/cugraph/pull/4160)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Graph coloring and MIS ([#4211](https://github.com/rapidsai/cugraph/pull/4211)) [@naimnv](https://github.com/naimnv)
- Enable edge masking in the remaining primitives ([#4186](https://github.com/rapidsai/cugraph/pull/4186)) [@seunghwak](https://github.com/seunghwak)
- Update per_v_random_select_transform_outgoing_e to support edge masking ([#4174](https://github.com/rapidsai/cugraph/pull/4174)) [@seunghwak](https://github.com/seunghwak)
- cugraph examples ([#4128](https://github.com/rapidsai/cugraph/pull/4128)) [@naimnv](https://github.com/naimnv)
- Enable edge masking in additional primitives ([#4126](https://github.com/rapidsai/cugraph/pull/4126)) [@seunghwak](https://github.com/seunghwak)
- Support CUDA 12.2 ([#4088](https://github.com/rapidsai/cugraph/pull/4088)) [@jameslamb](https://github.com/jameslamb)
- cuGraph-DGL and WholeGraph Performance Testing with Feature Store Performance Improvements ([#4081](https://github.com/rapidsai/cugraph/pull/4081)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🛠️ Improvements

- Use `conda env create --yes` instead of `--force` ([#4286](https://github.com/rapidsai/cugraph/pull/4286)) [@bdice](https://github.com/bdice)
- Always scatter in FP32 in TPConv ([#4260](https://github.com/rapidsai/cugraph/pull/4260)) [@tingyu66](https://github.com/tingyu66)
- Remove outdated conda_build.sh. ([#4257](https://github.com/rapidsai/cugraph/pull/4257)) [@bdice](https://github.com/bdice)
- update example build script with targets and options/help ([#4254](https://github.com/rapidsai/cugraph/pull/4254)) [@naimnv](https://github.com/naimnv)
- Refactor test utility functions and update SG &amp; MG core_number tests to test with edge masking ([#4253](https://github.com/rapidsai/cugraph/pull/4253)) [@seunghwak](https://github.com/seunghwak)
- nx-cugraph: add `is_negatively_weighted` ([#4242](https://github.com/rapidsai/cugraph/pull/4242)) [@eriknw](https://github.com/eriknw)
- Add upper bound to prevent usage of NumPy 2 ([#4233](https://github.com/rapidsai/cugraph/pull/4233)) [@bdice](https://github.com/bdice)
- Adds nx-cugraph benchmarks for APIs added to prior releases that were never benchmarked ([#4228](https://github.com/rapidsai/cugraph/pull/4228)) [@rlratzel](https://github.com/rlratzel)
- Make external vertex and edge shuffling function public ([#4227](https://github.com/rapidsai/cugraph/pull/4227)) [@naimnv](https://github.com/naimnv)
- Updates nx-cugraph `README` for latest h/w, CUDA, python, NX requirements, moves updater to pre-commit ([#4225](https://github.com/rapidsai/cugraph/pull/4225)) [@rlratzel](https://github.com/rlratzel)
- Enable pytest failures on warnings from cudf ([#4223](https://github.com/rapidsai/cugraph/pull/4223)) [@mroeschke](https://github.com/mroeschke)
- Added a weighted example to the jaccard notebook ([#4222](https://github.com/rapidsai/cugraph/pull/4222)) [@acostadon](https://github.com/acostadon)
- Use public pandas and cudf APIs where possible ([#4218](https://github.com/rapidsai/cugraph/pull/4218)) [@mroeschke](https://github.com/mroeschke)
- Remove hard-coding of RAPIDS version where possible ([#4217](https://github.com/rapidsai/cugraph/pull/4217)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Treat nx-cugraph, cugraph-pyg, cugraph-dgl, and cugraph-equivariant CI artifacts as pure wheels ([#4216](https://github.com/rapidsai/cugraph/pull/4216)) [@bdice](https://github.com/bdice)
- Add degrees to C API ([#4212](https://github.com/rapidsai/cugraph/pull/4212)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add additional `kwargs` to GATConv ([#4210](https://github.com/rapidsai/cugraph/pull/4210)) [@tingyu66](https://github.com/tingyu66)
- Add `DeprecationWarning` to `batched_ego_graphs` ([#4209](https://github.com/rapidsai/cugraph/pull/4209)) [@nv-rliu](https://github.com/nv-rliu)
- Trim trailing whitespace ([#4206](https://github.com/rapidsai/cugraph/pull/4206)) [@bdice](https://github.com/bdice)
- Automate C++ include file grouping and ordering using clang-format ([#4205](https://github.com/rapidsai/cugraph/pull/4205)) [@harrism](https://github.com/harrism)
- nx-cugraph: add more shortest path algorithms ([#4199](https://github.com/rapidsai/cugraph/pull/4199)) [@eriknw](https://github.com/eriknw)
- Refactor MG Centrality Tests ([#4197](https://github.com/rapidsai/cugraph/pull/4197)) [@nv-rliu](https://github.com/nv-rliu)
- Add support for Python 3.11, require NumPy 1.23+ ([#4195](https://github.com/rapidsai/cugraph/pull/4195)) [@jameslamb](https://github.com/jameslamb)
- C API for MNMG ECG ([#4194](https://github.com/rapidsai/cugraph/pull/4194)) [@naimnv](https://github.com/naimnv)
- nx-cugraph: update `get_info` function keys to NetworkX 3.3 ([#4192](https://github.com/rapidsai/cugraph/pull/4192)) [@eriknw](https://github.com/eriknw)
- Adds additional detail to Jaccard notebook ([#4189](https://github.com/rapidsai/cugraph/pull/4189)) [@rlratzel](https://github.com/rlratzel)
- Update devcontainers to CUDA Toolkit 12.2 ([#4184](https://github.com/rapidsai/cugraph/pull/4184)) [@trxcllnt](https://github.com/trxcllnt)
- Update `louvain_communities` to match NetworkX 3.3 (added max_level) ([#4177](https://github.com/rapidsai/cugraph/pull/4177)) [@eriknw](https://github.com/eriknw)
- Removes APIs that have been deprecated and have exceeded the grace period, improves *_warning_wrapper performance ([#4176](https://github.com/rapidsai/cugraph/pull/4176)) [@rlratzel](https://github.com/rlratzel)
- target branch-24.04 for GitHub Actions workflows ([#4175](https://github.com/rapidsai/cugraph/pull/4175)) [@jameslamb](https://github.com/jameslamb)
- Add cuda-nvtx-dev, add missing CUDA library dependencies. ([#4162](https://github.com/rapidsai/cugraph/pull/4162)) [@bdice](https://github.com/bdice)
- Enforce matching type ([#4161](https://github.com/rapidsai/cugraph/pull/4161)) [@jnke2016](https://github.com/jnke2016)
- Add new all-pairs similarity algorithm ([#4158](https://github.com/rapidsai/cugraph/pull/4158)) [@ChuckHastings](https://github.com/ChuckHastings)
- nx-cugraph: automatically generate trees in README.md ([#4156](https://github.com/rapidsai/cugraph/pull/4156)) [@eriknw](https://github.com/eriknw)
- Add environment-agnostic scripts for running ctests and pytests ([#4152](https://github.com/rapidsai/cugraph/pull/4152)) [@trxcllnt](https://github.com/trxcllnt)
- Ensure that `ctest` is called with `--no-tests=error`. ([#4148](https://github.com/rapidsai/cugraph/pull/4148)) [@bdice](https://github.com/bdice)
- Update ops-bot.yaml ([#4146](https://github.com/rapidsai/cugraph/pull/4146)) [@AyodeAwe](https://github.com/AyodeAwe)
- Replace local copyright check with pre-commit-hooks verify-copyright ([#4130](https://github.com/rapidsai/cugraph/pull/4130)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Re-run `ci/release/update-version.sh 24.04.00` ([#4127](https://github.com/rapidsai/cugraph/pull/4127)) [@jakirkham](https://github.com/jakirkham)
- Address primitives performance regression with the added edge masking support (when edge masking is not in use) ([#4119](https://github.com/rapidsai/cugraph/pull/4119)) [@seunghwak](https://github.com/seunghwak)
- Update cugraph for compatibility with the latest cuco ([#4111](https://github.com/rapidsai/cugraph/pull/4111)) [@PointKernel](https://github.com/PointKernel)
- Add a new notebook for SNMG benchmark runs ([#4091](https://github.com/rapidsai/cugraph/pull/4091)) [@naimnv](https://github.com/naimnv)
- Ktruss implementation ([#4059](https://github.com/rapidsai/cugraph/pull/4059)) [@jnke2016](https://github.com/jnke2016)

# cuGraph 24.02.00 (12 Feb 2024)

## 🚨 Breaking Changes

- Remove Experimental Wrappers from GNN Code ([#4070](https://github.com/rapidsai/cugraph/pull/4070)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Switch to scikit-build-core ([#4053](https://github.com/rapidsai/cugraph/pull/4053)) [@vyasr](https://github.com/vyasr)
- Update to CCCL 2.2.0. ([#4052](https://github.com/rapidsai/cugraph/pull/4052)) [@bdice](https://github.com/bdice)

## 🐛 Bug Fixes

- Revert &quot;Exclude tests from builds ([#4147)&quot; (#4157](https://github.com/rapidsai/cugraph/pull/4147)&quot; (#4157)) [@raydouglass](https://github.com/raydouglass)
- Exclude tests from builds ([#4147](https://github.com/rapidsai/cugraph/pull/4147)) [@vyasr](https://github.com/vyasr)
- Constraint pytorch-dependent wheel test to only run on amd64 ([#4133](https://github.com/rapidsai/cugraph/pull/4133)) [@tingyu66](https://github.com/tingyu66)
- Removes the `networkx_algorithm` decorator to all SCC functions to disable dispatching to them ([#4120](https://github.com/rapidsai/cugraph/pull/4120)) [@rlratzel](https://github.com/rlratzel)
- Correct `cugraph-pyg` package name used in wheels and fix test script ([#4083](https://github.com/rapidsai/cugraph/pull/4083)) [@tingyu66](https://github.com/tingyu66)
- Fix Jaccard hang ([#4080](https://github.com/rapidsai/cugraph/pull/4080)) [@jnke2016](https://github.com/jnke2016)
- Fix OOB error, BFS C API should validate that the source vertex is a valid vertex ([#4077](https://github.com/rapidsai/cugraph/pull/4077)) [@ChuckHastings](https://github.com/ChuckHastings)
- [BUG]Fix non-type template parameter to cugraph::relabel ([#4064](https://github.com/rapidsai/cugraph/pull/4064)) [@naimnv](https://github.com/naimnv)
- Fix MG weighted similarity test failure ([#4054](https://github.com/rapidsai/cugraph/pull/4054)) [@seunghwak](https://github.com/seunghwak)
- MG C-API test failure fixes ([#4047](https://github.com/rapidsai/cugraph/pull/4047)) [@seunghwak](https://github.com/seunghwak)
- Add a barrier before cugraph Graph creation ([#4046](https://github.com/rapidsai/cugraph/pull/4046)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix % 0 bug in MG_SELECT_RANDOM_VERTICES test ([#4034](https://github.com/rapidsai/cugraph/pull/4034)) [@seunghwak](https://github.com/seunghwak)
- Branch 24.02 merge branch 23.12 ([#4012](https://github.com/rapidsai/cugraph/pull/4012)) [@vyasr](https://github.com/vyasr)

## 📖 Documentation

- Updates nx-cugraph README.md with latest algos ([#4135](https://github.com/rapidsai/cugraph/pull/4135)) [@rlratzel](https://github.com/rlratzel)
- corrected links in C API and added groups for support functions ([#4131](https://github.com/rapidsai/cugraph/pull/4131)) [@acostadon](https://github.com/acostadon)
- Forward-merge branch-23.12 to branch-24.02 ([#4049](https://github.com/rapidsai/cugraph/pull/4049)) [@GPUtester](https://github.com/GPUtester)

## 🚀 New Features

- Implement has_edge() &amp; compute_multiplicity() ([#4096](https://github.com/rapidsai/cugraph/pull/4096)) [@seunghwak](https://github.com/seunghwak)
- Update per_v_transform_reduce_incoming|outgoing_e to support edge masking ([#4085](https://github.com/rapidsai/cugraph/pull/4085)) [@seunghwak](https://github.com/seunghwak)
- Remove Experimental Wrappers from GNN Code ([#4070](https://github.com/rapidsai/cugraph/pull/4070)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- MNMG ECG ([#4030](https://github.com/rapidsai/cugraph/pull/4030)) [@naimnv](https://github.com/naimnv)
- Replace graph_view.hpp::number_of_edges with compute_number_of_edges ([#4026](https://github.com/rapidsai/cugraph/pull/4026)) [@seunghwak](https://github.com/seunghwak)
- Update count_if_e, transform_reduce_e, and transform_e to support edge masking ([#4001](https://github.com/rapidsai/cugraph/pull/4001)) [@seunghwak](https://github.com/seunghwak)
- Sampling Performance Testing ([#3584](https://github.com/rapidsai/cugraph/pull/3584)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🛠️ Improvements

- Adds option to rapids_cpm_find for raft to disable hnswlib feature, adds updates for pytest 8 compat, temporarily skips IO intensive test in CI ([#4121](https://github.com/rapidsai/cugraph/pull/4121)) [@rlratzel](https://github.com/rlratzel)
- Adds benchmarks for additional nx-cugraph 24.02 algos ([#4112](https://github.com/rapidsai/cugraph/pull/4112)) [@rlratzel](https://github.com/rlratzel)
- nx-cugraph: use coverage to ensure all algorithms were run ([#4108](https://github.com/rapidsai/cugraph/pull/4108)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: rename `plc=` to `_plc=` ([#4106](https://github.com/rapidsai/cugraph/pull/4106)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: add `complement` and `reverse` ([#4103](https://github.com/rapidsai/cugraph/pull/4103)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: add `core_number` (undirected graphs only) ([#4100](https://github.com/rapidsai/cugraph/pull/4100)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: add `is_tree`, etc. ([#4097](https://github.com/rapidsai/cugraph/pull/4097)) [@eriknw](https://github.com/eriknw)
- Optimize the drop-duplicate functionality ([#4095](https://github.com/rapidsai/cugraph/pull/4095)) [@jnke2016](https://github.com/jnke2016)
- nx-cugraph: add triangles and clustering algorithms ([#4093](https://github.com/rapidsai/cugraph/pull/4093)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: PLC now handles isolated nodes; clean up our workarounds ([#4092](https://github.com/rapidsai/cugraph/pull/4092)) [@eriknw](https://github.com/eriknw)
- Remove usages of rapids-env-update ([#4090](https://github.com/rapidsai/cugraph/pull/4090)) [@KyleFromNVIDIA](https://github.com/KyleFromNVIDIA)
- Provide explicit pool sizes and avoid RMM detail APIs ([#4086](https://github.com/rapidsai/cugraph/pull/4086)) [@harrism](https://github.com/harrism)
- refactor CUDA versions in dependencies.yaml ([#4084](https://github.com/rapidsai/cugraph/pull/4084)) [@jameslamb](https://github.com/jameslamb)
- build wheels for `cugraph-dgl` and `cugraph-pyg` ([#4075](https://github.com/rapidsai/cugraph/pull/4075)) [@tingyu66](https://github.com/tingyu66)
- Match weight-sharing option of GATConv in DGL ([#4074](https://github.com/rapidsai/cugraph/pull/4074)) [@tingyu66](https://github.com/tingyu66)
- nx-cugraph: add weakly connected components ([#4071](https://github.com/rapidsai/cugraph/pull/4071)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: indicate which plc algorithms are used and version_added ([#4069](https://github.com/rapidsai/cugraph/pull/4069)) [@eriknw](https://github.com/eriknw)
- Adds `nx-cugraph` benchmarks for 23.12 algos (SSSP, pagerank, hits, katz_centrality, degree_centrality, eigenvector_centrality) ([#4065](https://github.com/rapidsai/cugraph/pull/4065)) [@rlratzel](https://github.com/rlratzel)
- `nx-cugraph`: add `to_undirected` method; add reciprocity algorithms ([#4063](https://github.com/rapidsai/cugraph/pull/4063)) [@eriknw](https://github.com/eriknw)
- Switch to scikit-build-core ([#4053](https://github.com/rapidsai/cugraph/pull/4053)) [@vyasr](https://github.com/vyasr)
- Update to CCCL 2.2.0. ([#4052](https://github.com/rapidsai/cugraph/pull/4052)) [@bdice](https://github.com/bdice)
- Prevent `actions/labeler` from adding `Label Checker` labels ([#4048](https://github.com/rapidsai/cugraph/pull/4048)) [@ajschmidt8](https://github.com/ajschmidt8)
- Update dependencies.yaml to new pip index ([#4045](https://github.com/rapidsai/cugraph/pull/4045)) [@vyasr](https://github.com/vyasr)
- Remove checks for Pascal, no longer supported ([#4044](https://github.com/rapidsai/cugraph/pull/4044)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix HITS convergence error. ([#4043](https://github.com/rapidsai/cugraph/pull/4043)) [@seunghwak](https://github.com/seunghwak)
- Test select_random_vertices for all possible values of flags ([#4042](https://github.com/rapidsai/cugraph/pull/4042)) [@naimnv](https://github.com/naimnv)
- Remove CUGRAPH_BUILD_WHEELS and standardize Python builds ([#4041](https://github.com/rapidsai/cugraph/pull/4041)) [@vyasr](https://github.com/vyasr)
- Create `cugraph-equivariant` package ([#4036](https://github.com/rapidsai/cugraph/pull/4036)) [@tingyu66](https://github.com/tingyu66)
- [FEA]: Add DASK edgelist and graph support to the Dataset API ([#4035](https://github.com/rapidsai/cugraph/pull/4035)) [@huiyuxie](https://github.com/huiyuxie)
- Add support for Louvain to MTMG ([#4033](https://github.com/rapidsai/cugraph/pull/4033)) [@ChuckHastings](https://github.com/ChuckHastings)
- Clean up self-loop and multi-edge removal logic ([#4032](https://github.com/rapidsai/cugraph/pull/4032)) [@ChuckHastings](https://github.com/ChuckHastings)
- Mtmg updates for rmm ([#4031](https://github.com/rapidsai/cugraph/pull/4031)) [@ChuckHastings](https://github.com/ChuckHastings)
- nx-cugraph: adds `ancestors`, `descendants`, and BFS algos ([#4029](https://github.com/rapidsai/cugraph/pull/4029)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: update usage of `nodes_or_number` for nx compat ([#4028](https://github.com/rapidsai/cugraph/pull/4028)) [@eriknw](https://github.com/eriknw)
- Removes unsupported `setup.py` calls, cleans up text ([#4024](https://github.com/rapidsai/cugraph/pull/4024)) [@rlratzel](https://github.com/rlratzel)
- Resolves conflicts from forward-merging branch-23.12 into branch-24.02 ([#4020](https://github.com/rapidsai/cugraph/pull/4020)) [@rlratzel](https://github.com/rlratzel)
- Add `HeteroGATConv` to `cugraph-pyg` ([#3914](https://github.com/rapidsai/cugraph/pull/3914)) [@tingyu66](https://github.com/tingyu66)
- Update for CCCL 2.x ([#3862](https://github.com/rapidsai/cugraph/pull/3862)) [@seunghwak](https://github.com/seunghwak)

# cuGraph 23.12.00 (6 Dec 2023)

## 🚨 Breaking Changes

- [BUG] Restore the original default order of CSR, which does not reverse edges in cuGraph-PyG ([#3980](https://github.com/rapidsai/cugraph/pull/3980)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- `Resultset` and `Dataset` Refactors ([#3957](https://github.com/rapidsai/cugraph/pull/3957)) [@nv-rliu](https://github.com/nv-rliu)
- Moves more MG graph ETL to libcugraph and re-enables MG tests in CI ([#3941](https://github.com/rapidsai/cugraph/pull/3941)) [@jnke2016](https://github.com/jnke2016)

## 🐛 Bug Fixes

- Pin actions/labeler to v4 ([#4038](https://github.com/rapidsai/cugraph/pull/4038)) [@raydouglass](https://github.com/raydouglass)
- Find rmm before cuco ([#4011](https://github.com/rapidsai/cugraph/pull/4011)) [@vyasr](https://github.com/vyasr)
- Pin to minor versions of packages outside the cuGraph repository. ([#4004](https://github.com/rapidsai/cugraph/pull/4004)) [@bdice](https://github.com/bdice)
- Move MTMG_TEST to MG tests block ([#3993](https://github.com/rapidsai/cugraph/pull/3993)) [@naimnv](https://github.com/naimnv)
- Fix Leiden refinement phase ([#3990](https://github.com/rapidsai/cugraph/pull/3990)) [@naimnv](https://github.com/naimnv)
- [BUG] Fix Graph Construction From Pandas in cuGraph-PyG ([#3985](https://github.com/rapidsai/cugraph/pull/3985)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [BUG] Restore the original default order of CSR, which does not reverse edges in cuGraph-PyG ([#3980](https://github.com/rapidsai/cugraph/pull/3980)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix eigenvector testing and HITS testing discrepancies ([#3979](https://github.com/rapidsai/cugraph/pull/3979)) [@ChuckHastings](https://github.com/ChuckHastings)
- [BUG] Fix Incorrect Edge Index, Directory Selection in cuGraph-PyG Loader ([#3978](https://github.com/rapidsai/cugraph/pull/3978)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [BUG] Check if Dask has quit to avoid throwing an exception and triggering a segfault on ddp exit ([#3961](https://github.com/rapidsai/cugraph/pull/3961)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- nx-cugraph: xfail test_louvain.py:test_threshold in Python 3.9 ([#3944](https://github.com/rapidsai/cugraph/pull/3944)) [@eriknw](https://github.com/eriknw)

## 📖 Documentation

- [DOC]: Fix invalid links and add materials to notebooks ([#4002](https://github.com/rapidsai/cugraph/pull/4002)) [@huiyuxie](https://github.com/huiyuxie)
- Update Broken Links in README.md ([#3924](https://github.com/rapidsai/cugraph/pull/3924)) [@nv-rliu](https://github.com/nv-rliu)

## 🚀 New Features

- Implement the transform_e primitive (to update property values for all edges) ([#3917](https://github.com/rapidsai/cugraph/pull/3917)) [@seunghwak](https://github.com/seunghwak)
- Update the neighbor intersection primitive to support edge masking. ([#3550](https://github.com/rapidsai/cugraph/pull/3550)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Correct defect found in DLFW testing ([#4021](https://github.com/rapidsai/cugraph/pull/4021)) [@ChuckHastings](https://github.com/ChuckHastings)
- `nx-cugraph` README update: adds missing `connected_components` algo to table ([#4019](https://github.com/rapidsai/cugraph/pull/4019)) [@rlratzel](https://github.com/rlratzel)
- Build concurrency for nightly and merge triggers ([#4009](https://github.com/rapidsai/cugraph/pull/4009)) [@bdice](https://github.com/bdice)
- Support `drop_last` Argument in cuGraph-PyG Loader ([#3995](https://github.com/rapidsai/cugraph/pull/3995)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adds `update-version.sh` support for recently added files containing RAPIDS versions ([#3994](https://github.com/rapidsai/cugraph/pull/3994)) [@rlratzel](https://github.com/rlratzel)
- Use new `rapids-dask-dependency` metapackage for managing `dask` versions ([#3991](https://github.com/rapidsai/cugraph/pull/3991)) [@galipremsagar](https://github.com/galipremsagar)
- Fixes to nx-cugraph README: fixes typos, updates link to NX backend docs ([#3989](https://github.com/rapidsai/cugraph/pull/3989)) [@rlratzel](https://github.com/rlratzel)
- Address FIXMEs ([#3988](https://github.com/rapidsai/cugraph/pull/3988)) [@seunghwak](https://github.com/seunghwak)
- Updates README file to include nx-cugraph user documentation, adds nx-cugraph to main README ([#3984](https://github.com/rapidsai/cugraph/pull/3984)) [@rlratzel](https://github.com/rlratzel)
- Update C API graph creation function signatures ([#3982](https://github.com/rapidsai/cugraph/pull/3982)) [@ChuckHastings](https://github.com/ChuckHastings)
- [REVIEW]Optimize cugraph-DGL csc codepath ([#3977](https://github.com/rapidsai/cugraph/pull/3977)) [@VibhuJawa](https://github.com/VibhuJawa)
- nx-cugraph: add SSSP (unweighted) ([#3976](https://github.com/rapidsai/cugraph/pull/3976)) [@eriknw](https://github.com/eriknw)
- CuGraph compatibility fixes ([#3973](https://github.com/rapidsai/cugraph/pull/3973)) [@brandon-b-miller](https://github.com/brandon-b-miller)
- Skip certain `cugraph-pyg` tests when torch-sparse is not available ([#3970](https://github.com/rapidsai/cugraph/pull/3970)) [@tingyu66](https://github.com/tingyu66)
- nx-cugraph: add `eigenvector_centrality`, `katz_centrality`, `hits`, `pagerank` ([#3968](https://github.com/rapidsai/cugraph/pull/3968)) [@eriknw](https://github.com/eriknw)
- Cut peak memory footprint in graph creation ([#3966](https://github.com/rapidsai/cugraph/pull/3966)) [@seunghwak](https://github.com/seunghwak)
- nx-cugraph: add CC for undirected graphs to fix k-truss ([#3965](https://github.com/rapidsai/cugraph/pull/3965)) [@eriknw](https://github.com/eriknw)
- Skip certain `cugraph-pyg` tests when `torch_sparse` is not available ([#3962](https://github.com/rapidsai/cugraph/pull/3962)) [@tingyu66](https://github.com/tingyu66)
- `Resultset` and `Dataset` Refactors ([#3957](https://github.com/rapidsai/cugraph/pull/3957)) [@nv-rliu](https://github.com/nv-rliu)
- Download `xml` docs artifact through CloudFront endpoint ([#3955](https://github.com/rapidsai/cugraph/pull/3955)) [@AyodeAwe](https://github.com/AyodeAwe)
- Add many graph generators to nx-cugraph ([#3954](https://github.com/rapidsai/cugraph/pull/3954)) [@eriknw](https://github.com/eriknw)
- Unpin `dask` and `distributed` for `23.12` development ([#3953](https://github.com/rapidsai/cugraph/pull/3953)) [@galipremsagar](https://github.com/galipremsagar)
- Errors compiling for DLFW on CUDA 12.3 ([#3952](https://github.com/rapidsai/cugraph/pull/3952)) [@ChuckHastings](https://github.com/ChuckHastings)
- nx-cugraph: add k_truss and degree centralities ([#3945](https://github.com/rapidsai/cugraph/pull/3945)) [@eriknw](https://github.com/eriknw)
- nx-cugraph: handle seed argument in edge_betweenness_centrality ([#3943](https://github.com/rapidsai/cugraph/pull/3943)) [@eriknw](https://github.com/eriknw)
- Moves more MG graph ETL to libcugraph and re-enables MG tests in CI ([#3941](https://github.com/rapidsai/cugraph/pull/3941)) [@jnke2016](https://github.com/jnke2016)
- Temporarily disable mg testing ([#3940](https://github.com/rapidsai/cugraph/pull/3940)) [@jnke2016](https://github.com/jnke2016)
- adding C/C++ API docs ([#3938](https://github.com/rapidsai/cugraph/pull/3938)) [@BradReesWork](https://github.com/BradReesWork)
- Add multigraph support to nx-cugraph ([#3934](https://github.com/rapidsai/cugraph/pull/3934)) [@eriknw](https://github.com/eriknw)
- Setup Consistent Nightly Versions for Pip and Conda ([#3933](https://github.com/rapidsai/cugraph/pull/3933)) [@divyegala](https://github.com/divyegala)
- MTMG multi node ([#3932](https://github.com/rapidsai/cugraph/pull/3932)) [@ChuckHastings](https://github.com/ChuckHastings)
- Use branch-23.12 workflows. ([#3928](https://github.com/rapidsai/cugraph/pull/3928)) [@bdice](https://github.com/bdice)
- Fix an issue occurring in the cuGraph-DGL example for &quot;mixed&quot; mode. ([#3927](https://github.com/rapidsai/cugraph/pull/3927)) [@drivanov](https://github.com/drivanov)
- Updating Docs ([#3923](https://github.com/rapidsai/cugraph/pull/3923)) [@BradReesWork](https://github.com/BradReesWork)
- Forward-merge branch-23.10 to branch-23.12 ([#3919](https://github.com/rapidsai/cugraph/pull/3919)) [@nv-rliu](https://github.com/nv-rliu)
- new build all option ([#3916](https://github.com/rapidsai/cugraph/pull/3916)) [@BradReesWork](https://github.com/BradReesWork)
- Silence spurious compiler warnings ([#3913](https://github.com/rapidsai/cugraph/pull/3913)) [@seunghwak](https://github.com/seunghwak)
- Link wholegrah and cugraphops XML docs ([#3906](https://github.com/rapidsai/cugraph/pull/3906)) [@AyodeAwe](https://github.com/AyodeAwe)
- Updates to 23.12 ([#3905](https://github.com/rapidsai/cugraph/pull/3905)) [@raydouglass](https://github.com/raydouglass)
- Forward-merge branch-23.10 to branch-23.12 ([#3904](https://github.com/rapidsai/cugraph/pull/3904)) [@GPUtester](https://github.com/GPUtester)
- Build CUDA 12.0 ARM conda packages. ([#3903](https://github.com/rapidsai/cugraph/pull/3903)) [@bdice](https://github.com/bdice)
- Merge branch-23.10 into branch-23.12 ([#3898](https://github.com/rapidsai/cugraph/pull/3898)) [@rlratzel](https://github.com/rlratzel)
- Some MTMG code cleanup and small optimizations ([#3894](https://github.com/rapidsai/cugraph/pull/3894)) [@ChuckHastings](https://github.com/ChuckHastings)
- Enable parallel mode ([#3875](https://github.com/rapidsai/cugraph/pull/3875)) [@jnke2016](https://github.com/jnke2016)
- Adds benchmarks for `nx-cugraph` ([#3854](https://github.com/rapidsai/cugraph/pull/3854)) [@rlratzel](https://github.com/rlratzel)
- Add nx-cugraph notebook for showing accelerated networkX APIs ([#3830](https://github.com/rapidsai/cugraph/pull/3830)) [@betochimas](https://github.com/betochimas)

# cuGraph 23.10.00 (11 Oct 2023)

## 🚨 Breaking Changes

- Rename `cugraph-nx` to `nx-cugraph` ([#3840](https://github.com/rapidsai/cugraph/pull/3840)) [@eriknw](https://github.com/eriknw)
- Remove legacy betweenness centrality ([#3829](https://github.com/rapidsai/cugraph/pull/3829)) [@jnke2016](https://github.com/jnke2016)
- Remove Deprecated Sampling Options ([#3816](https://github.com/rapidsai/cugraph/pull/3816)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- cuGraph-PyG Loader Improvements ([#3795](https://github.com/rapidsai/cugraph/pull/3795)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Expose threshold in louvain ([#3792](https://github.com/rapidsai/cugraph/pull/3792)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix ValueError Caused By Batches With No Samples ([#3789](https://github.com/rapidsai/cugraph/pull/3789)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update to Cython 3.0.0 ([#3716](https://github.com/rapidsai/cugraph/pull/3716)) [@vyasr](https://github.com/vyasr)

## 🐛 Bug Fixes

- Add wget to test_notebook dependencies ([#3918](https://github.com/rapidsai/cugraph/pull/3918)) [@raydouglass](https://github.com/raydouglass)
- Increase dask-related timeouts for CI testing ([#3907](https://github.com/rapidsai/cugraph/pull/3907)) [@jnke2016](https://github.com/jnke2016)
- Remove `dask_cudf` dataframe for the `_make_plc_graph` while creating `cugraph.Graph` ([#3895](https://github.com/rapidsai/cugraph/pull/3895)) [@VibhuJawa](https://github.com/VibhuJawa)
- Adds logic to handle isolated vertices at python layer ([#3886](https://github.com/rapidsai/cugraph/pull/3886)) [@naimnv](https://github.com/naimnv)
- Update Allocator Selection in cuGraph-DGL Example ([#3877](https://github.com/rapidsai/cugraph/pull/3877)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add file to update-version.sh ([#3870](https://github.com/rapidsai/cugraph/pull/3870)) [@raydouglass](https://github.com/raydouglass)
- Fix torch seed in `cugraph-dgl` and `-pyg` tests for conv layers ([#3869](https://github.com/rapidsai/cugraph/pull/3869)) [@tingyu66](https://github.com/tingyu66)
- MFG C++ code bug fix ([#3865](https://github.com/rapidsai/cugraph/pull/3865)) [@seunghwak](https://github.com/seunghwak)
- Fix subtle memory leak in nbr_intersection primitive ([#3858](https://github.com/rapidsai/cugraph/pull/3858)) [@ChuckHastings](https://github.com/ChuckHastings)
- Uses `conda mambabuild` rather than `mamba mambabuild` ([#3853](https://github.com/rapidsai/cugraph/pull/3853)) [@rlratzel](https://github.com/rlratzel)
- Remove the assumption made on the client data&#39;s keys ([#3835](https://github.com/rapidsai/cugraph/pull/3835)) [@jnke2016](https://github.com/jnke2016)
- Disable mg tests ([#3833](https://github.com/rapidsai/cugraph/pull/3833)) [@naimnv](https://github.com/naimnv)
- Refactor python code for similarity algos to use latest CAPI ([#3828](https://github.com/rapidsai/cugraph/pull/3828)) [@naimnv](https://github.com/naimnv)
- [BUG] Fix Batch Renumbering of Empty Batches ([#3823](https://github.com/rapidsai/cugraph/pull/3823)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Temporarily disable the deletion of the dask dataframe ([#3814](https://github.com/rapidsai/cugraph/pull/3814)) [@jnke2016](https://github.com/jnke2016)
- Fix OD shortest distance matrix computation test failures. ([#3813](https://github.com/rapidsai/cugraph/pull/3813)) [@seunghwak](https://github.com/seunghwak)
- Use rapidsai/ci:cuda11.8.0-ubuntu22.04-py3.10 for docs build ([#3811](https://github.com/rapidsai/cugraph/pull/3811)) [@naimnv](https://github.com/naimnv)
- Fix ValueError Caused By Batches With No Samples ([#3789](https://github.com/rapidsai/cugraph/pull/3789)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update `python_run_cugraph` in `dependencies.yaml` ([#3781](https://github.com/rapidsai/cugraph/pull/3781)) [@nv-rliu](https://github.com/nv-rliu)
- Fixes `KeyError` for `get_two_hop_neighbors` when called with a small start vertices list ([#3778](https://github.com/rapidsai/cugraph/pull/3778)) [@rlratzel](https://github.com/rlratzel)

## 📖 Documentation

- Update the docstrings of the similarity algorithms ([#3817](https://github.com/rapidsai/cugraph/pull/3817)) [@jnke2016](https://github.com/jnke2016)

## 🚀 New Features

- WholeGraph Feature Store for cuGraph-PyG and cuGraph-DGL ([#3874](https://github.com/rapidsai/cugraph/pull/3874)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- similarity notebook to compare link prediction algos ([#3868](https://github.com/rapidsai/cugraph/pull/3868)) [@acostadon](https://github.com/acostadon)
- adding dining preference dataset ([#3866](https://github.com/rapidsai/cugraph/pull/3866)) [@acostadon](https://github.com/acostadon)
- Integrate C++ Renumbering and Compression ([#3841](https://github.com/rapidsai/cugraph/pull/3841)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Sampling post processing functions to accelerate MFG creation. ([#3815](https://github.com/rapidsai/cugraph/pull/3815)) [@seunghwak](https://github.com/seunghwak)
- [REVIEW] Add Pure DGL Dataloading benchmark ([#3660](https://github.com/rapidsai/cugraph/pull/3660)) [@VibhuJawa](https://github.com/VibhuJawa)

## 🛠️ Improvements

- nx-cugraph: handle louvain with isolated nodes ([#3897](https://github.com/rapidsai/cugraph/pull/3897)) [@eriknw](https://github.com/eriknw)
- Pin `dask` and `distributed` for `23.10` release ([#3896](https://github.com/rapidsai/cugraph/pull/3896)) [@galipremsagar](https://github.com/galipremsagar)
- Updates the source build docs to include libcugraphops as a build prerequisite ([#3893](https://github.com/rapidsai/cugraph/pull/3893)) [@rlratzel](https://github.com/rlratzel)
- fixes force atlas to allow string as vertex names ([#3891](https://github.com/rapidsai/cugraph/pull/3891)) [@acostadon](https://github.com/acostadon)
- Integrate renumbering and compression to `cugraph-dgl` to accelerate MFG creation ([#3887](https://github.com/rapidsai/cugraph/pull/3887)) [@tingyu66](https://github.com/tingyu66)
- Enable weights for MG similarity algorithms ([#3879](https://github.com/rapidsai/cugraph/pull/3879)) [@jnke2016](https://github.com/jnke2016)
- cuGraph-PyG MFG Creation and Conversion ([#3873](https://github.com/rapidsai/cugraph/pull/3873)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update image names ([#3867](https://github.com/rapidsai/cugraph/pull/3867)) [@AyodeAwe](https://github.com/AyodeAwe)
- Update to clang 16.0.6. ([#3859](https://github.com/rapidsai/cugraph/pull/3859)) [@bdice](https://github.com/bdice)
- Updates to build and test `nx-cugraph` wheel as part of CI and nightly workflows ([#3852](https://github.com/rapidsai/cugraph/pull/3852)) [@rlratzel](https://github.com/rlratzel)
- Update `cugraph-dgl` conv layers to use improved graph class ([#3849](https://github.com/rapidsai/cugraph/pull/3849)) [@tingyu66](https://github.com/tingyu66)
- Add entry point to tell NetworkX about nx-cugraph without importing it. ([#3848](https://github.com/rapidsai/cugraph/pull/3848)) [@eriknw](https://github.com/eriknw)
- [IMP] Add ability to get batch size from the loader in cuGraph-PyG ([#3846](https://github.com/rapidsai/cugraph/pull/3846)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Refactor legacy k truss ([#3843](https://github.com/rapidsai/cugraph/pull/3843)) [@jnke2016](https://github.com/jnke2016)
- Use new `raft::compiled_static` targets ([#3842](https://github.com/rapidsai/cugraph/pull/3842)) [@divyegala](https://github.com/divyegala)
- Rename `cugraph-nx` to `nx-cugraph` ([#3840](https://github.com/rapidsai/cugraph/pull/3840)) [@eriknw](https://github.com/eriknw)
- Add cuGraph devcontainers ([#3838](https://github.com/rapidsai/cugraph/pull/3838)) [@trxcllnt](https://github.com/trxcllnt)
- Enable temporarily disabled MG tests ([#3837](https://github.com/rapidsai/cugraph/pull/3837)) [@naimnv](https://github.com/naimnv)
- Remove legacy betweenness centrality ([#3829](https://github.com/rapidsai/cugraph/pull/3829)) [@jnke2016](https://github.com/jnke2016)
- Use `copy-pr-bot` ([#3827](https://github.com/rapidsai/cugraph/pull/3827)) [@ajschmidt8](https://github.com/ajschmidt8)
- Update README.md ([#3826](https://github.com/rapidsai/cugraph/pull/3826)) [@lmeyerov](https://github.com/lmeyerov)
- Adding metadata getter methods to datasets API ([#3821](https://github.com/rapidsai/cugraph/pull/3821)) [@nv-rliu](https://github.com/nv-rliu)
- Unpin `dask` and `distributed` for `23.10` development ([#3818](https://github.com/rapidsai/cugraph/pull/3818)) [@galipremsagar](https://github.com/galipremsagar)
- Remove Deprecated Sampling Options ([#3816](https://github.com/rapidsai/cugraph/pull/3816)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [REVIEW] Cugraph dgl block improvements ([#3810](https://github.com/rapidsai/cugraph/pull/3810)) [@VibhuJawa](https://github.com/VibhuJawa)
- Simplify wheel build scripts and allow alphas of RAPIDS dependencies ([#3809](https://github.com/rapidsai/cugraph/pull/3809)) [@vyasr](https://github.com/vyasr)
- Allow cugraph-nx to run networkx tests for nx versions 3.0, 3.1, and 3.2 ([#3808](https://github.com/rapidsai/cugraph/pull/3808)) [@eriknw](https://github.com/eriknw)
- Add `louvain_communities` to cugraph-nx ([#3803](https://github.com/rapidsai/cugraph/pull/3803)) [@eriknw](https://github.com/eriknw)
- Adds missing copyright and license text to __init__.py package files ([#3799](https://github.com/rapidsai/cugraph/pull/3799)) [@rlratzel](https://github.com/rlratzel)
- cuGraph-PyG Loader Improvements ([#3795](https://github.com/rapidsai/cugraph/pull/3795)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adds updates to build wheel and conda packages for `cugraph-nx` ([#3793](https://github.com/rapidsai/cugraph/pull/3793)) [@rlratzel](https://github.com/rlratzel)
- Expose threshold in louvain ([#3792](https://github.com/rapidsai/cugraph/pull/3792)) [@ChuckHastings](https://github.com/ChuckHastings)
- Allow models to use a lightweight sparse structure ([#3782](https://github.com/rapidsai/cugraph/pull/3782)) [@tingyu66](https://github.com/tingyu66)
- Clean-up old testing conventions in `test_ecg.py` ([#3779](https://github.com/rapidsai/cugraph/pull/3779)) [@nv-rliu](https://github.com/nv-rliu)
- Calling `dataset.get_edgelist()` returns a copy of an edge list instead of global ([#3777](https://github.com/rapidsai/cugraph/pull/3777)) [@nv-rliu](https://github.com/nv-rliu)
- Update dgl benchmarks ([#3775](https://github.com/rapidsai/cugraph/pull/3775)) [@VibhuJawa](https://github.com/VibhuJawa)
- Forward-merge branch-23.08 to branch-23.10 ([#3774](https://github.com/rapidsai/cugraph/pull/3774)) [@nv-rliu](https://github.com/nv-rliu)
- Migrate upstream models to `cugraph-pyg` ([#3763](https://github.com/rapidsai/cugraph/pull/3763)) [@tingyu66](https://github.com/tingyu66)
- Branch 23.10 merge 23.08 ([#3743](https://github.com/rapidsai/cugraph/pull/3743)) [@vyasr](https://github.com/vyasr)
- Update to Cython 3.0.0 ([#3716](https://github.com/rapidsai/cugraph/pull/3716)) [@vyasr](https://github.com/vyasr)
- Testing util improvements and refactoring ([#3705](https://github.com/rapidsai/cugraph/pull/3705)) [@betochimas](https://github.com/betochimas)
- Add new cugraph-nx package (networkx backend using pylibcugraph) ([#3614](https://github.com/rapidsai/cugraph/pull/3614)) [@eriknw](https://github.com/eriknw)
- New mtmg API for integration ([#3521](https://github.com/rapidsai/cugraph/pull/3521)) [@ChuckHastings](https://github.com/ChuckHastings)

# cuGraph 23.08.00 (9 Aug 2023)

## 🚨 Breaking Changes

- Change the renumber_sampled_edgelist function behavior. ([#3762](https://github.com/rapidsai/cugraph/pull/3762)) [@seunghwak](https://github.com/seunghwak)
- PLC and Python Support for Sample-Side MFG Creation ([#3734](https://github.com/rapidsai/cugraph/pull/3734)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Stop using setup.py in build.sh ([#3704](https://github.com/rapidsai/cugraph/pull/3704)) [@vyasr](https://github.com/vyasr)
- Refactor edge betweenness centrality ([#3672](https://github.com/rapidsai/cugraph/pull/3672)) [@jnke2016](https://github.com/jnke2016)
- [FIX] Fix the hang in cuGraph Python Uniform Neighbor Sample, Add Logging to Bulk Sampler ([#3669](https://github.com/rapidsai/cugraph/pull/3669)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)

## 🐛 Bug Fixes

- Change the renumber_sampled_edgelist function behavior. ([#3762](https://github.com/rapidsai/cugraph/pull/3762)) [@seunghwak](https://github.com/seunghwak)
- Fix bug discovered in Jaccard testing ([#3758](https://github.com/rapidsai/cugraph/pull/3758)) [@ChuckHastings](https://github.com/ChuckHastings)
- fix inconsistent graph properties between the SG and the MG API ([#3757](https://github.com/rapidsai/cugraph/pull/3757)) [@jnke2016](https://github.com/jnke2016)
- Fixes options for `--pydevelop` to remove unneeded CWD path (&quot;.&quot;), restores use of `setup.py` temporarily for develop builds ([#3747](https://github.com/rapidsai/cugraph/pull/3747)) [@rlratzel](https://github.com/rlratzel)
- Fix sampling call parameters if compiled with -DNO_CUGRAPH_OPS ([#3729](https://github.com/rapidsai/cugraph/pull/3729)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix primitive bug discovered in MG edge betweenness centrality testing ([#3723](https://github.com/rapidsai/cugraph/pull/3723)) [@ChuckHastings](https://github.com/ChuckHastings)
- Reorder dependencies.yaml channels ([#3721](https://github.com/rapidsai/cugraph/pull/3721)) [@raydouglass](https://github.com/raydouglass)
- [BUG]   Fix namesapce to default_hash and hash_functions ([#3711](https://github.com/rapidsai/cugraph/pull/3711)) [@naimnv](https://github.com/naimnv)
- [BUG] Fix Bulk Sampling Test Issue ([#3701](https://github.com/rapidsai/cugraph/pull/3701)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Make `pylibcugraphops` optional imports in `cugraph-dgl` and `-pyg` ([#3693](https://github.com/rapidsai/cugraph/pull/3693)) [@tingyu66](https://github.com/tingyu66)
- [FIX] Rename `cugraph-ops` symbols (refactoring) and update GHA workflows to call pytest via `python -m pytest` ([#3688](https://github.com/rapidsai/cugraph/pull/3688)) [@naimnv](https://github.com/naimnv)
- [FIX] Fix the hang in cuGraph Python Uniform Neighbor Sample, Add Logging to Bulk Sampler ([#3669](https://github.com/rapidsai/cugraph/pull/3669)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- force atlas notebook changes to run in cugraph 23.08 container. ([#3656](https://github.com/rapidsai/cugraph/pull/3656)) [@acostadon](https://github.com/acostadon)

## 📖 Documentation

- this fixes github links in cugraph, cugraph-dgl and cugraph-pyg ([#3650](https://github.com/rapidsai/cugraph/pull/3650)) [@acostadon](https://github.com/acostadon)
- Fix minor typo in README.md ([#3636](https://github.com/rapidsai/cugraph/pull/3636)) [@akasper](https://github.com/akasper)
- Created landing spot for centrality and similarity algorithms ([#3620](https://github.com/rapidsai/cugraph/pull/3620)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Compute shortest distances between given sets of origins and destinations for large diameter graphs ([#3741](https://github.com/rapidsai/cugraph/pull/3741)) [@seunghwak](https://github.com/seunghwak)
- Update primitive to compute weighted Jaccard, Sorensen and Overlap similarity ([#3728](https://github.com/rapidsai/cugraph/pull/3728)) [@naimnv](https://github.com/naimnv)
- Add CUDA 12.0 conda environment. ([#3725](https://github.com/rapidsai/cugraph/pull/3725)) [@bdice](https://github.com/bdice)
- Renumber utility function for sampling output ([#3707](https://github.com/rapidsai/cugraph/pull/3707)) [@seunghwak](https://github.com/seunghwak)
- Integrate C++ Sampling Source Behavior Updates ([#3699](https://github.com/rapidsai/cugraph/pull/3699)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adds `fail_on_nonconvergence` option to `pagerank` to provide pagerank results even on non-convergence ([#3639](https://github.com/rapidsai/cugraph/pull/3639)) [@rlratzel](https://github.com/rlratzel)
- Add Benchmark for Bulk Sampling ([#3628](https://github.com/rapidsai/cugraph/pull/3628)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- cugraph: Build CUDA 12 packages ([#3456](https://github.com/rapidsai/cugraph/pull/3456)) [@vyasr](https://github.com/vyasr)

## 🛠️ Improvements

- Pin `dask` and `distributed` for `23.08` release ([#3761](https://github.com/rapidsai/cugraph/pull/3761)) [@galipremsagar](https://github.com/galipremsagar)
- Fix `build.yaml` workflow ([#3756](https://github.com/rapidsai/cugraph/pull/3756)) [@ajschmidt8](https://github.com/ajschmidt8)
- Support MFG creation on sampling gpus for cugraph dgl ([#3742](https://github.com/rapidsai/cugraph/pull/3742)) [@VibhuJawa](https://github.com/VibhuJawa)
- PLC and Python Support for Sample-Side MFG Creation ([#3734](https://github.com/rapidsai/cugraph/pull/3734)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Switch to new wheel building pipeline ([#3731](https://github.com/rapidsai/cugraph/pull/3731)) [@vyasr](https://github.com/vyasr)
- Remove RAFT specialization. ([#3727](https://github.com/rapidsai/cugraph/pull/3727)) [@bdice](https://github.com/bdice)
- C API for renumbering the samples ([#3724](https://github.com/rapidsai/cugraph/pull/3724)) [@ChuckHastings](https://github.com/ChuckHastings)
- Only run cugraph conda CI for CUDA 11. ([#3713](https://github.com/rapidsai/cugraph/pull/3713)) [@bdice](https://github.com/bdice)
- Promote `Datasets` to stable and clean-up unit tests ([#3712](https://github.com/rapidsai/cugraph/pull/3712)) [@nv-rliu](https://github.com/nv-rliu)
- [BUG] Unsupported graph for similiarity algos ([#3710](https://github.com/rapidsai/cugraph/pull/3710)) [@jnke2016](https://github.com/jnke2016)
- Stop using setup.py in build.sh ([#3704](https://github.com/rapidsai/cugraph/pull/3704)) [@vyasr](https://github.com/vyasr)
- [WIP] Make edge ids optional ([#3702](https://github.com/rapidsai/cugraph/pull/3702)) [@VibhuJawa](https://github.com/VibhuJawa)
- Use rapids-cmake testing to run tests in parallel ([#3697](https://github.com/rapidsai/cugraph/pull/3697)) [@robertmaynard](https://github.com/robertmaynard)
- Sampling modifications to support PyG and DGL options ([#3696](https://github.com/rapidsai/cugraph/pull/3696)) [@ChuckHastings](https://github.com/ChuckHastings)
- Include cuCollection public header for hash functions ([#3694](https://github.com/rapidsai/cugraph/pull/3694)) [@seunghwak](https://github.com/seunghwak)
- Refactor edge betweenness centrality ([#3672](https://github.com/rapidsai/cugraph/pull/3672)) [@jnke2016](https://github.com/jnke2016)
- Refactor RMAT ([#3662](https://github.com/rapidsai/cugraph/pull/3662)) [@jnke2016](https://github.com/jnke2016)
- [REVIEW] Optimize bulk sampling ([#3661](https://github.com/rapidsai/cugraph/pull/3661)) [@VibhuJawa](https://github.com/VibhuJawa)
- Update to CMake 3.26.4 ([#3648](https://github.com/rapidsai/cugraph/pull/3648)) [@vyasr](https://github.com/vyasr)
- Optimize cugraph-dgl MFG creation ([#3646](https://github.com/rapidsai/cugraph/pull/3646)) [@VibhuJawa](https://github.com/VibhuJawa)
- use rapids-upload-docs script ([#3640](https://github.com/rapidsai/cugraph/pull/3640)) [@AyodeAwe](https://github.com/AyodeAwe)
- Fix dependency versions for `23.08` ([#3638](https://github.com/rapidsai/cugraph/pull/3638)) [@ajschmidt8](https://github.com/ajschmidt8)
- Unpin `dask` and `distributed` for development ([#3634](https://github.com/rapidsai/cugraph/pull/3634)) [@galipremsagar](https://github.com/galipremsagar)
- Remove documentation build scripts for Jenkins ([#3627](https://github.com/rapidsai/cugraph/pull/3627)) [@ajschmidt8](https://github.com/ajschmidt8)
- Unpin scikit-build upper bound ([#3609](https://github.com/rapidsai/cugraph/pull/3609)) [@vyasr](https://github.com/vyasr)
- Implement C++ Edge Betweenness Centrality ([#3602](https://github.com/rapidsai/cugraph/pull/3602)) [@ChuckHastings](https://github.com/ChuckHastings)

# cuGraph 23.06.00 (7 Jun 2023)

## 🚨 Breaking Changes

- [BUG] Fix Incorrect File Selection in cuGraph-PyG Loader ([#3599](https://github.com/rapidsai/cugraph/pull/3599)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Remove legacy leiden ([#3581](https://github.com/rapidsai/cugraph/pull/3581)) [@ChuckHastings](https://github.com/ChuckHastings)
- [IMP] Match Default PyG Hop ID Behavior in cuGraph-PyG ([#3565](https://github.com/rapidsai/cugraph/pull/3565)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [IMP] Sample with Offsets in the Bulk Sampler ([#3524](https://github.com/rapidsai/cugraph/pull/3524)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Dropping Python 3.8 ([#3505](https://github.com/rapidsai/cugraph/pull/3505)) [@divyegala](https://github.com/divyegala)
- Remove legacy renumber and shuffle calls from cython.cu ([#3467](https://github.com/rapidsai/cugraph/pull/3467)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy implementation of induce subgraph ([#3464](https://github.com/rapidsai/cugraph/pull/3464)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🐛 Bug Fixes

- Fix MG Test Failing due to Removal of np.float ([#3621](https://github.com/rapidsai/cugraph/pull/3621)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- fix logic for shuffling results ([#3619](https://github.com/rapidsai/cugraph/pull/3619)) [@ChuckHastings](https://github.com/ChuckHastings)
- [BUG] Fix Calls to cudf.DataFrame/Series.unique that relied on old behavior ([#3616](https://github.com/rapidsai/cugraph/pull/3616)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- correct dgl version in `cugraph-dgl` conda recipe ([#3612](https://github.com/rapidsai/cugraph/pull/3612)) [@tingyu66](https://github.com/tingyu66)
- [BUG] Fix Issue in cuGraph-PyG Tests Blocking CI ([#3607](https://github.com/rapidsai/cugraph/pull/3607)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [BUG] Critical: Fix cuGraph-PyG Edge Index Renumbering for Single-Edge Graphs ([#3605](https://github.com/rapidsai/cugraph/pull/3605)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [BUG] Skip Empty Partitions in Bulk Sample Writing ([#3600](https://github.com/rapidsai/cugraph/pull/3600)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [BUG] Fix Incorrect File Selection in cuGraph-PyG Loader ([#3599](https://github.com/rapidsai/cugraph/pull/3599)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix SSSP bug ([#3597](https://github.com/rapidsai/cugraph/pull/3597)) [@jnke2016](https://github.com/jnke2016)
- update cudf column constructor calls ([#3592](https://github.com/rapidsai/cugraph/pull/3592)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix one more path to cugraphops in build workflow ([#3554](https://github.com/rapidsai/cugraph/pull/3554)) [@vyasr](https://github.com/vyasr)
- Fix path to cugraphops in build workflow ([#3547](https://github.com/rapidsai/cugraph/pull/3547)) [@vyasr](https://github.com/vyasr)
- Update dgl APIs for v1.1.0 ([#3546](https://github.com/rapidsai/cugraph/pull/3546)) [@tingyu66](https://github.com/tingyu66)
- Pin to scikit-build&lt;17.2 ([#3538](https://github.com/rapidsai/cugraph/pull/3538)) [@vyasr](https://github.com/vyasr)
- Correct results from sampling when grouping batches on specific GPUs ([#3517](https://github.com/rapidsai/cugraph/pull/3517)) [@ChuckHastings](https://github.com/ChuckHastings)
- [FIX] Match the PyG API for Node Input to the Loader ([#3514](https://github.com/rapidsai/cugraph/pull/3514)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Correct MG Leiden and SCC tests ([#3509](https://github.com/rapidsai/cugraph/pull/3509)) [@ChuckHastings](https://github.com/ChuckHastings)
- per_v_transform_reduce_incoming|outgoing_e bug fix (when we&#39;re using (key, value) pairs to store edge src|dst property values) ([#3508](https://github.com/rapidsai/cugraph/pull/3508)) [@seunghwak](https://github.com/seunghwak)
- Updates to allow python benchmarks to run on additional datasets by default ([#3506](https://github.com/rapidsai/cugraph/pull/3506)) [@rlratzel](https://github.com/rlratzel)
- [BUG] Fix Intermittent Error when Converting cuDF DataFrame to Tensor by Converting to cuPy Array First ([#3498](https://github.com/rapidsai/cugraph/pull/3498)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [FIX] Update cugraph-PyG Dependencies to include cuGraph ([#3497](https://github.com/rapidsai/cugraph/pull/3497)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix graph_properties_t&#39;s members order ([#3484](https://github.com/rapidsai/cugraph/pull/3484)) [@naimnv](https://github.com/naimnv)
- Fix issue with latest rapids-make ([#3481](https://github.com/rapidsai/cugraph/pull/3481)) [@ChuckHastings](https://github.com/ChuckHastings)
- Branch 23.06 Fix Forward Merge ([#3462](https://github.com/rapidsai/cugraph/pull/3462)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update raft dependency to 23.06 ([#3410](https://github.com/rapidsai/cugraph/pull/3410)) [@ChuckHastings](https://github.com/ChuckHastings)

## 📖 Documentation

- updated cugraph Demo notebooks for 23.06 ([#3558](https://github.com/rapidsai/cugraph/pull/3558)) [@acostadon](https://github.com/acostadon)
- cugraph-ops license ([#3553](https://github.com/rapidsai/cugraph/pull/3553)) [@BradReesWork](https://github.com/BradReesWork)
- Notebook clean-up and run verification ([#3551](https://github.com/rapidsai/cugraph/pull/3551)) [@acostadon](https://github.com/acostadon)
- Updates contributing steps to add copyright and license text inclusion instruction ([#3519](https://github.com/rapidsai/cugraph/pull/3519)) [@rlratzel](https://github.com/rlratzel)
- Fixed notebook links in algorithm and cugraph notebook pages ([#3515](https://github.com/rapidsai/cugraph/pull/3515)) [@acostadon](https://github.com/acostadon)
- adding cugraph-ops ([#3488](https://github.com/rapidsai/cugraph/pull/3488)) [@BradReesWork](https://github.com/BradReesWork)
- Sphinx updates ([#3468](https://github.com/rapidsai/cugraph/pull/3468)) [@BradReesWork](https://github.com/BradReesWork)

## 🚀 New Features

- [REVIEW] Add MNMG with training ([#3603](https://github.com/rapidsai/cugraph/pull/3603)) [@VibhuJawa](https://github.com/VibhuJawa)
- MG Leiden and MG MIS ([#3582](https://github.com/rapidsai/cugraph/pull/3582)) [@naimnv](https://github.com/naimnv)
- graph primitive transform_e ([#3548](https://github.com/rapidsai/cugraph/pull/3548)) [@seunghwak](https://github.com/seunghwak)
- Support CUDA 12.0 for pip wheels ([#3544](https://github.com/rapidsai/cugraph/pull/3544)) [@divyegala](https://github.com/divyegala)
- Updates pytest benchmarks to use synthetic data and multi-GPUs ([#3540](https://github.com/rapidsai/cugraph/pull/3540)) [@rlratzel](https://github.com/rlratzel)
- Enable edge masking ([#3522](https://github.com/rapidsai/cugraph/pull/3522)) [@seunghwak](https://github.com/seunghwak)
- [REVIEW] Profile graph creation runtime and memory footprint ([#3518](https://github.com/rapidsai/cugraph/pull/3518)) [@VibhuJawa](https://github.com/VibhuJawa)
- Bipartite R-mat graph generation. ([#3512](https://github.com/rapidsai/cugraph/pull/3512)) [@seunghwak](https://github.com/seunghwak)
- Dropping Python 3.8 ([#3505](https://github.com/rapidsai/cugraph/pull/3505)) [@divyegala](https://github.com/divyegala)
- Creates Notebook that runs Multi-GPU versions of Jaccard, Sorenson and overlap. ([#3504](https://github.com/rapidsai/cugraph/pull/3504)) [@acostadon](https://github.com/acostadon)
- [cugraph-dgl] Add support for bipartite node features and optional edge features in GATConv ([#3503](https://github.com/rapidsai/cugraph/pull/3503)) [@tingyu66](https://github.com/tingyu66)
- [cugraph-dgl] Add TransformerConv ([#3501](https://github.com/rapidsai/cugraph/pull/3501)) [@tingyu66](https://github.com/tingyu66)
- [cugraph-pyg] Add TransformerConv and support for bipartite node features in GATConv ([#3489](https://github.com/rapidsai/cugraph/pull/3489)) [@tingyu66](https://github.com/tingyu66)
- Branch 23.06 resolve merge conflict for forward merge ([#3409](https://github.com/rapidsai/cugraph/pull/3409)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Refactor Leiden ([#3327](https://github.com/rapidsai/cugraph/pull/3327)) [@jnke2016](https://github.com/jnke2016)

## 🛠️ Improvements

- Refresh requirements ([#3622](https://github.com/rapidsai/cugraph/pull/3622)) [@jakirkham](https://github.com/jakirkham)
- Pr3266 continue (optional arg for weight attribute for Nx graphs in `sssp`) ([#3611](https://github.com/rapidsai/cugraph/pull/3611)) [@eriknw](https://github.com/eriknw)
- Enables MG python tests using a single-GPU LocalCUDACluster in CI ([#3596](https://github.com/rapidsai/cugraph/pull/3596)) [@rlratzel](https://github.com/rlratzel)
- UVM notebook update and add tracker for notebooks to readme ([#3595](https://github.com/rapidsai/cugraph/pull/3595)) [@acostadon](https://github.com/acostadon)
- [REVIEW]  Skip adding edge types, edge weights ([#3583](https://github.com/rapidsai/cugraph/pull/3583)) [@VibhuJawa](https://github.com/VibhuJawa)
- Remove legacy leiden ([#3581](https://github.com/rapidsai/cugraph/pull/3581)) [@ChuckHastings](https://github.com/ChuckHastings)
- run docs nightly too ([#3568](https://github.com/rapidsai/cugraph/pull/3568)) [@AyodeAwe](https://github.com/AyodeAwe)
- include hop as part of the sort criteria for sampling results ([#3567](https://github.com/rapidsai/cugraph/pull/3567)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add MG python implementation of Leiden ([#3566](https://github.com/rapidsai/cugraph/pull/3566)) [@jnke2016](https://github.com/jnke2016)
- [IMP] Match Default PyG Hop ID Behavior in cuGraph-PyG ([#3565](https://github.com/rapidsai/cugraph/pull/3565)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Switch back to using primary shared-action-workflows branch ([#3562](https://github.com/rapidsai/cugraph/pull/3562)) [@vyasr](https://github.com/vyasr)
- removed deprecated calls and modified demo notebooks to run with 23.06 ([#3561](https://github.com/rapidsai/cugraph/pull/3561)) [@acostadon](https://github.com/acostadon)
- add unit test for checking is_symmetric is valid, update documentatio… ([#3559](https://github.com/rapidsai/cugraph/pull/3559)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update recipes to GTest version &gt;=1.13.0 ([#3549](https://github.com/rapidsai/cugraph/pull/3549)) [@bdice](https://github.com/bdice)
- Improve memory footprint and performance of graph creation ([#3542](https://github.com/rapidsai/cugraph/pull/3542)) [@VibhuJawa](https://github.com/VibhuJawa)
- Update cupy dependency ([#3539](https://github.com/rapidsai/cugraph/pull/3539)) [@vyasr](https://github.com/vyasr)
- Perform expensive edge list check in create_graph_from_edgelist() ([#3533](https://github.com/rapidsai/cugraph/pull/3533)) [@seunghwak](https://github.com/seunghwak)
- Enable sccache hits from local builds ([#3526](https://github.com/rapidsai/cugraph/pull/3526)) [@AyodeAwe](https://github.com/AyodeAwe)
- Build wheels using new single image workflow ([#3525](https://github.com/rapidsai/cugraph/pull/3525)) [@vyasr](https://github.com/vyasr)
- [IMP] Sample with Offsets in the Bulk Sampler ([#3524](https://github.com/rapidsai/cugraph/pull/3524)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Revert shared-action-workflows pin ([#3523](https://github.com/rapidsai/cugraph/pull/3523)) [@divyegala](https://github.com/divyegala)
- [FIX] fix cugraphops namespace ([#3520](https://github.com/rapidsai/cugraph/pull/3520)) [@stadlmax](https://github.com/stadlmax)
- Add support in C API for handling unweighted graphs in algorithms that expect weights ([#3513](https://github.com/rapidsai/cugraph/pull/3513)) [@ChuckHastings](https://github.com/ChuckHastings)
- Changes to support gtest version 1.11 ([#3511](https://github.com/rapidsai/cugraph/pull/3511)) [@ChuckHastings](https://github.com/ChuckHastings)
- update docs ([#3510](https://github.com/rapidsai/cugraph/pull/3510)) [@BradReesWork](https://github.com/BradReesWork)
- Remove usage of rapids-get-rapids-version-from-git ([#3502](https://github.com/rapidsai/cugraph/pull/3502)) [@jjacobelli](https://github.com/jjacobelli)
- Remove Dummy Edge Weights, Support Specifying Edge Ids/Edge Types/Weights Separately ([#3495](https://github.com/rapidsai/cugraph/pull/3495)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- [ENH] Add missing include of thrust/optional.h ([#3493](https://github.com/rapidsai/cugraph/pull/3493)) [@ahendriksen](https://github.com/ahendriksen)
- Remove wheel pytest verbosity ([#3492](https://github.com/rapidsai/cugraph/pull/3492)) [@sevagh](https://github.com/sevagh)
- Update clang-format to 16.0.1. ([#3485](https://github.com/rapidsai/cugraph/pull/3485)) [@bdice](https://github.com/bdice)
- Use ARC V2 self-hosted runners for GPU jobs ([#3483](https://github.com/rapidsai/cugraph/pull/3483)) [@jjacobelli](https://github.com/jjacobelli)
- packed bool specialization to store edge endpoint|edge properties ([#3482](https://github.com/rapidsai/cugraph/pull/3482)) [@seunghwak](https://github.com/seunghwak)
- Remove legacy renumber and shuffle calls from cython.cu ([#3467](https://github.com/rapidsai/cugraph/pull/3467)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy implementation of induce subgraph ([#3464](https://github.com/rapidsai/cugraph/pull/3464)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove uses-setup-env-vars ([#3463](https://github.com/rapidsai/cugraph/pull/3463)) [@vyasr](https://github.com/vyasr)
- Optimize random walks ([#3460](https://github.com/rapidsai/cugraph/pull/3460)) [@jnke2016](https://github.com/jnke2016)
- Update select_random_vertices to sample from a given distributed set or from (0, V] ([#3455](https://github.com/rapidsai/cugraph/pull/3455)) [@naimnv](https://github.com/naimnv)

# cuGraph 23.04.00 (6 Apr 2023)

## 🚨 Breaking Changes

- Pin `dask` and `distributed` for release ([#3427](https://github.com/rapidsai/cugraph/pull/3427)) [@galipremsagar](https://github.com/galipremsagar)
- Use Correct Searchsorted Function and Drop cupy from CuGraphStore in cugraph-pyg ([#3382](https://github.com/rapidsai/cugraph/pull/3382)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- New PyG End-to-End Examples ([#3326](https://github.com/rapidsai/cugraph/pull/3326)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update cugraph-pyg Recipe and CI Script ([#3288](https://github.com/rapidsai/cugraph/pull/3288)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- remove legacy WCC code ([#3283](https://github.com/rapidsai/cugraph/pull/3283)) [@ChuckHastings](https://github.com/ChuckHastings)
- API improvements for end-to-end MG sampling performance ([#3269](https://github.com/rapidsai/cugraph/pull/3269)) [@ChuckHastings](https://github.com/ChuckHastings)
- Cleanup obsolete visitor code ([#3268](https://github.com/rapidsai/cugraph/pull/3268)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy sampling implementation, no longer used ([#3252](https://github.com/rapidsai/cugraph/pull/3252)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy mg bfs ([#3250](https://github.com/rapidsai/cugraph/pull/3250)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy two_hop_neighbors function ([#3248](https://github.com/rapidsai/cugraph/pull/3248)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy C++ code for k-core algorithms ([#3246](https://github.com/rapidsai/cugraph/pull/3246)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🐛 Bug Fixes

- Support Minor Releases of PyG ([#3422](https://github.com/rapidsai/cugraph/pull/3422)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Critical: Force cudf.concat when passing in a cudf Series to MG Uniform Neighbor Sample ([#3416](https://github.com/rapidsai/cugraph/pull/3416)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add back deleted version attribute ([#3411](https://github.com/rapidsai/cugraph/pull/3411)) [@vyasr](https://github.com/vyasr)
- Reindex Start Vertices and Batch Ids Prior to Sampling Call ([#3393](https://github.com/rapidsai/cugraph/pull/3393)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Replace CUDA_TRY with RAFT_CUDA_TRY ([#3389](https://github.com/rapidsai/cugraph/pull/3389)) [@naimnv](https://github.com/naimnv)
- Use Correct Searchsorted Function and Drop cupy from CuGraphStore in cugraph-pyg ([#3382](https://github.com/rapidsai/cugraph/pull/3382)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Properly handle dask change ([#3361](https://github.com/rapidsai/cugraph/pull/3361)) [@jnke2016](https://github.com/jnke2016)
- Missing indentation leading to an UnboundedLocalError ([#3354](https://github.com/rapidsai/cugraph/pull/3354)) [@AmroAlJundi](https://github.com/AmroAlJundi)
- Remove MANIFEST.in use auto-generated one for sdists and package_data for wheels ([#3342](https://github.com/rapidsai/cugraph/pull/3342)) [@vyasr](https://github.com/vyasr)
- Remove unused RAFT import causing `ImportError` ([#3306](https://github.com/rapidsai/cugraph/pull/3306)) [@jnke2016](https://github.com/jnke2016)
- Add missing cugraph-ops conditional ([#3270](https://github.com/rapidsai/cugraph/pull/3270)) [@vyasr](https://github.com/vyasr)
- Bug fix to BulkSampler ([#3249](https://github.com/rapidsai/cugraph/pull/3249)) [@VibhuJawa](https://github.com/VibhuJawa)
- Bug Fixes to DGL Dataloader ([#3247](https://github.com/rapidsai/cugraph/pull/3247)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix `libraft-distance` version in `23.04` ([#3241](https://github.com/rapidsai/cugraph/pull/3241)) [@galipremsagar](https://github.com/galipremsagar)
- Fix Edge case in Bulk Sampler ([#3229](https://github.com/rapidsai/cugraph/pull/3229)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix libcugraph debug build warnings/errors ([#3214](https://github.com/rapidsai/cugraph/pull/3214)) [@seunghwak](https://github.com/seunghwak)

## 📖 Documentation

- New cugraph site structure ([#3343](https://github.com/rapidsai/cugraph/pull/3343)) [@acostadon](https://github.com/acostadon)
- docs: Typo on Leiden docstring ([#3329](https://github.com/rapidsai/cugraph/pull/3329)) [@lvxhnat](https://github.com/lvxhnat)
- Changed docs to reflect need for undirected graph in wcc algo ([#3322](https://github.com/rapidsai/cugraph/pull/3322)) [@acostadon](https://github.com/acostadon)
- docs: RMAT doc string typo ([#3308](https://github.com/rapidsai/cugraph/pull/3308)) [@ArturKasymov](https://github.com/ArturKasymov)
- Doc fix and change to Louvain notebook ([#3224](https://github.com/rapidsai/cugraph/pull/3224)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Allow adding data to PropertyGraph that already has indices set ([#3175](https://github.com/rapidsai/cugraph/pull/3175)) [@eriknw](https://github.com/eriknw)
- SG tested Leiden ([#2980](https://github.com/rapidsai/cugraph/pull/2980)) [@naimnv](https://github.com/naimnv)

## 🛠️ Improvements

- Pin `dask` and `distributed` for release ([#3427](https://github.com/rapidsai/cugraph/pull/3427)) [@galipremsagar](https://github.com/galipremsagar)
- Doc Updates ([#3418](https://github.com/rapidsai/cugraph/pull/3418)) [@BradReesWork](https://github.com/BradReesWork)
- Pin cupy in wheel tests to supported versions ([#3400](https://github.com/rapidsai/cugraph/pull/3400)) [@vyasr](https://github.com/vyasr)
- Add MG implementation of induced subgraph ([#3391](https://github.com/rapidsai/cugraph/pull/3391)) [@jnke2016](https://github.com/jnke2016)
- Properly retrieve the dask worker from client calls ([#3379](https://github.com/rapidsai/cugraph/pull/3379)) [@jnke2016](https://github.com/jnke2016)
- MG C++ test updates ([#3371](https://github.com/rapidsai/cugraph/pull/3371)) [@seunghwak](https://github.com/seunghwak)
- update conv layers in cugraph-dgl for pylibcugraphops 23.04 ([#3360](https://github.com/rapidsai/cugraph/pull/3360)) [@tingyu66](https://github.com/tingyu66)
- Generate pyproject dependencies using dfg ([#3355](https://github.com/rapidsai/cugraph/pull/3355)) [@vyasr](https://github.com/vyasr)
- Fix `PropertyGraph.renumber_*_by_type` with only default types ([#3352](https://github.com/rapidsai/cugraph/pull/3352)) [@eriknw](https://github.com/eriknw)
- Stop setting package version attribute in wheels ([#3350](https://github.com/rapidsai/cugraph/pull/3350)) [@vyasr](https://github.com/vyasr)
- Create a subgraph as a PropertyGraph via `extract_subgraph` ([#3349](https://github.com/rapidsai/cugraph/pull/3349)) [@eriknw](https://github.com/eriknw)
- Updating cugraph to use consolidated libraft target ([#3348](https://github.com/rapidsai/cugraph/pull/3348)) [@cjnolet](https://github.com/cjnolet)
- Random vertex sampling utility function for C++ tests ([#3347](https://github.com/rapidsai/cugraph/pull/3347)) [@seunghwak](https://github.com/seunghwak)
- Add c api for several legacy algorithms ([#3346](https://github.com/rapidsai/cugraph/pull/3346)) [@ChuckHastings](https://github.com/ChuckHastings)
- elementwise_min|max reduction op ([#3341](https://github.com/rapidsai/cugraph/pull/3341)) [@seunghwak](https://github.com/seunghwak)
- New PyG End-to-End Examples ([#3326](https://github.com/rapidsai/cugraph/pull/3326)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Pass `AWS_SESSION_TOKEN` and `SCCACHE_S3_USE_SSL` vars to conda build ([#3324](https://github.com/rapidsai/cugraph/pull/3324)) [@ajschmidt8](https://github.com/ajschmidt8)
- Update extract_if_e to extract_transform_e ([#3323](https://github.com/rapidsai/cugraph/pull/3323)) [@seunghwak](https://github.com/seunghwak)
- Update aarch64 to GCC 11 ([#3319](https://github.com/rapidsai/cugraph/pull/3319)) [@bdice](https://github.com/bdice)
- Migrate as much as possible to pyproject.toml ([#3317](https://github.com/rapidsai/cugraph/pull/3317)) [@vyasr](https://github.com/vyasr)
- Add CI to cugraph_dgl ([#3312](https://github.com/rapidsai/cugraph/pull/3312)) [@VibhuJawa](https://github.com/VibhuJawa)
- Update to GCC 11 ([#3307](https://github.com/rapidsai/cugraph/pull/3307)) [@bdice](https://github.com/bdice)
- Update datasets download URL ([#3305](https://github.com/rapidsai/cugraph/pull/3305)) [@jjacobelli](https://github.com/jjacobelli)
- Adapt to rapidsai/rmm#1221 which moves allocator callbacks ([#3300](https://github.com/rapidsai/cugraph/pull/3300)) [@wence-](https://github.com/wence-)
- Update datasets download URL ([#3299](https://github.com/rapidsai/cugraph/pull/3299)) [@jjacobelli](https://github.com/jjacobelli)
- Stop using versioneer to manage versions ([#3298](https://github.com/rapidsai/cugraph/pull/3298)) [@vyasr](https://github.com/vyasr)
- Disable dataset downloads in ARM smoke tests. ([#3295](https://github.com/rapidsai/cugraph/pull/3295)) [@bdice](https://github.com/bdice)
- Add dfg as a pre-commit hook. ([#3294](https://github.com/rapidsai/cugraph/pull/3294)) [@vyasr](https://github.com/vyasr)
- Refactoring tests ([#3292](https://github.com/rapidsai/cugraph/pull/3292)) [@BradReesWork](https://github.com/BradReesWork)
- Remove dead-code from cugraph-dgl ([#3291](https://github.com/rapidsai/cugraph/pull/3291)) [@VibhuJawa](https://github.com/VibhuJawa)
- Update cuGraph-PyG Tests and Support Loading Saved Bulk Samples ([#3289](https://github.com/rapidsai/cugraph/pull/3289)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update cugraph-pyg Recipe and CI Script ([#3288](https://github.com/rapidsai/cugraph/pull/3288)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Define and implement C API for RMAT generators ([#3285](https://github.com/rapidsai/cugraph/pull/3285)) [@ChuckHastings](https://github.com/ChuckHastings)
- Flexible mapping between graph 2D partitioning and GPU 2D partitioning. ([#3284](https://github.com/rapidsai/cugraph/pull/3284)) [@seunghwak](https://github.com/seunghwak)
- remove legacy WCC code ([#3283](https://github.com/rapidsai/cugraph/pull/3283)) [@ChuckHastings](https://github.com/ChuckHastings)
- API improvements for end-to-end MG sampling performance ([#3269](https://github.com/rapidsai/cugraph/pull/3269)) [@ChuckHastings](https://github.com/ChuckHastings)
- Cleanup obsolete visitor code ([#3268](https://github.com/rapidsai/cugraph/pull/3268)) [@ChuckHastings](https://github.com/ChuckHastings)
- Download datasets in ARM wheel tests. ([#3267](https://github.com/rapidsai/cugraph/pull/3267)) [@bdice](https://github.com/bdice)
- Remove cublas from the link dependencies ([#3265](https://github.com/rapidsai/cugraph/pull/3265)) [@ChuckHastings](https://github.com/ChuckHastings)
- Reduce error handling verbosity in CI tests scripts ([#3258](https://github.com/rapidsai/cugraph/pull/3258)) [@AjayThorve](https://github.com/AjayThorve)
- Bump pinned pip wheel deps to 23.4 ([#3253](https://github.com/rapidsai/cugraph/pull/3253)) [@sevagh](https://github.com/sevagh)
- Remove legacy sampling implementation, no longer used ([#3252](https://github.com/rapidsai/cugraph/pull/3252)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update shared workflow branches ([#3251](https://github.com/rapidsai/cugraph/pull/3251)) [@ajschmidt8](https://github.com/ajschmidt8)
- Remove legacy mg bfs ([#3250](https://github.com/rapidsai/cugraph/pull/3250)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy two_hop_neighbors function ([#3248](https://github.com/rapidsai/cugraph/pull/3248)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy C++ code for k-core algorithms ([#3246](https://github.com/rapidsai/cugraph/pull/3246)) [@ChuckHastings](https://github.com/ChuckHastings)
- Unpin `dask` and `distributed` for development ([#3243](https://github.com/rapidsai/cugraph/pull/3243)) [@galipremsagar](https://github.com/galipremsagar)
- Remove gpuCI scripts. ([#3242](https://github.com/rapidsai/cugraph/pull/3242)) [@bdice](https://github.com/bdice)
- Resolve auto merger ([#3240](https://github.com/rapidsai/cugraph/pull/3240)) [@galipremsagar](https://github.com/galipremsagar)
- Uniform sampling code cleanup and minor performance tuning ([#3238](https://github.com/rapidsai/cugraph/pull/3238)) [@seunghwak](https://github.com/seunghwak)
- Minor code clean-up ([#3237](https://github.com/rapidsai/cugraph/pull/3237)) [@seunghwak](https://github.com/seunghwak)
- Move date to build string in `conda` recipe ([#3222](https://github.com/rapidsai/cugraph/pull/3222)) [@ajschmidt8](https://github.com/ajschmidt8)
- Multi-trainers cugraph-DGL examples ([#3212](https://github.com/rapidsai/cugraph/pull/3212)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix merge conflicts ([#3183](https://github.com/rapidsai/cugraph/pull/3183)) [@ajschmidt8](https://github.com/ajschmidt8)
- Performance tuning the sampling primitive for multi-node multi-GPU systems. ([#3169](https://github.com/rapidsai/cugraph/pull/3169)) [@seunghwak](https://github.com/seunghwak)
- Initial implementation of the Leiden C API ([#3165](https://github.com/rapidsai/cugraph/pull/3165)) [@ChuckHastings](https://github.com/ChuckHastings)
- Implement Vertex betweenness centrality ([#3160](https://github.com/rapidsai/cugraph/pull/3160)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add docs build job ([#3157](https://github.com/rapidsai/cugraph/pull/3157)) [@AyodeAwe](https://github.com/AyodeAwe)
- Refactor betweenness centrality ([#2971](https://github.com/rapidsai/cugraph/pull/2971)) [@jnke2016](https://github.com/jnke2016)
- Remove legacy renumbering ([#2949](https://github.com/rapidsai/cugraph/pull/2949)) [@jnke2016](https://github.com/jnke2016)
- Graph sage example ([#2925](https://github.com/rapidsai/cugraph/pull/2925)) [@VibhuJawa](https://github.com/VibhuJawa)

# cuGraph 23.02.00 (9 Feb 2023)

## 🚨 Breaking Changes

- Pin `dask` and `distributed` for release ([#3232](https://github.com/rapidsai/cugraph/pull/3232)) [@galipremsagar](https://github.com/galipremsagar)
- Replace PropertyGraph in cugraph-PyG with FeatureStore ([#3159](https://github.com/rapidsai/cugraph/pull/3159)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Remove CGS from cuGraph-PyG ([#3155](https://github.com/rapidsai/cugraph/pull/3155)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update cugraph_dgl to use the new FeatureStore ([#3143](https://github.com/rapidsai/cugraph/pull/3143)) [@VibhuJawa](https://github.com/VibhuJawa)
- Implement New Sampling API in Python ([#3082](https://github.com/rapidsai/cugraph/pull/3082)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adds parameterized benchmarks for `uniform_neighbor_sampling`, updates `benchmarks` dir for future additions ([#3048](https://github.com/rapidsai/cugraph/pull/3048)) [@rlratzel](https://github.com/rlratzel)

## 🐛 Bug Fixes

- Import handle from core ([#3190](https://github.com/rapidsai/cugraph/pull/3190)) [@vyasr](https://github.com/vyasr)
- Pin gcc to 9.x. ([#3174](https://github.com/rapidsai/cugraph/pull/3174)) [@vyasr](https://github.com/vyasr)
- Fixes devices vector alloc to fix seg fault, removes unused RAFT code in PLC, re-enables full CI testing ([#3167](https://github.com/rapidsai/cugraph/pull/3167)) [@rlratzel](https://github.com/rlratzel)
- TEMPORARILY allows python and notebook tests that return exit code 139 to pass. ([#3132](https://github.com/rapidsai/cugraph/pull/3132)) [@rlratzel](https://github.com/rlratzel)
- Bug fix in the C++ CSV file reader (used in C++ testing only). ([#3055](https://github.com/rapidsai/cugraph/pull/3055)) [@seunghwak](https://github.com/seunghwak)

## 📖 Documentation

- Create a notebook comparing nx and cuGraph using synthetic data ([#3135](https://github.com/rapidsai/cugraph/pull/3135)) [@acostadon](https://github.com/acostadon)
- Add API&#39;s for dgl, pyg, cugraph service (server and client) to sphinx ([#3075](https://github.com/rapidsai/cugraph/pull/3075)) [@acostadon](https://github.com/acostadon)
- redo cuGraph main docs ([#3060](https://github.com/rapidsai/cugraph/pull/3060)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Bulk Loading Support for cuGraph-PyG ([#3170](https://github.com/rapidsai/cugraph/pull/3170)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Feature storage ([#3139](https://github.com/rapidsai/cugraph/pull/3139)) [@VibhuJawa](https://github.com/VibhuJawa)
- Add `RelGraphConv`, `GATConv` and `SAGEConv` models to `cugraph_dgl` ([#3131](https://github.com/rapidsai/cugraph/pull/3131)) [@tingyu66](https://github.com/tingyu66)
- Created notebook for running louvain algorithm on a Multi-GPU Property Graph ([#3130](https://github.com/rapidsai/cugraph/pull/3130)) [@acostadon](https://github.com/acostadon)
- cugraph_dgl benchmarks ([#3092](https://github.com/rapidsai/cugraph/pull/3092)) [@VibhuJawa](https://github.com/VibhuJawa)
- Add DGL benchmarks ([#3089](https://github.com/rapidsai/cugraph/pull/3089)) [@VibhuJawa](https://github.com/VibhuJawa)
- Add cugraph+UCX build instructions ([#3088](https://github.com/rapidsai/cugraph/pull/3088)) [@VibhuJawa](https://github.com/VibhuJawa)
- Implement New Sampling API in Python ([#3082](https://github.com/rapidsai/cugraph/pull/3082)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update per_v_transform_reduce_incoming|outgoing_e to take a reduction operator. ([#2975](https://github.com/rapidsai/cugraph/pull/2975)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Pin `dask` and `distributed` for release ([#3232](https://github.com/rapidsai/cugraph/pull/3232)) [@galipremsagar](https://github.com/galipremsagar)
- Update shared workflow branches ([#3231](https://github.com/rapidsai/cugraph/pull/3231)) [@ajschmidt8](https://github.com/ajschmidt8)
- Updates dependency to latest DGL ([#3211](https://github.com/rapidsai/cugraph/pull/3211)) [@rlratzel](https://github.com/rlratzel)
- Make graph objects accessible across multiple clients ([#3192](https://github.com/rapidsai/cugraph/pull/3192)) [@VibhuJawa](https://github.com/VibhuJawa)
- Drop extraneous columns that were appearing in MGPropertyGraph ([#3191](https://github.com/rapidsai/cugraph/pull/3191)) [@eriknw](https://github.com/eriknw)
- Enable using cugraph uniform sampling in multi client environments ([#3184](https://github.com/rapidsai/cugraph/pull/3184)) [@VibhuJawa](https://github.com/VibhuJawa)
- DGL Dataloader ([#3181](https://github.com/rapidsai/cugraph/pull/3181)) [@VibhuJawa](https://github.com/VibhuJawa)
- Update cuhornet to fix `using namespace rmm;`. ([#3171](https://github.com/rapidsai/cugraph/pull/3171)) [@bdice](https://github.com/bdice)
- add type annotations to `cugraph_dgl` nn modules ([#3166](https://github.com/rapidsai/cugraph/pull/3166)) [@tingyu66](https://github.com/tingyu66)
- Replace Raft header ([#3162](https://github.com/rapidsai/cugraph/pull/3162)) [@lowener](https://github.com/lowener)
- Update to support NetworkX 3.0 (and handle other deprecations) ([#3161](https://github.com/rapidsai/cugraph/pull/3161)) [@eriknw](https://github.com/eriknw)
- Replace PropertyGraph in cugraph-PyG with FeatureStore ([#3159](https://github.com/rapidsai/cugraph/pull/3159)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adding density algorithm and test ([#3156](https://github.com/rapidsai/cugraph/pull/3156)) [@BradReesWork](https://github.com/BradReesWork)
- Remove CGS from cuGraph-PyG ([#3155](https://github.com/rapidsai/cugraph/pull/3155)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update cugraph_dgl to use the new FeatureStore ([#3143](https://github.com/rapidsai/cugraph/pull/3143)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix documentation author ([#3128](https://github.com/rapidsai/cugraph/pull/3128)) [@bdice](https://github.com/bdice)
- build.sh switch to use `RAPIDS` magic value ([#3127](https://github.com/rapidsai/cugraph/pull/3127)) [@robertmaynard](https://github.com/robertmaynard)
- Drop DiGraph ([#3126](https://github.com/rapidsai/cugraph/pull/3126)) [@BradReesWork](https://github.com/BradReesWork)
- MGPropertyGraph: fix OOM when renumbering by type ([#3123](https://github.com/rapidsai/cugraph/pull/3123)) [@eriknw](https://github.com/eriknw)
- Build CUDA 11.8 and Python 3.10 Packages ([#3120](https://github.com/rapidsai/cugraph/pull/3120)) [@bdice](https://github.com/bdice)
- Updates README for cugraph-service to provide an up-to-date quickstart ([#3119](https://github.com/rapidsai/cugraph/pull/3119)) [@rlratzel](https://github.com/rlratzel)
- Speed Improvements for cuGraph-PyG (Short Circuit, Use Type Indices) ([#3101](https://github.com/rapidsai/cugraph/pull/3101)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update workflows for nightly tests ([#3098](https://github.com/rapidsai/cugraph/pull/3098)) [@ajschmidt8](https://github.com/ajschmidt8)
- GH Actions Notebook Testing Fixes ([#3097](https://github.com/rapidsai/cugraph/pull/3097)) [@ajschmidt8](https://github.com/ajschmidt8)
- Build pip wheels alongside conda CI ([#3096](https://github.com/rapidsai/cugraph/pull/3096)) [@sevagh](https://github.com/sevagh)
- Add notebooks testing to GH Actions PR Workflow ([#3095](https://github.com/rapidsai/cugraph/pull/3095)) [@ajschmidt8](https://github.com/ajschmidt8)
- Fix C++ Bugs in Graph Creation with Edge Properties ([#3093](https://github.com/rapidsai/cugraph/pull/3093)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update `cugraph` recipes ([#3091](https://github.com/rapidsai/cugraph/pull/3091)) [@ajschmidt8](https://github.com/ajschmidt8)
- Fix tests for MG property graph ([#3090](https://github.com/rapidsai/cugraph/pull/3090)) [@eriknw](https://github.com/eriknw)
- Adds initial cugraph-service client scaling benchmark, refactorings, performance config updates ([#3087](https://github.com/rapidsai/cugraph/pull/3087)) [@rlratzel](https://github.com/rlratzel)
- Optimize pg.get_x_data APIs ([#3086](https://github.com/rapidsai/cugraph/pull/3086)) [@VibhuJawa](https://github.com/VibhuJawa)
- Add GitHub Actions Workflows ([#3076](https://github.com/rapidsai/cugraph/pull/3076)) [@bdice](https://github.com/bdice)
- Updates conda versioning to install correct dependencies, changes CI script to better track deps from individual build installs ([#3066](https://github.com/rapidsai/cugraph/pull/3066)) [@seunghwak](https://github.com/seunghwak)
- Use pre-commit for CI style checks. ([#3062](https://github.com/rapidsai/cugraph/pull/3062)) [@bdice](https://github.com/bdice)
- Sampling primitive performance optimization. ([#3061](https://github.com/rapidsai/cugraph/pull/3061)) [@seunghwak](https://github.com/seunghwak)
- Replace clock_gettime with std::chrono::steady_clock ([#3049](https://github.com/rapidsai/cugraph/pull/3049)) [@seunghwak](https://github.com/seunghwak)
- Adds parameterized benchmarks for `uniform_neighbor_sampling`, updates `benchmarks` dir for future additions ([#3048](https://github.com/rapidsai/cugraph/pull/3048)) [@rlratzel](https://github.com/rlratzel)
- Add dependencies.yaml for rapids-dependency-file-generator ([#3042](https://github.com/rapidsai/cugraph/pull/3042)) [@ChuckHastings](https://github.com/ChuckHastings)
- Unpin `dask` and `distributed` for development ([#3036](https://github.com/rapidsai/cugraph/pull/3036)) [@galipremsagar](https://github.com/galipremsagar)
- Forward merge 22.12 into 23.02 ([#3033](https://github.com/rapidsai/cugraph/pull/3033)) [@vyasr](https://github.com/vyasr)
- Optimize pg.add_data for vector properties ([#3022](https://github.com/rapidsai/cugraph/pull/3022)) [@VibhuJawa](https://github.com/VibhuJawa)
- Adds better reporting of server subprocess errors during testing ([#3012](https://github.com/rapidsai/cugraph/pull/3012)) [@rlratzel](https://github.com/rlratzel)
- Update cugraph_dgl to use vector_properties ([#3000](https://github.com/rapidsai/cugraph/pull/3000)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix MG C++ Jaccard/Overlap/Sorensen coefficients tests. ([#2999](https://github.com/rapidsai/cugraph/pull/2999)) [@seunghwak](https://github.com/seunghwak)
- Update Uniform Neighborhood Sampling API ([#2997](https://github.com/rapidsai/cugraph/pull/2997)) [@ChuckHastings](https://github.com/ChuckHastings)
- Use Vertex ID Offsets in CuGraphStorage ([#2996](https://github.com/rapidsai/cugraph/pull/2996)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Replace deprecated raft headers ([#2978](https://github.com/rapidsai/cugraph/pull/2978)) [@lowener](https://github.com/lowener)

# cuGraph 22.12.00 (8 Dec 2022)

## 🚨 Breaking Changes

- remove all algorithms from cython.cu ([#2955](https://github.com/rapidsai/cugraph/pull/2955)) [@ChuckHastings](https://github.com/ChuckHastings)
- PyG Monorepo Refactor ([#2905](https://github.com/rapidsai/cugraph/pull/2905)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Fix PyG Loaders by properly supporting `multi_get_tensor` ([#2860](https://github.com/rapidsai/cugraph/pull/2860)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Adds arbitrary server extension support to cugraph-service ([#2850](https://github.com/rapidsai/cugraph/pull/2850)) [@rlratzel](https://github.com/rlratzel)
- Separate edge weights from graph objects and update primitives to support general edge properties. ([#2843](https://github.com/rapidsai/cugraph/pull/2843)) [@seunghwak](https://github.com/seunghwak)
- Move weight-related graph_t and graph_view_t member functions to standalone functions ([#2841](https://github.com/rapidsai/cugraph/pull/2841)) [@seunghwak](https://github.com/seunghwak)
- Avoid directly calling graph constructor (as code cleanup before edge property support in primitives) ([#2834](https://github.com/rapidsai/cugraph/pull/2834)) [@seunghwak](https://github.com/seunghwak)
- Split Sampler from Graph Store to Support New PyG Sampling API ([#2803](https://github.com/rapidsai/cugraph/pull/2803)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Code cleanup (remove dead code and move legacy files to the legacy directory) ([#2798](https://github.com/rapidsai/cugraph/pull/2798)) [@seunghwak](https://github.com/seunghwak)
- remove graph broadcast and serialization object, not used ([#2783](https://github.com/rapidsai/cugraph/pull/2783)) [@ChuckHastings](https://github.com/ChuckHastings)
- Multi-GPU induced subgraph tests code ([#2602](https://github.com/rapidsai/cugraph/pull/2602)) [@yang-hu-nv](https://github.com/yang-hu-nv)

## 🐛 Bug Fixes

- Always build without isolation ([#3052](https://github.com/rapidsai/cugraph/pull/3052)) [@vyasr](https://github.com/vyasr)
- Makes `cugraph-pyg` an optional depenency for `cugraph-service` tests ([#3051](https://github.com/rapidsai/cugraph/pull/3051)) [@rlratzel](https://github.com/rlratzel)
- Fix cugraph_c target name in Python builds ([#3045](https://github.com/rapidsai/cugraph/pull/3045)) [@vyasr](https://github.com/vyasr)
- Initialize CUDA architectures for all Python cugraph builds ([#3041](https://github.com/rapidsai/cugraph/pull/3041)) [@vyasr](https://github.com/vyasr)
- Update the python API to create a PLC graph from a CSR ([#3027](https://github.com/rapidsai/cugraph/pull/3027)) [@jnke2016](https://github.com/jnke2016)
- Updates experimental warning wrapper and PropertyGraph docs for correct experimental namespace name ([#3007](https://github.com/rapidsai/cugraph/pull/3007)) [@rlratzel](https://github.com/rlratzel)
- Fix cluster startup script ([#2977](https://github.com/rapidsai/cugraph/pull/2977)) [@VibhuJawa](https://github.com/VibhuJawa)
- Don&#39;t use CMake 3.25.0 as it has a FindCUDAToolkit show stopping bug ([#2957](https://github.com/rapidsai/cugraph/pull/2957)) [@robertmaynard](https://github.com/robertmaynard)
- Fix build script to install dask main ([#2943](https://github.com/rapidsai/cugraph/pull/2943)) [@galipremsagar](https://github.com/galipremsagar)
- Fixes options added to build.sh for building without cugraph-ops that were dropped in a merge mistake. ([#2935](https://github.com/rapidsai/cugraph/pull/2935)) [@rlratzel](https://github.com/rlratzel)
- Update dgl dependency to dglcuda=11.6 ([#2929](https://github.com/rapidsai/cugraph/pull/2929)) [@VibhuJawa](https://github.com/VibhuJawa)
- Adds option to build.sh to build without cugraphops, updates docs ([#2904](https://github.com/rapidsai/cugraph/pull/2904)) [@rlratzel](https://github.com/rlratzel)
- Fix bug in how is_symmetric is set when transposing storage ([#2898](https://github.com/rapidsai/cugraph/pull/2898)) [@ChuckHastings](https://github.com/ChuckHastings)
- Correct build failures when doing a local build ([#2895](https://github.com/rapidsai/cugraph/pull/2895)) [@robertmaynard](https://github.com/robertmaynard)
- Update `cuda-python` dependency to 11.7.1 ([#2865](https://github.com/rapidsai/cugraph/pull/2865)) [@galipremsagar](https://github.com/galipremsagar)
- Add package to the list of dependencies ([#2858](https://github.com/rapidsai/cugraph/pull/2858)) [@jnke2016](https://github.com/jnke2016)
- Add parameter checks to BFS and SSSP in C API ([#2844](https://github.com/rapidsai/cugraph/pull/2844)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix uniform neighborhood sampling memory leak ([#2835](https://github.com/rapidsai/cugraph/pull/2835)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix out of index errors encountered with  sampling on out of index samples ([#2825](https://github.com/rapidsai/cugraph/pull/2825)) [@VibhuJawa](https://github.com/VibhuJawa)
- Fix MG tests bugs ([#2819](https://github.com/rapidsai/cugraph/pull/2819)) [@jnke2016](https://github.com/jnke2016)
- Fix  MNMG failures in mg_dgl_extensions ([#2786](https://github.com/rapidsai/cugraph/pull/2786)) [@VibhuJawa](https://github.com/VibhuJawa)
- Bug fix when -1 is used as a valid external vertex ID ([#2776](https://github.com/rapidsai/cugraph/pull/2776)) [@seunghwak](https://github.com/seunghwak)

## 📖 Documentation

- Update dgl-cuda conda installation instructions ([#2972](https://github.com/rapidsai/cugraph/pull/2972)) [@VibhuJawa](https://github.com/VibhuJawa)
- cuGraph Readme pages and Documentation API structure refactoring ([#2894](https://github.com/rapidsai/cugraph/pull/2894)) [@acostadon](https://github.com/acostadon)
- Create a page on why we do not support cascading ([#2842](https://github.com/rapidsai/cugraph/pull/2842)) [@BradReesWork](https://github.com/BradReesWork)
- Add ProperyGraph to doc generation and update docstrings ([#2826](https://github.com/rapidsai/cugraph/pull/2826)) [@acostadon](https://github.com/acostadon)
- Updated Release Notebook for changes in latest cuGraph release ([#2800](https://github.com/rapidsai/cugraph/pull/2800)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Add wheel builds ([#2964](https://github.com/rapidsai/cugraph/pull/2964)) [@vyasr](https://github.com/vyasr)
- Reenable copy_prs ([#2959](https://github.com/rapidsai/cugraph/pull/2959)) [@vyasr](https://github.com/vyasr)
- Provide option to keep original vertex/edge IDs when renumbering ([#2951](https://github.com/rapidsai/cugraph/pull/2951)) [@eriknw](https://github.com/eriknw)
- Support cuGraph-Service in cuGraph-PyG ([#2946](https://github.com/rapidsai/cugraph/pull/2946)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add  conda yml for`cugraph+torch+DGL` dev ([#2919](https://github.com/rapidsai/cugraph/pull/2919)) [@VibhuJawa](https://github.com/VibhuJawa)
- Bring up cugraph_dgl_repo ([#2896](https://github.com/rapidsai/cugraph/pull/2896)) [@VibhuJawa](https://github.com/VibhuJawa)
- Adds setup.py files and conda recipes for cugraph-service ([#2862](https://github.com/rapidsai/cugraph/pull/2862)) [@BradReesWork](https://github.com/BradReesWork)
- Add remote storage support ([#2859](https://github.com/rapidsai/cugraph/pull/2859)) [@VibhuJawa](https://github.com/VibhuJawa)
- Separate edge weights from graph objects and update primitives to support general edge properties. ([#2843](https://github.com/rapidsai/cugraph/pull/2843)) [@seunghwak](https://github.com/seunghwak)
- GitHub Action adding issues/prs to project board ([#2837](https://github.com/rapidsai/cugraph/pull/2837)) [@jarmak-nv](https://github.com/jarmak-nv)
- Replacing markdown issue templates with yml forms ([#2836](https://github.com/rapidsai/cugraph/pull/2836)) [@jarmak-nv](https://github.com/jarmak-nv)
- Cugraph-Service Remote Graphs and Algorithm Dispatch ([#2832](https://github.com/rapidsai/cugraph/pull/2832)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Remote Graph Wrappers for cuGraph-Service ([#2821](https://github.com/rapidsai/cugraph/pull/2821)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Updte transform_reduce_e_by_src|dst_key to take a custom reduction op ([#2813](https://github.com/rapidsai/cugraph/pull/2813)) [@seunghwak](https://github.com/seunghwak)
- C++ minimal CSV reader ([#2791](https://github.com/rapidsai/cugraph/pull/2791)) [@seunghwak](https://github.com/seunghwak)
- K-hop neighbors ([#2782](https://github.com/rapidsai/cugraph/pull/2782)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Update dask-cuda version and disable wheel builds in CI ([#3009](https://github.com/rapidsai/cugraph/pull/3009)) [@vyasr](https://github.com/vyasr)
- Branch 22.12 merge 22.10 ([#3008](https://github.com/rapidsai/cugraph/pull/3008)) [@rlratzel](https://github.com/rlratzel)
- Shuffle the vertex pair ([#3002](https://github.com/rapidsai/cugraph/pull/3002)) [@jnke2016](https://github.com/jnke2016)
- remove all algorithms from cython.cu ([#2955](https://github.com/rapidsai/cugraph/pull/2955)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update gitignore to Exclude Egg Files ([#2948](https://github.com/rapidsai/cugraph/pull/2948)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Pin `dask` and `distributed` for release ([#2940](https://github.com/rapidsai/cugraph/pull/2940)) [@galipremsagar](https://github.com/galipremsagar)
- Make dgl, pytorch  optional imports for cugraph_dgl package ([#2936](https://github.com/rapidsai/cugraph/pull/2936)) [@VibhuJawa](https://github.com/VibhuJawa)
- Implement k core ([#2933](https://github.com/rapidsai/cugraph/pull/2933)) [@ChuckHastings](https://github.com/ChuckHastings)
- CuGraph-Service Asyncio Fix ([#2932](https://github.com/rapidsai/cugraph/pull/2932)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Debug MG egonet issues ([#2926](https://github.com/rapidsai/cugraph/pull/2926)) [@ChuckHastings](https://github.com/ChuckHastings)
- Optimize  `PG.add_data` ([#2924](https://github.com/rapidsai/cugraph/pull/2924)) [@VibhuJawa](https://github.com/VibhuJawa)
- Implement C API Similarity ([#2923](https://github.com/rapidsai/cugraph/pull/2923)) [@ChuckHastings](https://github.com/ChuckHastings)
- Adds `cugraph-dgl` conda package, updates CI scripts to build and upload it ([#2921](https://github.com/rapidsai/cugraph/pull/2921)) [@rlratzel](https://github.com/rlratzel)
- key, value store abstraction ([#2920](https://github.com/rapidsai/cugraph/pull/2920)) [@seunghwak](https://github.com/seunghwak)
- Implement two_hop_neighbors C API ([#2915](https://github.com/rapidsai/cugraph/pull/2915)) [@ChuckHastings](https://github.com/ChuckHastings)
- PyG Monorepo Refactor ([#2905](https://github.com/rapidsai/cugraph/pull/2905)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update cugraph to support building for Ada and Hopper ([#2889](https://github.com/rapidsai/cugraph/pull/2889)) [@robertmaynard](https://github.com/robertmaynard)
- Optimize dask.uniform_neighbor_sample ([#2887](https://github.com/rapidsai/cugraph/pull/2887)) [@VibhuJawa](https://github.com/VibhuJawa)
- Add vector properties ([#2882](https://github.com/rapidsai/cugraph/pull/2882)) [@eriknw](https://github.com/eriknw)
- Add view_concat for edge_minor_property_view_t and update transform_reduce_e_by_dst_key to support reduce_op on tuple types ([#2879](https://github.com/rapidsai/cugraph/pull/2879)) [@naimnv](https://github.com/naimnv)
- Update egonet implementation ([#2874](https://github.com/rapidsai/cugraph/pull/2874)) [@jnke2016](https://github.com/jnke2016)
- Use new rapids-cmake functionality for rpath handling. ([#2868](https://github.com/rapidsai/cugraph/pull/2868)) [@vyasr](https://github.com/vyasr)
- Update python WCC to leverage the CAPI ([#2866](https://github.com/rapidsai/cugraph/pull/2866)) [@jnke2016](https://github.com/jnke2016)
- Define and implement C/C++ for MNMG Egonet ([#2864](https://github.com/rapidsai/cugraph/pull/2864)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update uniform random walks implementation ([#2861](https://github.com/rapidsai/cugraph/pull/2861)) [@jnke2016](https://github.com/jnke2016)
- Fix PyG Loaders by properly supporting `multi_get_tensor` ([#2860](https://github.com/rapidsai/cugraph/pull/2860)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- CAPI create graph from CSR ([#2856](https://github.com/rapidsai/cugraph/pull/2856)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove pg dependency from cugraph store.py ([#2855](https://github.com/rapidsai/cugraph/pull/2855)) [@VibhuJawa](https://github.com/VibhuJawa)
- Define C API and implement induced subgraph ([#2854](https://github.com/rapidsai/cugraph/pull/2854)) [@ChuckHastings](https://github.com/ChuckHastings)
- Adds arbitrary server extension support to cugraph-service ([#2850](https://github.com/rapidsai/cugraph/pull/2850)) [@rlratzel](https://github.com/rlratzel)
- Remove stale labeler ([#2849](https://github.com/rapidsai/cugraph/pull/2849)) [@raydouglass](https://github.com/raydouglass)
- Ensure correct data type ([#2847](https://github.com/rapidsai/cugraph/pull/2847)) [@jnke2016](https://github.com/jnke2016)
- Move weight-related graph_t and graph_view_t member functions to standalone functions ([#2841](https://github.com/rapidsai/cugraph/pull/2841)) [@seunghwak](https://github.com/seunghwak)
- Move &#39;graph_store.py&#39; under dgl_extensions ([#2839](https://github.com/rapidsai/cugraph/pull/2839)) [@VibhuJawa](https://github.com/VibhuJawa)
- Avoid directly calling graph constructor (as code cleanup before edge property support in primitives) ([#2834](https://github.com/rapidsai/cugraph/pull/2834)) [@seunghwak](https://github.com/seunghwak)
- removed docs from cugraph build defaults and updated docs clean ([#2831](https://github.com/rapidsai/cugraph/pull/2831)) [@acostadon](https://github.com/acostadon)
- Define API for Betweenness Centrality ([#2823](https://github.com/rapidsai/cugraph/pull/2823)) [@ChuckHastings](https://github.com/ChuckHastings)
- Adds `.git-blame-ignore-revs` for recent .py files reformatting by `black` ([#2809](https://github.com/rapidsai/cugraph/pull/2809)) [@rlratzel](https://github.com/rlratzel)
- Delete dead code in cython.cu ([#2807](https://github.com/rapidsai/cugraph/pull/2807)) [@seunghwak](https://github.com/seunghwak)
- Persist more in MGPropertyGraph ([#2805](https://github.com/rapidsai/cugraph/pull/2805)) [@eriknw](https://github.com/eriknw)
- Fix concat with different index dtypes in SG PropertyGraph ([#2804](https://github.com/rapidsai/cugraph/pull/2804)) [@eriknw](https://github.com/eriknw)
- Split Sampler from Graph Store to Support New PyG Sampling API ([#2803](https://github.com/rapidsai/cugraph/pull/2803)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- added a passthrough for storing transposed ([#2799](https://github.com/rapidsai/cugraph/pull/2799)) [@BradReesWork](https://github.com/BradReesWork)
- Code cleanup (remove dead code and move legacy files to the legacy directory) ([#2798](https://github.com/rapidsai/cugraph/pull/2798)) [@seunghwak](https://github.com/seunghwak)
- PG: join new vertex data by vertex ids ([#2796](https://github.com/rapidsai/cugraph/pull/2796)) [@eriknw](https://github.com/eriknw)
- Allow passing a dict in feat_name for add_edge_data and add_node_data ([#2795](https://github.com/rapidsai/cugraph/pull/2795)) [@VibhuJawa](https://github.com/VibhuJawa)
- remove graph broadcast and serialization object, not used ([#2783](https://github.com/rapidsai/cugraph/pull/2783)) [@ChuckHastings](https://github.com/ChuckHastings)
- Format Python code with black ([#2778](https://github.com/rapidsai/cugraph/pull/2778)) [@eriknw](https://github.com/eriknw)
- remove unused mechanism for calling Louvain ([#2777](https://github.com/rapidsai/cugraph/pull/2777)) [@ChuckHastings](https://github.com/ChuckHastings)
- Unpin `dask` and `distributed` for development ([#2772](https://github.com/rapidsai/cugraph/pull/2772)) [@galipremsagar](https://github.com/galipremsagar)
- Fix auto-merger ([#2771](https://github.com/rapidsai/cugraph/pull/2771)) [@galipremsagar](https://github.com/galipremsagar)
- Fix library version in yml files ([#2764](https://github.com/rapidsai/cugraph/pull/2764)) [@galipremsagar](https://github.com/galipremsagar)
- Refactor k-core ([#2731](https://github.com/rapidsai/cugraph/pull/2731)) [@jnke2016](https://github.com/jnke2016)
- Adds API option to `uniform_neighbor_sample()` and UCX-Py infrastructure to allow for a client-side device to directly receive results ([#2715](https://github.com/rapidsai/cugraph/pull/2715)) [@rlratzel](https://github.com/rlratzel)
- Add or Update Similarity algorithms ([#2704](https://github.com/rapidsai/cugraph/pull/2704)) [@jnke2016](https://github.com/jnke2016)
- Define a C API for data masking ([#2630](https://github.com/rapidsai/cugraph/pull/2630)) [@ChuckHastings](https://github.com/ChuckHastings)
- Multi-GPU induced subgraph tests code ([#2602](https://github.com/rapidsai/cugraph/pull/2602)) [@yang-hu-nv](https://github.com/yang-hu-nv)

# cuGraph 22.10.00 (12 Oct 2022)

## 🚨 Breaking Changes

- Add `is_multigraph` to PG and change `has_duplicate_edges` to use types ([#2708](https://github.com/rapidsai/cugraph/pull/2708)) [@eriknw](https://github.com/eriknw)
- Enable PLC algos to leverage the PLC graph ([#2682](https://github.com/rapidsai/cugraph/pull/2682)) [@jnke2016](https://github.com/jnke2016)
- Reduce cuGraph Sampling Overhead for PyG ([#2653](https://github.com/rapidsai/cugraph/pull/2653)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Code cleanup ([#2617](https://github.com/rapidsai/cugraph/pull/2617)) [@seunghwak](https://github.com/seunghwak)
- Update vertex_frontier_t to take unsorted (tagged-)vertex list with possible duplicates ([#2584](https://github.com/rapidsai/cugraph/pull/2584)) [@seunghwak](https://github.com/seunghwak)
- CuGraph+PyG Wrappers and Loaders ([#2567](https://github.com/rapidsai/cugraph/pull/2567)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Rename multiple .cuh (.cu) files to .hpp (.cpp) ([#2501](https://github.com/rapidsai/cugraph/pull/2501)) [@seunghwak](https://github.com/seunghwak)

## 🐛 Bug Fixes

- Properly Distribute Start Vertices for MG Uniform Neighbor Sample ([#2765](https://github.com/rapidsai/cugraph/pull/2765)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Removes unneeded test dependency on cugraph from pylibcugraph tests ([#2738](https://github.com/rapidsai/cugraph/pull/2738)) [@rlratzel](https://github.com/rlratzel)
- Add modularity to return result for louvain ([#2706](https://github.com/rapidsai/cugraph/pull/2706)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fixes bug in `NumberMap` preventing use of string vertex IDs for MG graphs ([#2688](https://github.com/rapidsai/cugraph/pull/2688)) [@rlratzel](https://github.com/rlratzel)
- Release all inactive futures ([#2659](https://github.com/rapidsai/cugraph/pull/2659)) [@jnke2016](https://github.com/jnke2016)
- Fix MG PLC algos intermittent hang ([#2607](https://github.com/rapidsai/cugraph/pull/2607)) [@jnke2016](https://github.com/jnke2016)
- Fix MG Louvain C API test ([#2588](https://github.com/rapidsai/cugraph/pull/2588)) [@ChuckHastings](https://github.com/ChuckHastings)

## 📖 Documentation

- Adding new classes to api docs ([#2754](https://github.com/rapidsai/cugraph/pull/2754)) [@acostadon](https://github.com/acostadon)
- Removed reference to hard limit of 2 billion vertices for dask cugraph ([#2680](https://github.com/rapidsai/cugraph/pull/2680)) [@acostadon](https://github.com/acostadon)
- updated list of conferences ([#2672](https://github.com/rapidsai/cugraph/pull/2672)) [@BradReesWork](https://github.com/BradReesWork)
- Refactor Sampling, Structure and Traversal Notebooks ([#2628](https://github.com/rapidsai/cugraph/pull/2628)) [@acostadon](https://github.com/acostadon)

## 🚀 New Features

- Implement a vertex pair intersection primitive ([#2728](https://github.com/rapidsai/cugraph/pull/2728)) [@seunghwak](https://github.com/seunghwak)
- Implement a random selection primitive ([#2703](https://github.com/rapidsai/cugraph/pull/2703)) [@seunghwak](https://github.com/seunghwak)
- adds mechanism to skip notebook directories for different run types ([#2693](https://github.com/rapidsai/cugraph/pull/2693)) [@acostadon](https://github.com/acostadon)
- Create graph with edge property values ([#2660](https://github.com/rapidsai/cugraph/pull/2660)) [@seunghwak](https://github.com/seunghwak)
- Reduce cuGraph Sampling Overhead for PyG ([#2653](https://github.com/rapidsai/cugraph/pull/2653)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Primitive to support gathering one hop neighbors ([#2623](https://github.com/rapidsai/cugraph/pull/2623)) [@seunghwak](https://github.com/seunghwak)
- Define a selection primtive API ([#2586](https://github.com/rapidsai/cugraph/pull/2586)) [@seunghwak](https://github.com/seunghwak)
- Leiden C++ API ([#2569](https://github.com/rapidsai/cugraph/pull/2569)) [@naimnv](https://github.com/naimnv)
- CuGraph+PyG Wrappers and Loaders ([#2567](https://github.com/rapidsai/cugraph/pull/2567)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- create a graph with additional edge properties ([#2521](https://github.com/rapidsai/cugraph/pull/2521)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Add missing entries in `update-version.sh` ([#2763](https://github.com/rapidsai/cugraph/pull/2763)) [@galipremsagar](https://github.com/galipremsagar)
- Pin `dask` and `distributed` for release ([#2758](https://github.com/rapidsai/cugraph/pull/2758)) [@galipremsagar](https://github.com/galipremsagar)
- Allow users to provide their own edge IDS to PropertyGraph ([#2757](https://github.com/rapidsai/cugraph/pull/2757)) [@eriknw](https://github.com/eriknw)
- Raise a warning for certain algorithms ([#2756](https://github.com/rapidsai/cugraph/pull/2756)) [@jnke2016](https://github.com/jnke2016)
- Fix cuGraph compile-time warnings. ([#2755](https://github.com/rapidsai/cugraph/pull/2755)) [@seunghwak](https://github.com/seunghwak)
- Use new sampling primitives ([#2751](https://github.com/rapidsai/cugraph/pull/2751)) [@ChuckHastings](https://github.com/ChuckHastings)
- C++ implementation for unweighted Jaccard/Sorensen/Overlap ([#2750](https://github.com/rapidsai/cugraph/pull/2750)) [@ChuckHastings](https://github.com/ChuckHastings)
- suppress expansion of unused raft spectral templates ([#2739](https://github.com/rapidsai/cugraph/pull/2739)) [@cjnolet](https://github.com/cjnolet)
- Update unit tests to leverage the datasets API ([#2733](https://github.com/rapidsai/cugraph/pull/2733)) [@jnke2016](https://github.com/jnke2016)
- Update raft import ([#2729](https://github.com/rapidsai/cugraph/pull/2729)) [@jnke2016](https://github.com/jnke2016)
- Document that minimum required CMake version is now 3.23.1 ([#2725](https://github.com/rapidsai/cugraph/pull/2725)) [@robertmaynard](https://github.com/robertmaynard)
- fix Comms import ([#2717](https://github.com/rapidsai/cugraph/pull/2717)) [@BradReesWork](https://github.com/BradReesWork)
- added tests for triangle count on unweighted graphs and graphs with int64 vertex types ([#2716](https://github.com/rapidsai/cugraph/pull/2716)) [@acostadon](https://github.com/acostadon)
- Define k-core API and tests ([#2712](https://github.com/rapidsai/cugraph/pull/2712)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add `is_multigraph` to PG and change `has_duplicate_edges` to use types ([#2708](https://github.com/rapidsai/cugraph/pull/2708)) [@eriknw](https://github.com/eriknw)
- Refactor louvain ([#2705](https://github.com/rapidsai/cugraph/pull/2705)) [@jnke2016](https://github.com/jnke2016)
- new notebook for loading mag240m ([#2701](https://github.com/rapidsai/cugraph/pull/2701)) [@BradReesWork](https://github.com/BradReesWork)
- PG allow get_vertex_data to accept single type or id ([#2698](https://github.com/rapidsai/cugraph/pull/2698)) [@eriknw](https://github.com/eriknw)
- Renumber PG to be contiguous per type ([#2697](https://github.com/rapidsai/cugraph/pull/2697)) [@eriknw](https://github.com/eriknw)
- Added `SamplingResult` cdef class to return cupy &quot;views&quot; for PLC sampling algos instead of copying result data ([#2684](https://github.com/rapidsai/cugraph/pull/2684)) [@rlratzel](https://github.com/rlratzel)
- Enable PLC algos to leverage the PLC graph ([#2682](https://github.com/rapidsai/cugraph/pull/2682)) [@jnke2016](https://github.com/jnke2016)
- `graph_mask_t` and separating raft includes for `host_span` and `device_span` ([#2679](https://github.com/rapidsai/cugraph/pull/2679)) [@cjnolet](https://github.com/cjnolet)
- Promote triangle count from experimental ([#2671](https://github.com/rapidsai/cugraph/pull/2671)) [@jnke2016](https://github.com/jnke2016)
- Small fix to the MG PyG Test to Account for Current Sampling Behavior ([#2666](https://github.com/rapidsai/cugraph/pull/2666)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Move GaaS sources, tests, docs, scripts from the rapidsai/GaaS repo to the cugraph repo ([#2661](https://github.com/rapidsai/cugraph/pull/2661)) [@rlratzel](https://github.com/rlratzel)
- C, Pylibcugraph, and Python API Updates for Edge Types ([#2629](https://github.com/rapidsai/cugraph/pull/2629)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add coverage for uniform neighbor sampling ([#2625](https://github.com/rapidsai/cugraph/pull/2625)) [@jnke2016](https://github.com/jnke2016)
- Define C and C++ APIs for Jaccard/Sorensen/Overlap ([#2624](https://github.com/rapidsai/cugraph/pull/2624)) [@ChuckHastings](https://github.com/ChuckHastings)
- Code cleanup ([#2617](https://github.com/rapidsai/cugraph/pull/2617)) [@seunghwak](https://github.com/seunghwak)
- Branch 22.10 merge 22.08 ([#2599](https://github.com/rapidsai/cugraph/pull/2599)) [@rlratzel](https://github.com/rlratzel)
- Restructure Louvain to be more like other algorithms ([#2594](https://github.com/rapidsai/cugraph/pull/2594)) [@ChuckHastings](https://github.com/ChuckHastings)
- Hetrograph and dask_cudf support ([#2592](https://github.com/rapidsai/cugraph/pull/2592)) [@VibhuJawa](https://github.com/VibhuJawa)
- remove pagerank from cython.cu ([#2587](https://github.com/rapidsai/cugraph/pull/2587)) [@ChuckHastings](https://github.com/ChuckHastings)
- MG uniform random walk implementation ([#2585](https://github.com/rapidsai/cugraph/pull/2585)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update vertex_frontier_t to take unsorted (tagged-)vertex list with possible duplicates ([#2584](https://github.com/rapidsai/cugraph/pull/2584)) [@seunghwak](https://github.com/seunghwak)
- Use edge_ids directly in uniform sampling call to prevent cost of edge_id lookup ([#2550](https://github.com/rapidsai/cugraph/pull/2550)) [@VibhuJawa](https://github.com/VibhuJawa)
- PropertyGraph set index to vertex and edge ids ([#2523](https://github.com/rapidsai/cugraph/pull/2523)) [@eriknw](https://github.com/eriknw)
- Use rapids-cmake 22.10 best practice for RAPIDS.cmake location ([#2518](https://github.com/rapidsai/cugraph/pull/2518)) [@robertmaynard](https://github.com/robertmaynard)
- Unpin `dask` and `distributed` for development ([#2517](https://github.com/rapidsai/cugraph/pull/2517)) [@galipremsagar](https://github.com/galipremsagar)
- Use category dtype for type in PropertyGraph ([#2510](https://github.com/rapidsai/cugraph/pull/2510)) [@eriknw](https://github.com/eriknw)
- Split edge_partition_src_dst_property.cuh to .hpp and .cuh files. ([#2503](https://github.com/rapidsai/cugraph/pull/2503)) [@seunghwak](https://github.com/seunghwak)
- Rename multiple .cuh (.cu) files to .hpp (.cpp) ([#2501](https://github.com/rapidsai/cugraph/pull/2501)) [@seunghwak](https://github.com/seunghwak)
- Fix Forward-Merger Conflicts ([#2474](https://github.com/rapidsai/cugraph/pull/2474)) [@ajschmidt8](https://github.com/ajschmidt8)
- Add tests for reading edge and vertex data from single input in PG, implementation to follow. ([#2154](https://github.com/rapidsai/cugraph/pull/2154)) [@rlratzel](https://github.com/rlratzel)

# cuGraph 22.08.00 (17 Aug 2022)

## 🚨 Breaking Changes

- Change default return type `PropertyGraph.extract_subgraph() -&gt; cugraph.Graph(directed=True)` ([#2460](https://github.com/rapidsai/cugraph/pull/2460)) [@eriknw](https://github.com/eriknw)
- cuGraph code cleanup ([#2431](https://github.com/rapidsai/cugraph/pull/2431)) [@seunghwak](https://github.com/seunghwak)
- Clean up public api ([#2398](https://github.com/rapidsai/cugraph/pull/2398)) [@ChuckHastings](https://github.com/ChuckHastings)
- Delete old nbr sampling software ([#2371](https://github.com/rapidsai/cugraph/pull/2371)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove GraphCSC/GraphCSCView object, no longer used ([#2354](https://github.com/rapidsai/cugraph/pull/2354)) [@ChuckHastings](https://github.com/ChuckHastings)
- Replace raw pointers with device_span in induced subgraph ([#2348](https://github.com/rapidsai/cugraph/pull/2348)) [@yang-hu-nv](https://github.com/yang-hu-nv)
- Clean up some unused code in the C API (and beyond) ([#2339](https://github.com/rapidsai/cugraph/pull/2339)) [@ChuckHastings](https://github.com/ChuckHastings)
- Performance-optimize storing edge partition source/destination properties in (key, value) pairs ([#2328](https://github.com/rapidsai/cugraph/pull/2328)) [@seunghwak](https://github.com/seunghwak)
- Remove legacy katz ([#2324](https://github.com/rapidsai/cugraph/pull/2324)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🐛 Bug Fixes

- Fix PropertyGraph MG tests ([#2511](https://github.com/rapidsai/cugraph/pull/2511)) [@eriknw](https://github.com/eriknw)
- Update `k_core.py` to Check for Graph Direction ([#2507](https://github.com/rapidsai/cugraph/pull/2507)) [@oorliu](https://github.com/oorliu)
- fix non-deterministic bug in uniform neighborhood sampling ([#2477](https://github.com/rapidsai/cugraph/pull/2477)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix typos in Python CMakeLists CUDA arch file ([#2475](https://github.com/rapidsai/cugraph/pull/2475)) [@vyasr](https://github.com/vyasr)
- Updated imports to be compatible with latest version of cupy ([#2473](https://github.com/rapidsai/cugraph/pull/2473)) [@rlratzel](https://github.com/rlratzel)
- Fix pandas SettingWithCopyWarning, which really shouldn&#39;t be ignored. ([#2447](https://github.com/rapidsai/cugraph/pull/2447)) [@eriknw](https://github.com/eriknw)
- fix handling of fanout == -1 ([#2435](https://github.com/rapidsai/cugraph/pull/2435)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add options to `extract_subgraph()` to bypass renumbering and adding edge_data, exclude internal `_WEIGHT_` column from `edge_property_names`, added `num_vertices_with_properties` attr ([#2419](https://github.com/rapidsai/cugraph/pull/2419)) [@rlratzel](https://github.com/rlratzel)
- Remove the comms import from cugraph&#39;s init file ([#2402](https://github.com/rapidsai/cugraph/pull/2402)) [@jnke2016](https://github.com/jnke2016)
- Bug fix (providing invalid sentinel value for cuCollection). ([#2382](https://github.com/rapidsai/cugraph/pull/2382)) [@seunghwak](https://github.com/seunghwak)
- add debug print for betweenness centrality, fix typo ([#2369](https://github.com/rapidsai/cugraph/pull/2369)) [@jnke2016](https://github.com/jnke2016)
- Bug fix for decompressing partial edge list and using (key, value) pairs for major properties. ([#2366](https://github.com/rapidsai/cugraph/pull/2366)) [@seunghwak](https://github.com/seunghwak)
- Fix Fanout -1 ([#2358](https://github.com/rapidsai/cugraph/pull/2358)) [@VibhuJawa](https://github.com/VibhuJawa)
- Update sampling primitive again, fix hypersparse computations ([#2353](https://github.com/rapidsai/cugraph/pull/2353)) [@ChuckHastings](https://github.com/ChuckHastings)
- added test cases and verified that algorithm works for undirected graphs ([#2349](https://github.com/rapidsai/cugraph/pull/2349)) [@acostadon](https://github.com/acostadon)
- Fix sampling bug ([#2343](https://github.com/rapidsai/cugraph/pull/2343)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix triangle count ([#2325](https://github.com/rapidsai/cugraph/pull/2325)) [@ChuckHastings](https://github.com/ChuckHastings)

## 📖 Documentation

- Defer loading of `custom.js` ([#2506](https://github.com/rapidsai/cugraph/pull/2506)) [@galipremsagar](https://github.com/galipremsagar)
- Centralize common `css` &amp; `js` code in docs ([#2472](https://github.com/rapidsai/cugraph/pull/2472)) [@galipremsagar](https://github.com/galipremsagar)
- Fix issues with day &amp; night modes in python docs ([#2471](https://github.com/rapidsai/cugraph/pull/2471)) [@galipremsagar](https://github.com/galipremsagar)
- Use Datasets API to Update Docstring Examples ([#2441](https://github.com/rapidsai/cugraph/pull/2441)) [@oorliu](https://github.com/oorliu)
- README updates ([#2395](https://github.com/rapidsai/cugraph/pull/2395)) [@BradReesWork](https://github.com/BradReesWork)
- Switch `language` from `None` to `&quot;en&quot;` in docs build ([#2368](https://github.com/rapidsai/cugraph/pull/2368)) [@galipremsagar](https://github.com/galipremsagar)
- Doxygen improvements to improve documentation of C API ([#2355](https://github.com/rapidsai/cugraph/pull/2355)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update multi-GPU example to include data generation ([#2345](https://github.com/rapidsai/cugraph/pull/2345)) [@charlesbluca](https://github.com/charlesbluca)

## 🚀 New Features

- Cost Matrix first version ([#2377](https://github.com/rapidsai/cugraph/pull/2377)) [@acostadon](https://github.com/acostadon)

## 🛠️ Improvements

- Pin `dask` &amp; `distributed` for release ([#2478](https://github.com/rapidsai/cugraph/pull/2478)) [@galipremsagar](https://github.com/galipremsagar)
- Update PageRank to leverage pylibcugraph ([#2467](https://github.com/rapidsai/cugraph/pull/2467)) [@jnke2016](https://github.com/jnke2016)
- Change default return type `PropertyGraph.extract_subgraph() -&gt; cugraph.Graph(directed=True)` ([#2460](https://github.com/rapidsai/cugraph/pull/2460)) [@eriknw](https://github.com/eriknw)
- Updates to Link Notebooks ([#2456](https://github.com/rapidsai/cugraph/pull/2456)) [@acostadon](https://github.com/acostadon)
- Only build cugraphmgtestutil when requested ([#2454](https://github.com/rapidsai/cugraph/pull/2454)) [@robertmaynard](https://github.com/robertmaynard)
- Datasets API Update: Add Extra Params and Improve Testing ([#2453](https://github.com/rapidsai/cugraph/pull/2453)) [@oorliu](https://github.com/oorliu)
- Uniform neighbor sample ([#2450](https://github.com/rapidsai/cugraph/pull/2450)) [@VibhuJawa](https://github.com/VibhuJawa)
- Don&#39;t store redundant columns in PropertyGraph Dataframes ([#2449](https://github.com/rapidsai/cugraph/pull/2449)) [@eriknw](https://github.com/eriknw)
- Changes to Cores, components and layout notebooks ([#2448](https://github.com/rapidsai/cugraph/pull/2448)) [@acostadon](https://github.com/acostadon)
- Added `get_vertex_data()` and `get_edge_data()` to SG/MG PropertyGraph ([#2444](https://github.com/rapidsai/cugraph/pull/2444)) [@rlratzel](https://github.com/rlratzel)
- Remove OpenMP dependencies from CMake ([#2443](https://github.com/rapidsai/cugraph/pull/2443)) [@seunghwak](https://github.com/seunghwak)
- Use Datasets API to Update Notebook Examples ([#2440](https://github.com/rapidsai/cugraph/pull/2440)) [@oorliu](https://github.com/oorliu)
- Refactor MG C++ tests (handle initialization) ([#2439](https://github.com/rapidsai/cugraph/pull/2439)) [@seunghwak](https://github.com/seunghwak)
- Branch 22.08 merge 22.06 ([#2436](https://github.com/rapidsai/cugraph/pull/2436)) [@rlratzel](https://github.com/rlratzel)
- Add get_num_vertices and get_num_edges methods to PropertyGraph. ([#2434](https://github.com/rapidsai/cugraph/pull/2434)) [@eriknw](https://github.com/eriknw)
- Make cuco a private dependency and leverage rapids-cmake ([#2432](https://github.com/rapidsai/cugraph/pull/2432)) [@vyasr](https://github.com/vyasr)
- cuGraph code cleanup ([#2431](https://github.com/rapidsai/cugraph/pull/2431)) [@seunghwak](https://github.com/seunghwak)
- Add core number to the python API ([#2414](https://github.com/rapidsai/cugraph/pull/2414)) [@jnke2016](https://github.com/jnke2016)
- Enable concurrent broadcasts in update_edge_partition_minor_property() ([#2413](https://github.com/rapidsai/cugraph/pull/2413)) [@seunghwak](https://github.com/seunghwak)
- Optimize has_duplicate_edges ([#2409](https://github.com/rapidsai/cugraph/pull/2409)) [@VibhuJawa](https://github.com/VibhuJawa)
- Define API for MG random walk ([#2407](https://github.com/rapidsai/cugraph/pull/2407)) [@ChuckHastings](https://github.com/ChuckHastings)
- Support building without cugraph-ops ([#2405](https://github.com/rapidsai/cugraph/pull/2405)) [@ChuckHastings](https://github.com/ChuckHastings)
- Clean up public api ([#2398](https://github.com/rapidsai/cugraph/pull/2398)) [@ChuckHastings](https://github.com/ChuckHastings)
- Community notebook updates structure/testing/improvement ([#2397](https://github.com/rapidsai/cugraph/pull/2397)) [@acostadon](https://github.com/acostadon)
- Run relevant CI tests based on what&#39;s changed in the ChangeList ([#2396](https://github.com/rapidsai/cugraph/pull/2396)) [@anandhkb](https://github.com/anandhkb)
- Update `Graph` to store a Pylibcugraph Graph (SG/MG Graph) ([#2394](https://github.com/rapidsai/cugraph/pull/2394)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Moving Centrality notebooks to new structure and updating/testing ([#2388](https://github.com/rapidsai/cugraph/pull/2388)) [@acostadon](https://github.com/acostadon)
- Add conda compilers to env file ([#2384](https://github.com/rapidsai/cugraph/pull/2384)) [@vyasr](https://github.com/vyasr)
- Add get_node_storage and get_edge_storage to CuGraphStorage ([#2381](https://github.com/rapidsai/cugraph/pull/2381)) [@VibhuJawa](https://github.com/VibhuJawa)
- Pin max version of `cuda-python` to `11.7.0` ([#2380](https://github.com/rapidsai/cugraph/pull/2380)) [@Ethyling](https://github.com/Ethyling)
- Update cugraph python build ([#2378](https://github.com/rapidsai/cugraph/pull/2378)) [@jnke2016](https://github.com/jnke2016)
- Delete old nbr sampling software ([#2371](https://github.com/rapidsai/cugraph/pull/2371)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add datasets API to import graph data from configuration/metadata files ([#2367](https://github.com/rapidsai/cugraph/pull/2367)) [@betochimas](https://github.com/betochimas)
- Skip reduction for zero (in|out-)degree vertices. ([#2365](https://github.com/rapidsai/cugraph/pull/2365)) [@seunghwak](https://github.com/seunghwak)
- Update Python version support. ([#2363](https://github.com/rapidsai/cugraph/pull/2363)) [@bdice](https://github.com/bdice)
- Branch 22.08 merge 22.06 ([#2362](https://github.com/rapidsai/cugraph/pull/2362)) [@rlratzel](https://github.com/rlratzel)
- Support raft updating to new version of cuco ([#2360](https://github.com/rapidsai/cugraph/pull/2360)) [@ChuckHastings](https://github.com/ChuckHastings)
- Branch 22.08 merge 22.06 ([#2359](https://github.com/rapidsai/cugraph/pull/2359)) [@rlratzel](https://github.com/rlratzel)
- Remove topology header ([#2357](https://github.com/rapidsai/cugraph/pull/2357)) [@ChuckHastings](https://github.com/ChuckHastings)
- Switch back to PC generator ([#2356](https://github.com/rapidsai/cugraph/pull/2356)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove GraphCSC/GraphCSCView object, no longer used ([#2354](https://github.com/rapidsai/cugraph/pull/2354)) [@ChuckHastings](https://github.com/ChuckHastings)
- Resolve Forward merging of branch-22.06 into branch-22.08 ([#2350](https://github.com/rapidsai/cugraph/pull/2350)) [@jnke2016](https://github.com/jnke2016)
- Replace raw pointers with device_span in induced subgraph ([#2348](https://github.com/rapidsai/cugraph/pull/2348)) [@yang-hu-nv](https://github.com/yang-hu-nv)
- Some legacy BFS cleanup ([#2347](https://github.com/rapidsai/cugraph/pull/2347)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove legacy sssp implementation ([#2344](https://github.com/rapidsai/cugraph/pull/2344)) [@ChuckHastings](https://github.com/ChuckHastings)
- Unpin `dask` &amp; `distributed` for development ([#2342](https://github.com/rapidsai/cugraph/pull/2342)) [@galipremsagar](https://github.com/galipremsagar)
- Release notebook: Nx Generators &amp; Adding Perf_counter ([#2341](https://github.com/rapidsai/cugraph/pull/2341)) [@oorliu](https://github.com/oorliu)
- Clean up some unused code in the C API (and beyond) ([#2339](https://github.com/rapidsai/cugraph/pull/2339)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add core number to the C API ([#2338](https://github.com/rapidsai/cugraph/pull/2338)) [@betochimas](https://github.com/betochimas)
- Update the list of algos to benchmark ([#2337](https://github.com/rapidsai/cugraph/pull/2337)) [@jnke2016](https://github.com/jnke2016)
- Default GPU_COUNT to 1 in cmake file ([#2336](https://github.com/rapidsai/cugraph/pull/2336)) [@ChuckHastings](https://github.com/ChuckHastings)
- DOC Fix for Renumber-2.ipynb ([#2335](https://github.com/rapidsai/cugraph/pull/2335)) [@oorliu](https://github.com/oorliu)
- Resolve conflicts for merge from branch-22.06 to branch-22.08 ([#2334](https://github.com/rapidsai/cugraph/pull/2334)) [@rlratzel](https://github.com/rlratzel)
- update versions to 22.08 ([#2332](https://github.com/rapidsai/cugraph/pull/2332)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix experimental labels ([#2331](https://github.com/rapidsai/cugraph/pull/2331)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Performance-optimize storing edge partition source/destination properties in (key, value) pairs ([#2328](https://github.com/rapidsai/cugraph/pull/2328)) [@seunghwak](https://github.com/seunghwak)
- Remove legacy katz ([#2324](https://github.com/rapidsai/cugraph/pull/2324)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add missing Thrust includes ([#2310](https://github.com/rapidsai/cugraph/pull/2310)) [@bdice](https://github.com/bdice)

# cuGraph 22.06.00 (7 Jun 2022)

## 🚨 Breaking Changes

- Fix uniform neighborhood sampling remove duplicates ([#2301](https://github.com/rapidsai/cugraph/pull/2301)) [@ChuckHastings](https://github.com/ChuckHastings)
- Split update_v_frontier_from_outgoing_e to two simpler primitives ([#2290](https://github.com/rapidsai/cugraph/pull/2290)) [@seunghwak](https://github.com/seunghwak)
- Refactor MG neighborhood sampling and add SG implementation ([#2285](https://github.com/rapidsai/cugraph/pull/2285)) [@jnke2016](https://github.com/jnke2016)
- Resolve inconsistencies in reduction support in primitives ([#2257](https://github.com/rapidsai/cugraph/pull/2257)) [@seunghwak](https://github.com/seunghwak)
- Revert SG Katz API&#39;s signature to previous &lt;22.04 version ([#2242](https://github.com/rapidsai/cugraph/pull/2242)) [@betochimas](https://github.com/betochimas)
- Rename primitive functions. ([#2234](https://github.com/rapidsai/cugraph/pull/2234)) [@seunghwak](https://github.com/seunghwak)
- Graph primitives API updates ([#2220](https://github.com/rapidsai/cugraph/pull/2220)) [@seunghwak](https://github.com/seunghwak)
- Add Katz Centrality to pylibcugraph, refactor Katz Centrality for cugraph ([#2201](https://github.com/rapidsai/cugraph/pull/2201)) [@betochimas](https://github.com/betochimas)
- Update graph/graph primitives API to consistently use vertex/edge centric terminologies instead of matrix centric terminolgies ([#2187](https://github.com/rapidsai/cugraph/pull/2187)) [@seunghwak](https://github.com/seunghwak)
- Define C API for eigenvector centrality ([#2180](https://github.com/rapidsai/cugraph/pull/2180)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🐛 Bug Fixes

- fix sampling handling of dscr region ([#2321](https://github.com/rapidsai/cugraph/pull/2321)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add test to reproduce issue with double weights, fix issue (graph cre… ([#2305](https://github.com/rapidsai/cugraph/pull/2305)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix MG BFS through C API ([#2291](https://github.com/rapidsai/cugraph/pull/2291)) [@ChuckHastings](https://github.com/ChuckHastings)
- fixes BUG 2275 ([#2279](https://github.com/rapidsai/cugraph/pull/2279)) [@BradReesWork](https://github.com/BradReesWork)
- Refactored SG `hits` and MG `katz_centrality` ([#2276](https://github.com/rapidsai/cugraph/pull/2276)) [@betochimas](https://github.com/betochimas)
- Multi-GPU reduce_v &amp; transform_reduce_v bug fix. ([#2269](https://github.com/rapidsai/cugraph/pull/2269)) [@seunghwak](https://github.com/seunghwak)
- Update BFS and SSSP to check start/source vertex for validity ([#2268](https://github.com/rapidsai/cugraph/pull/2268)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Update some clustering algos to only support undirected graphs ([#2267](https://github.com/rapidsai/cugraph/pull/2267)) [@jnke2016](https://github.com/jnke2016)
- Resolves maximum spanning tree bug when using Edgelist instead of Adjlist ([#2256](https://github.com/rapidsai/cugraph/pull/2256)) [@betochimas](https://github.com/betochimas)
- cudf moved the default_hash into the cudf::detail namespace ([#2244](https://github.com/rapidsai/cugraph/pull/2244)) [@ChuckHastings](https://github.com/ChuckHastings)
- Allow `cugraph` to be imported in an SG env for SG algorithms ([#2241](https://github.com/rapidsai/cugraph/pull/2241)) [@betochimas](https://github.com/betochimas)
- Address some MNMG issues in cython.cu ([#2224](https://github.com/rapidsai/cugraph/pull/2224)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix error from two conflicting merges ([#2219](https://github.com/rapidsai/cugraph/pull/2219)) [@ChuckHastings](https://github.com/ChuckHastings)
- Branch 22.06 MNMG bug work and support for Undirected Graphs ([#2215](https://github.com/rapidsai/cugraph/pull/2215)) [@acostadon](https://github.com/acostadon)
- Branch 22.06 merge 22.04 ([#2190](https://github.com/rapidsai/cugraph/pull/2190)) [@rlratzel](https://github.com/rlratzel)

## 📖 Documentation

- Fix BFS Docstring ([#2318](https://github.com/rapidsai/cugraph/pull/2318)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- small typo ([#2250](https://github.com/rapidsai/cugraph/pull/2250)) [@hoosierEE](https://github.com/hoosierEE)
- Updating issue template and missing docs ([#2211](https://github.com/rapidsai/cugraph/pull/2211)) [@BradReesWork](https://github.com/BradReesWork)
- Python code cleanup across docs, wrappers, testing ([#2194](https://github.com/rapidsai/cugraph/pull/2194)) [@betochimas](https://github.com/betochimas)

## 🚀 New Features

- Multi GPU Property Graph with basic creation support ([#2286](https://github.com/rapidsai/cugraph/pull/2286)) [@acostadon](https://github.com/acostadon)
- Triangle Counting ([#2253](https://github.com/rapidsai/cugraph/pull/2253)) [@seunghwak](https://github.com/seunghwak)
- Triangle Counts C++ API ([#2233](https://github.com/rapidsai/cugraph/pull/2233)) [@seunghwak](https://github.com/seunghwak)
- Define C API for eigenvector centrality ([#2180](https://github.com/rapidsai/cugraph/pull/2180)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🛠️ Improvements

- Pin `dask` and `distributed` for release ([#2317](https://github.com/rapidsai/cugraph/pull/2317)) [@galipremsagar](https://github.com/galipremsagar)
- Pin `dask` &amp; `distributed` for release ([#2312](https://github.com/rapidsai/cugraph/pull/2312)) [@galipremsagar](https://github.com/galipremsagar)
- Triangle counting C API implementation ([#2302](https://github.com/rapidsai/cugraph/pull/2302)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix uniform neighborhood sampling remove duplicates ([#2301](https://github.com/rapidsai/cugraph/pull/2301)) [@ChuckHastings](https://github.com/ChuckHastings)
- Migrate SG and MG SSSP to pylibcugraph ([#2295](https://github.com/rapidsai/cugraph/pull/2295)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Add Louvain to the C API ([#2292](https://github.com/rapidsai/cugraph/pull/2292)) [@ChuckHastings](https://github.com/ChuckHastings)
- Split update_v_frontier_from_outgoing_e to two simpler primitives ([#2290](https://github.com/rapidsai/cugraph/pull/2290)) [@seunghwak](https://github.com/seunghwak)
- Add and test mechanism for creating graph with edge index as weight ([#2288](https://github.com/rapidsai/cugraph/pull/2288)) [@ChuckHastings](https://github.com/ChuckHastings)
- Implement eigenvector centrality ([#2287](https://github.com/rapidsai/cugraph/pull/2287)) [@ChuckHastings](https://github.com/ChuckHastings)
- Refactor MG neighborhood sampling and add SG implementation ([#2285](https://github.com/rapidsai/cugraph/pull/2285)) [@jnke2016](https://github.com/jnke2016)
- Migrate SG and MG BFS to pylibcugraph ([#2284](https://github.com/rapidsai/cugraph/pull/2284)) [@alexbarghi-nv](https://github.com/alexbarghi-nv)
- Optimize Sampling for graph_store ([#2283](https://github.com/rapidsai/cugraph/pull/2283)) [@VibhuJawa](https://github.com/VibhuJawa)
- Refactor mg symmetrize tests ([#2278](https://github.com/rapidsai/cugraph/pull/2278)) [@jnke2016](https://github.com/jnke2016)
- Add do_expensive_check to graph primitives ([#2274](https://github.com/rapidsai/cugraph/pull/2274)) [@seunghwak](https://github.com/seunghwak)
- add bindings for triangle counting ([#2273](https://github.com/rapidsai/cugraph/pull/2273)) [@jnke2016](https://github.com/jnke2016)
- Define triangle_count C API ([#2271](https://github.com/rapidsai/cugraph/pull/2271)) [@ChuckHastings](https://github.com/ChuckHastings)
- Revert old pattern of SG cugraph testing for CI purposes ([#2262](https://github.com/rapidsai/cugraph/pull/2262)) [@betochimas](https://github.com/betochimas)
- Branch 22.06 bug fixes + update imports ([#2261](https://github.com/rapidsai/cugraph/pull/2261)) [@betochimas](https://github.com/betochimas)
- Raft RNG updated API ([#2260](https://github.com/rapidsai/cugraph/pull/2260)) [@MatthiasKohl](https://github.com/MatthiasKohl)
- Add Degree Centrality to cugraph ([#2259](https://github.com/rapidsai/cugraph/pull/2259)) [@betochimas](https://github.com/betochimas)
- Refactor Uniform Neighborhood Sampling ([#2258](https://github.com/rapidsai/cugraph/pull/2258)) [@ChuckHastings](https://github.com/ChuckHastings)
- Resolve inconsistencies in reduction support in primitives ([#2257](https://github.com/rapidsai/cugraph/pull/2257)) [@seunghwak](https://github.com/seunghwak)
- Add Eigenvector Centrality to pylibcugraph, cugraph APIs ([#2255](https://github.com/rapidsai/cugraph/pull/2255)) [@betochimas](https://github.com/betochimas)
- Add MG Hits and MG Neighborhood_sampling to benchmarks ([#2254](https://github.com/rapidsai/cugraph/pull/2254)) [@jnke2016](https://github.com/jnke2016)
- Undirected graph support for MG graphs ([#2247](https://github.com/rapidsai/cugraph/pull/2247)) [@jnke2016](https://github.com/jnke2016)
- Branch 22.06 bugs ([#2245](https://github.com/rapidsai/cugraph/pull/2245)) [@BradReesWork](https://github.com/BradReesWork)
- Revert SG Katz API&#39;s signature to previous &lt;22.04 version ([#2242](https://github.com/rapidsai/cugraph/pull/2242)) [@betochimas](https://github.com/betochimas)
- add API for the new uniform neighborhood sampling ([#2236](https://github.com/rapidsai/cugraph/pull/2236)) [@ChuckHastings](https://github.com/ChuckHastings)
- Reverting raft pinned tag ([#2235](https://github.com/rapidsai/cugraph/pull/2235)) [@cjnolet](https://github.com/cjnolet)
- Rename primitive functions. ([#2234](https://github.com/rapidsai/cugraph/pull/2234)) [@seunghwak](https://github.com/seunghwak)
- Moves pylibcugraph APIS from 22.04 and earlier out of `experimental` namespace ([#2232](https://github.com/rapidsai/cugraph/pull/2232)) [@betochimas](https://github.com/betochimas)
- Use conda to build python packages during GPU tests ([#2230](https://github.com/rapidsai/cugraph/pull/2230)) [@Ethyling](https://github.com/Ethyling)
- Fix typos in documentation ([#2225](https://github.com/rapidsai/cugraph/pull/2225)) [@seunghwak](https://github.com/seunghwak)
- Update CMake pinning to allow newer CMake versions. ([#2221](https://github.com/rapidsai/cugraph/pull/2221)) [@vyasr](https://github.com/vyasr)
- Graph primitives API updates ([#2220](https://github.com/rapidsai/cugraph/pull/2220)) [@seunghwak](https://github.com/seunghwak)
- Enable MG support for small datasets ([#2216](https://github.com/rapidsai/cugraph/pull/2216)) [@jnke2016](https://github.com/jnke2016)
- Unpin `dask` &amp; `distributed` for devlopment ([#2214](https://github.com/rapidsai/cugraph/pull/2214)) [@galipremsagar](https://github.com/galipremsagar)
- updated MG Test code to not use DiGraph ([#2213](https://github.com/rapidsai/cugraph/pull/2213)) [@BradReesWork](https://github.com/BradReesWork)
- renaming detail space functions ([#2212](https://github.com/rapidsai/cugraph/pull/2212)) [@seunghwak](https://github.com/seunghwak)
- Make diagram and caption consistent in Pagerank.ipynb ([#2207](https://github.com/rapidsai/cugraph/pull/2207)) [@charlesbluca](https://github.com/charlesbluca)
- Add Katz Centrality to pylibcugraph, refactor Katz Centrality for cugraph ([#2201](https://github.com/rapidsai/cugraph/pull/2201)) [@betochimas](https://github.com/betochimas)
- Resolve Forward merging of branch-22.04 into branch-22.06 ([#2197](https://github.com/rapidsai/cugraph/pull/2197)) [@jnke2016](https://github.com/jnke2016)
- Add Katz Centrality to the C API ([#2192](https://github.com/rapidsai/cugraph/pull/2192)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update graph/graph primitives API to consistently use vertex/edge centric terminologies instead of matrix centric terminolgies ([#2187](https://github.com/rapidsai/cugraph/pull/2187)) [@seunghwak](https://github.com/seunghwak)
- Labeling algorithm updates for C API ([#2185](https://github.com/rapidsai/cugraph/pull/2185)) [@ChuckHastings](https://github.com/ChuckHastings)
- Added GraphStore Function ([#2183](https://github.com/rapidsai/cugraph/pull/2183)) [@wangxiaoyunNV](https://github.com/wangxiaoyunNV)
- Enable building static libs ([#2179](https://github.com/rapidsai/cugraph/pull/2179)) [@trxcllnt](https://github.com/trxcllnt)
- Fix merge conflicts ([#2155](https://github.com/rapidsai/cugraph/pull/2155)) [@ajschmidt8](https://github.com/ajschmidt8)
- Remove unused code (gunrock HITS) ([#2152](https://github.com/rapidsai/cugraph/pull/2152)) [@seunghwak](https://github.com/seunghwak)
- Turn off cuco dependency in RAFT. Re-establish explicit `cuco` and `libcuxx` cmake dependencies ([#2132](https://github.com/rapidsai/cugraph/pull/2132)) [@cjnolet](https://github.com/cjnolet)
- Consolidate C++ conda recipes and add `libcugraph-tests` package ([#2124](https://github.com/rapidsai/cugraph/pull/2124)) [@Ethyling](https://github.com/Ethyling)
- Use conda compilers ([#2101](https://github.com/rapidsai/cugraph/pull/2101)) [@Ethyling](https://github.com/Ethyling)
- Use mamba to build packages ([#2051](https://github.com/rapidsai/cugraph/pull/2051)) [@Ethyling](https://github.com/Ethyling)

# cuGraph 22.04.00 (6 Apr 2022)

## 🚨 Breaking Changes

- Remove major/minor from renumber_edgelist public functions. ([#2116](https://github.com/rapidsai/cugraph/pull/2116)) [@seunghwak](https://github.com/seunghwak)
- Add MG support to the C API ([#2110](https://github.com/rapidsai/cugraph/pull/2110)) [@ChuckHastings](https://github.com/ChuckHastings)
- Graph prmitives API update ([#2100](https://github.com/rapidsai/cugraph/pull/2100)) [@seunghwak](https://github.com/seunghwak)
- Reduce peak memory requirement in graph creation (part 1/2) ([#2070](https://github.com/rapidsai/cugraph/pull/2070)) [@seunghwak](https://github.com/seunghwak)

## 🐛 Bug Fixes

- Pin cmake in conda recipe to &lt;3.23 ([#2176](https://github.com/rapidsai/cugraph/pull/2176)) [@dantegd](https://github.com/dantegd)
- Remove unused cython code referencing RAFT APIs that are no longer present ([#2125](https://github.com/rapidsai/cugraph/pull/2125)) [@rlratzel](https://github.com/rlratzel)
- Add pylibcugraph as a run dep to the cugraph conda package ([#2121](https://github.com/rapidsai/cugraph/pull/2121)) [@rlratzel](https://github.com/rlratzel)
- update_frontier_v_push_if_out_nbr C++ test bug fix ([#2097](https://github.com/rapidsai/cugraph/pull/2097)) [@seunghwak](https://github.com/seunghwak)
- extract_if_e bug fix. ([#2096](https://github.com/rapidsai/cugraph/pull/2096)) [@seunghwak](https://github.com/seunghwak)
- Fix bug Random Walk in array sizes ([#2089](https://github.com/rapidsai/cugraph/pull/2089)) [@ChuckHastings](https://github.com/ChuckHastings)
- Coarsening symmetric graphs leads to slightly asymmetric edge weights ([#2080](https://github.com/rapidsai/cugraph/pull/2080)) [@seunghwak](https://github.com/seunghwak)
- Skips ktruss docstring example for CUDA version 11.4 ([#2074](https://github.com/rapidsai/cugraph/pull/2074)) [@betochimas](https://github.com/betochimas)
- Branch 22.04 merge 22.02 ([#2072](https://github.com/rapidsai/cugraph/pull/2072)) [@rlratzel](https://github.com/rlratzel)
- MG Louvain C++ test R-mat usecase parameters ([#2061](https://github.com/rapidsai/cugraph/pull/2061)) [@seunghwak](https://github.com/seunghwak)
- Updates to enable NumberMap to generate unique src/dst column names ([#2050](https://github.com/rapidsai/cugraph/pull/2050)) [@rlratzel](https://github.com/rlratzel)
- Allow class types to be properly represented in the `experimental_warning_wrapper()` return value ([#2048](https://github.com/rapidsai/cugraph/pull/2048)) [@rlratzel](https://github.com/rlratzel)
- Improve MG graph creation ([#2044](https://github.com/rapidsai/cugraph/pull/2044)) [@seunghwak](https://github.com/seunghwak)

## 📖 Documentation

- 22.04 Update docs ([#2171](https://github.com/rapidsai/cugraph/pull/2171)) [@BradReesWork](https://github.com/BradReesWork)
- Corrected image in Hits notebook so right node was highlighted. Issue 2079 ([#2106](https://github.com/rapidsai/cugraph/pull/2106)) [@acostadon](https://github.com/acostadon)
- API Doc Namespace Edits + SimpleGraphImpl methods ([#2086](https://github.com/rapidsai/cugraph/pull/2086)) [@betochimas](https://github.com/betochimas)

## 🚀 New Features

- Gather one hop neighbors ([#2117](https://github.com/rapidsai/cugraph/pull/2117)) [@kaatish](https://github.com/kaatish)
- Define the uniform neighbor sampling C API ([#2112](https://github.com/rapidsai/cugraph/pull/2112)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add `node2vec` wrapper to cugraph ([#2093](https://github.com/rapidsai/cugraph/pull/2093)) [@betochimas](https://github.com/betochimas)
- Add `node2vec` wrappers to pylibcugraph ([#2085](https://github.com/rapidsai/cugraph/pull/2085)) [@betochimas](https://github.com/betochimas)
- Multi gpu sample edges utilities ([#2064](https://github.com/rapidsai/cugraph/pull/2064)) [@kaatish](https://github.com/kaatish)
- add libcugraphops as a dependency of cugraph ([#2019](https://github.com/rapidsai/cugraph/pull/2019)) [@MatthiasKohl](https://github.com/MatthiasKohl)

## 🛠️ Improvements

- Updated random_walk_benchmark notebook for API change in cudf ([#2164](https://github.com/rapidsai/cugraph/pull/2164)) [@mmccarty](https://github.com/mmccarty)
- Neighborhood sampling C API implementation ([#2156](https://github.com/rapidsai/cugraph/pull/2156)) [@ChuckHastings](https://github.com/ChuckHastings)
- Enhancement on uniform random sampling of indices near zero. ([#2153](https://github.com/rapidsai/cugraph/pull/2153)) [@aschaffer](https://github.com/aschaffer)
- Temporarily disable new `ops-bot` functionality ([#2151](https://github.com/rapidsai/cugraph/pull/2151)) [@ajschmidt8](https://github.com/ajschmidt8)
- HITS C API implementation ([#2150](https://github.com/rapidsai/cugraph/pull/2150)) [@ChuckHastings](https://github.com/ChuckHastings)
- Use `rapids_find_package` to get `cugraph-ops` ([#2148](https://github.com/rapidsai/cugraph/pull/2148)) [@trxcllnt](https://github.com/trxcllnt)
- Pin `dask` and `distributed` versions ([#2147](https://github.com/rapidsai/cugraph/pull/2147)) [@galipremsagar](https://github.com/galipremsagar)
- Pin gtest/gmock to 1.10.0 in dev envs ([#2127](https://github.com/rapidsai/cugraph/pull/2127)) [@trxcllnt](https://github.com/trxcllnt)
- Add HITS to the C API ([#2123](https://github.com/rapidsai/cugraph/pull/2123)) [@ChuckHastings](https://github.com/ChuckHastings)
- node2vec Python wrapper API changes and refactoring, with improved testing coverage ([#2120](https://github.com/rapidsai/cugraph/pull/2120)) [@betochimas](https://github.com/betochimas)
- Add MG neighborhood sampling to pylibcugraph &amp; cugraph APIs ([#2118](https://github.com/rapidsai/cugraph/pull/2118)) [@betochimas](https://github.com/betochimas)
- Remove major/minor from renumber_edgelist public functions. ([#2116](https://github.com/rapidsai/cugraph/pull/2116)) [@seunghwak](https://github.com/seunghwak)
- Upgrade `dask` and `distributed` ([#2115](https://github.com/rapidsai/cugraph/pull/2115)) [@galipremsagar](https://github.com/galipremsagar)
- Remove references to gmock ([#2114](https://github.com/rapidsai/cugraph/pull/2114)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add `.github/ops-bot.yaml` config file ([#2111](https://github.com/rapidsai/cugraph/pull/2111)) [@ajschmidt8](https://github.com/ajschmidt8)
- Add MG support to the C API ([#2110](https://github.com/rapidsai/cugraph/pull/2110)) [@ChuckHastings](https://github.com/ChuckHastings)
- Graph prmitives API update ([#2100](https://github.com/rapidsai/cugraph/pull/2100)) [@seunghwak](https://github.com/seunghwak)
- Nx compatibility based on making Graph subclass and calling Cugraph algos ([#2099](https://github.com/rapidsai/cugraph/pull/2099)) [@acostadon](https://github.com/acostadon)
- Fix cugraph-ops header names ([#2095](https://github.com/rapidsai/cugraph/pull/2095)) [@kaatish](https://github.com/kaatish)
- Updating a few headers that have been renamed in raft ([#2090](https://github.com/rapidsai/cugraph/pull/2090)) [@cjnolet](https://github.com/cjnolet)
- Add MG wrapper for HITS ([#2088](https://github.com/rapidsai/cugraph/pull/2088)) [@jnke2016](https://github.com/jnke2016)
- Automatically clone raft when the raft pinned tag changes ([#2087](https://github.com/rapidsai/cugraph/pull/2087)) [@cjnolet](https://github.com/cjnolet)
- updated release performance notebook to also measure using Nx as imput ([#2083](https://github.com/rapidsai/cugraph/pull/2083)) [@BradReesWork](https://github.com/BradReesWork)
- Reduce peak memory requirement in graph creation (part 2/2) ([#2081](https://github.com/rapidsai/cugraph/pull/2081)) [@seunghwak](https://github.com/seunghwak)
- C API code cleanup ([#2077](https://github.com/rapidsai/cugraph/pull/2077)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove usage of RAFT memory management ([#2076](https://github.com/rapidsai/cugraph/pull/2076)) [@viclafargue](https://github.com/viclafargue)
- MNMG Neighborhood Sampling ([#2073](https://github.com/rapidsai/cugraph/pull/2073)) [@aschaffer](https://github.com/aschaffer)
- Allow PropertyGraph `default_edge_weight` to be used to add an edge weight value on extracted Graphs even when a weight property wasn&#39;t specified ([#2071](https://github.com/rapidsai/cugraph/pull/2071)) [@rlratzel](https://github.com/rlratzel)
- Reduce peak memory requirement in graph creation (part 1/2) ([#2070](https://github.com/rapidsai/cugraph/pull/2070)) [@seunghwak](https://github.com/seunghwak)
- add node2vec C API implementation ([#2069](https://github.com/rapidsai/cugraph/pull/2069)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fixing cugraph for RAFT spectral/lap API changes ([#2067](https://github.com/rapidsai/cugraph/pull/2067)) [@cjnolet](https://github.com/cjnolet)
- remove unused spmv functions ([#2066](https://github.com/rapidsai/cugraph/pull/2066)) [@ChuckHastings](https://github.com/ChuckHastings)
- Improve MG Louvain scalability ([#2062](https://github.com/rapidsai/cugraph/pull/2062)) [@seunghwak](https://github.com/seunghwak)
- Added `pylibcugraph` utility for setting up return array values ([#2060](https://github.com/rapidsai/cugraph/pull/2060)) [@rlratzel](https://github.com/rlratzel)
- Add node2vec to C API - API PR ([#2059](https://github.com/rapidsai/cugraph/pull/2059)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add CMake `install` rules for tests ([#2057](https://github.com/rapidsai/cugraph/pull/2057)) [@ajschmidt8](https://github.com/ajschmidt8)
- PropertyGraph updates: added features for DGL, improved `extract_subgraph()` and `num_vertices` performance ([#2056](https://github.com/rapidsai/cugraph/pull/2056)) [@rlratzel](https://github.com/rlratzel)
- Update C++ SG and MG Louvain tests to support Rmat and benchmark tests ([#2054](https://github.com/rapidsai/cugraph/pull/2054)) [@ChuckHastings](https://github.com/ChuckHastings)
- Unpin max `dask` and `distributed` versions ([#2053](https://github.com/rapidsai/cugraph/pull/2053)) [@galipremsagar](https://github.com/galipremsagar)
- Removal of remaining DiGraph Python mentions ([#2049](https://github.com/rapidsai/cugraph/pull/2049)) [@betochimas](https://github.com/betochimas)
- Dgl graph store ([#2046](https://github.com/rapidsai/cugraph/pull/2046)) [@BradReesWork](https://github.com/BradReesWork)
- replace `ccache` with `sccache` ([#2045](https://github.com/rapidsai/cugraph/pull/2045)) [@AyodeAwe](https://github.com/AyodeAwe)
- Fix Merge Conflicts for `2024` ([#2040](https://github.com/rapidsai/cugraph/pull/2040)) [@ajschmidt8](https://github.com/ajschmidt8)
- Improve MG PageRank scalability ([#2038](https://github.com/rapidsai/cugraph/pull/2038)) [@seunghwak](https://github.com/seunghwak)
- Created initial list of simple Graph creation tests for nx compatibility ([#2035](https://github.com/rapidsai/cugraph/pull/2035)) [@acostadon](https://github.com/acostadon)
- neighbor sampling in COO/CSR format ([#1982](https://github.com/rapidsai/cugraph/pull/1982)) [@MatthiasKohl](https://github.com/MatthiasKohl)

# cuGraph 22.02.00 (2 Feb 2022)

## 🐛 Bug Fixes

- Always upload libcugraph ([#2041](https://github.com/rapidsai/cugraph/pull/2041)) [@raydouglass](https://github.com/raydouglass)
- Fix Louvain hang in multi-GPU testing ([#2028](https://github.com/rapidsai/cugraph/pull/2028)) [@seunghwak](https://github.com/seunghwak)
- fix bug when calculating the number of vertices ([#1992](https://github.com/rapidsai/cugraph/pull/1992)) [@jnke2016](https://github.com/jnke2016)
- update cuda 11.5 configuration to use clang format 11.1.0 ([#1990](https://github.com/rapidsai/cugraph/pull/1990)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update version in libcugraph_etl CMakeLists.txt to 22.02.00 to match libcugraph ([#1966](https://github.com/rapidsai/cugraph/pull/1966)) [@rlratzel](https://github.com/rlratzel)

## 📖 Documentation

- Initial automated doctest, all current examples now pass, other documentation edits ([#2014](https://github.com/rapidsai/cugraph/pull/2014)) [@betochimas](https://github.com/betochimas)
- Fix README example ([#1981](https://github.com/rapidsai/cugraph/pull/1981)) [@gitbuda](https://github.com/gitbuda)

## 🚀 New Features

- Add SSSP API, test and implementation ([#2016](https://github.com/rapidsai/cugraph/pull/2016)) [@ChuckHastings](https://github.com/ChuckHastings)
- Propose extract_bfs_paths C API ([#1955](https://github.com/rapidsai/cugraph/pull/1955)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🛠️ Improvements

- Do not build CUDA libs in Python jobs ([#2039](https://github.com/rapidsai/cugraph/pull/2039)) [@Ethyling](https://github.com/Ethyling)
- updated for release 22.02 ([#2034](https://github.com/rapidsai/cugraph/pull/2034)) [@BradReesWork](https://github.com/BradReesWork)
- Fix raft git ref ([#2032](https://github.com/rapidsai/cugraph/pull/2032)) [@Ethyling](https://github.com/Ethyling)
- Pin `dask` &amp; `distributed` ([#2031](https://github.com/rapidsai/cugraph/pull/2031)) [@galipremsagar](https://github.com/galipremsagar)
- Fix build script ([#2029](https://github.com/rapidsai/cugraph/pull/2029)) [@Ethyling](https://github.com/Ethyling)
- Prepare upload scripts for Python 3.7 removal ([#2027](https://github.com/rapidsai/cugraph/pull/2027)) [@Ethyling](https://github.com/Ethyling)
- Python API updates to enable explicit control of internal `graph_t` creation and deletion ([#2023](https://github.com/rapidsai/cugraph/pull/2023)) [@rlratzel](https://github.com/rlratzel)
- Updated build.sh help text and test execution steps in SOURCEBUILD.md ([#2020](https://github.com/rapidsai/cugraph/pull/2020)) [@acostadon](https://github.com/acostadon)
- Removed unused CI files ([#2017](https://github.com/rapidsai/cugraph/pull/2017)) [@rlratzel](https://github.com/rlratzel)
- Unpin `dask` and `distributed` ([#2010](https://github.com/rapidsai/cugraph/pull/2010)) [@galipremsagar](https://github.com/galipremsagar)
- Fix call to `getDeviceAttribute` following API change in RMM. ([#2008](https://github.com/rapidsai/cugraph/pull/2008)) [@shwina](https://github.com/shwina)
- drop fa2 cpu code ([#2007](https://github.com/rapidsai/cugraph/pull/2007)) [@BradReesWork](https://github.com/BradReesWork)
- Branch 22.02 merge 21.12 ([#2002](https://github.com/rapidsai/cugraph/pull/2002)) [@rlratzel](https://github.com/rlratzel)
- Update references to CHECK_CUDA, CUDA_CHECK and CUDA_TRY to use new RAFT_ names ([#2000](https://github.com/rapidsai/cugraph/pull/2000)) [@ChuckHastings](https://github.com/ChuckHastings)
- Initial PropertyGraph implementation and tests ([#1999](https://github.com/rapidsai/cugraph/pull/1999)) [@rlratzel](https://github.com/rlratzel)
- Fix optional and cstddef includes ([#1998](https://github.com/rapidsai/cugraph/pull/1998)) [@gitbuda](https://github.com/gitbuda)
- Add optimized 2x string column renumbering code ([#1996](https://github.com/rapidsai/cugraph/pull/1996)) [@chirayuG-nvidia](https://github.com/chirayuG-nvidia)
- Pass RMM memory allocator to cuco ([#1994](https://github.com/rapidsai/cugraph/pull/1994)) [@seunghwak](https://github.com/seunghwak)
- Add missing imports tests ([#1993](https://github.com/rapidsai/cugraph/pull/1993)) [@Ethyling](https://github.com/Ethyling)
- Update ucx-py version on release using rvc ([#1991](https://github.com/rapidsai/cugraph/pull/1991)) [@Ethyling](https://github.com/Ethyling)
- make C++ tests run faster (fewer tests) ([#1989](https://github.com/rapidsai/cugraph/pull/1989)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update the update_frontier_v_push_if_out_nbr primitive &amp; BFS performance ([#1988](https://github.com/rapidsai/cugraph/pull/1988)) [@seunghwak](https://github.com/seunghwak)
- Remove `IncludeCategories` from `.clang-format` ([#1987](https://github.com/rapidsai/cugraph/pull/1987)) [@codereport](https://github.com/codereport)
- Update frontier v push if out nbr prim test ([#1985](https://github.com/rapidsai/cugraph/pull/1985)) [@kaatish](https://github.com/kaatish)
- Pass stream to cuco::static_map ([#1984](https://github.com/rapidsai/cugraph/pull/1984)) [@seunghwak](https://github.com/seunghwak)
- Shutdown the connected scheduler and workers ([#1980](https://github.com/rapidsai/cugraph/pull/1980)) [@jnke2016](https://github.com/jnke2016)
- Use CUB 1.15.0&#39;s new segmented sort ([#1977](https://github.com/rapidsai/cugraph/pull/1977)) [@seunghwak](https://github.com/seunghwak)
- Improve consistency in C++ test case names and add R-mat tests to graph coarsening ([#1976](https://github.com/rapidsai/cugraph/pull/1976)) [@seunghwak](https://github.com/seunghwak)
- 22.02 dep fix ([#1974](https://github.com/rapidsai/cugraph/pull/1974)) [@BradReesWork](https://github.com/BradReesWork)
- Extract paths C API implementation ([#1973](https://github.com/rapidsai/cugraph/pull/1973)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add rmat tests to Louvain C++ unit tests ([#1971](https://github.com/rapidsai/cugraph/pull/1971)) [@ChuckHastings](https://github.com/ChuckHastings)
- Branch 22.02 merge 21.12 ([#1965](https://github.com/rapidsai/cugraph/pull/1965)) [@rlratzel](https://github.com/rlratzel)
- Update to UCX-Py 0.24 ([#1962](https://github.com/rapidsai/cugraph/pull/1962)) [@pentschev](https://github.com/pentschev)
- add rmm pool option for SNMG runs ([#1957](https://github.com/rapidsai/cugraph/pull/1957)) [@jnke2016](https://github.com/jnke2016)
- Branch 22.02 merge 21.12 ([#1953](https://github.com/rapidsai/cugraph/pull/1953)) [@rlratzel](https://github.com/rlratzel)
- Update probability params for RMAT call to match Graph500 ([#1952](https://github.com/rapidsai/cugraph/pull/1952)) [@rlratzel](https://github.com/rlratzel)
- Fix the difference in 2D partitioning of GPUs in python and C++ ([#1950](https://github.com/rapidsai/cugraph/pull/1950)) [@seunghwak](https://github.com/seunghwak)
- Raft Handle Updates to cuGraph ([#1894](https://github.com/rapidsai/cugraph/pull/1894)) [@divyegala](https://github.com/divyegala)
- Remove FAISS dependency, inherit other common dependencies from raft ([#1863](https://github.com/rapidsai/cugraph/pull/1863)) [@trxcllnt](https://github.com/trxcllnt)

# cuGraph 21.12.00 (9 Dec 2021)

## 🚨 Breaking Changes

- Disable HITS and setup 11.5 env ([#1930](https://github.com/rapidsai/cugraph/pull/1930)) [@BradReesWork](https://github.com/BradReesWork)

## 🐛 Bug Fixes

- Updates to `libcugraph_etl` conda recipe for CUDA Enhanced Compatibility ([#1968](https://github.com/rapidsai/cugraph/pull/1968)) [@rlratzel](https://github.com/rlratzel)
- Enforce renumbering for MNMG algos ([#1943](https://github.com/rapidsai/cugraph/pull/1943)) [@jnke2016](https://github.com/jnke2016)
- Bug fix in the R-mat generator ([#1929](https://github.com/rapidsai/cugraph/pull/1929)) [@seunghwak](https://github.com/seunghwak)
- Updates to support correct comparisons of cuDF Series with different names ([#1928](https://github.com/rapidsai/cugraph/pull/1928)) [@rlratzel](https://github.com/rlratzel)
- Updated error message and using a proper TypeError exception when an invalid MultiGraph is passed in ([#1925](https://github.com/rapidsai/cugraph/pull/1925)) [@rlratzel](https://github.com/rlratzel)
- Update calls to cuDF Series ctors, bug fix to `cugraph.subgraph()` for handling non-renumbered Graphs ([#1901](https://github.com/rapidsai/cugraph/pull/1901)) [@rlratzel](https://github.com/rlratzel)
- Fix MG test bug ([#1897](https://github.com/rapidsai/cugraph/pull/1897)) [@seunghwak](https://github.com/seunghwak)
- Temporary workaround for CI issues with 11.0 ([#1883](https://github.com/rapidsai/cugraph/pull/1883)) [@ChuckHastings](https://github.com/ChuckHastings)
- Ensuring dask workers are using local space ([#1879](https://github.com/rapidsai/cugraph/pull/1879)) [@jnke2016](https://github.com/jnke2016)
- Disable WCC test until we get get on an A100 to debug on ([#1870](https://github.com/rapidsai/cugraph/pull/1870)) [@ChuckHastings](https://github.com/ChuckHastings)

## 📖 Documentation

- Enable crosslink to rmm ([#1918](https://github.com/rapidsai/cugraph/pull/1918)) [@AyodeAwe](https://github.com/AyodeAwe)

## 🚀 New Features

- C API Create Graph Implementation ([#1940](https://github.com/rapidsai/cugraph/pull/1940)) [@ChuckHastings](https://github.com/ChuckHastings)
- Count self-loops and multi-edges ([#1939](https://github.com/rapidsai/cugraph/pull/1939)) [@seunghwak](https://github.com/seunghwak)
- Add a new graph primitive to filter edges (extract_if_e) ([#1938](https://github.com/rapidsai/cugraph/pull/1938)) [@seunghwak](https://github.com/seunghwak)
- Add options to drop self-loops &amp; multi_edges in C++ test graph generation ([#1934](https://github.com/rapidsai/cugraph/pull/1934)) [@seunghwak](https://github.com/seunghwak)
- K-core implementation for undirected graphs ([#1933](https://github.com/rapidsai/cugraph/pull/1933)) [@seunghwak](https://github.com/seunghwak)
- K-core decomposition API update ([#1924](https://github.com/rapidsai/cugraph/pull/1924)) [@seunghwak](https://github.com/seunghwak)
- Transpose ([#1834](https://github.com/rapidsai/cugraph/pull/1834)) [@seunghwak](https://github.com/seunghwak)
- Symmetrize ([#1833](https://github.com/rapidsai/cugraph/pull/1833)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Fix Changelog Merge Conflicts for `branch-21.12` ([#1960](https://github.com/rapidsai/cugraph/pull/1960)) [@ajschmidt8](https://github.com/ajschmidt8)
- Pin max `dask` &amp; `distributed` to `2021.11.2` ([#1958](https://github.com/rapidsai/cugraph/pull/1958)) [@galipremsagar](https://github.com/galipremsagar)
- Explicitly install cusolver version with the correct ABI version ([#1954](https://github.com/rapidsai/cugraph/pull/1954)) [@robertmaynard](https://github.com/robertmaynard)
- Upgrade `clang` to `11.1.0` ([#1949](https://github.com/rapidsai/cugraph/pull/1949)) [@galipremsagar](https://github.com/galipremsagar)
- cugraph bring in the same cuco as raft and cudf ([#1945](https://github.com/rapidsai/cugraph/pull/1945)) [@robertmaynard](https://github.com/robertmaynard)
- Re-enable HITS in the python API using the new primitive-based implementation ([#1941](https://github.com/rapidsai/cugraph/pull/1941)) [@rlratzel](https://github.com/rlratzel)
- Accounting for raft::random detail changes ([#1937](https://github.com/rapidsai/cugraph/pull/1937)) [@divyegala](https://github.com/divyegala)
- Use collections.abc.Sequence instead of deprecated collections.Sequence. ([#1932](https://github.com/rapidsai/cugraph/pull/1932)) [@bdice](https://github.com/bdice)
- Update rapids-cmake to 21.12 ([#1931](https://github.com/rapidsai/cugraph/pull/1931)) [@dantegd](https://github.com/dantegd)
- Disable HITS and setup 11.5 env ([#1930](https://github.com/rapidsai/cugraph/pull/1930)) [@BradReesWork](https://github.com/BradReesWork)
- add new demo notebook for louvain ([#1927](https://github.com/rapidsai/cugraph/pull/1927)) [@ChuckHastings](https://github.com/ChuckHastings)
- Ensure empty shuffled columns have the appropriate dtype ([#1926](https://github.com/rapidsai/cugraph/pull/1926)) [@jnke2016](https://github.com/jnke2016)
- improved Nx conversion performance ([#1921](https://github.com/rapidsai/cugraph/pull/1921)) [@BradReesWork](https://github.com/BradReesWork)
- Fix metadata mismatch ([#1920](https://github.com/rapidsai/cugraph/pull/1920)) [@jnke2016](https://github.com/jnke2016)
- Additional improvements to support (key, value) pairs when E/V is small and P is large ([#1919](https://github.com/rapidsai/cugraph/pull/1919)) [@seunghwak](https://github.com/seunghwak)
- Remove unnecessary host barrier synchronization ([#1917](https://github.com/rapidsai/cugraph/pull/1917)) [@seunghwak](https://github.com/seunghwak)
- Reduce MNMG memory requirements ([#1916](https://github.com/rapidsai/cugraph/pull/1916)) [@seunghwak](https://github.com/seunghwak)
- Added separate helpers for moving buffers to either cudf column and series objects ([#1915](https://github.com/rapidsai/cugraph/pull/1915)) [@rlratzel](https://github.com/rlratzel)
- C API for creating a graph ([#1907](https://github.com/rapidsai/cugraph/pull/1907)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add raft ops for reduce_v and transform_reduce_v ([#1902](https://github.com/rapidsai/cugraph/pull/1902)) [@kaatish](https://github.com/kaatish)
- Store benchmark results in json files ([#1900](https://github.com/rapidsai/cugraph/pull/1900)) [@jnke2016](https://github.com/jnke2016)
- HITS primitive based implementation ([#1898](https://github.com/rapidsai/cugraph/pull/1898)) [@kaatish](https://github.com/kaatish)
- Update to UCX-Py 0.23 ([#1895](https://github.com/rapidsai/cugraph/pull/1895)) [@Ethyling](https://github.com/Ethyling)
- Updating WCC/SCC notebook ([#1893](https://github.com/rapidsai/cugraph/pull/1893)) [@BradReesWork](https://github.com/BradReesWork)
- Update input argument check for graph_t constructor and remove expensive input argument check for graph_view_t ([#1890](https://github.com/rapidsai/cugraph/pull/1890)) [@seunghwak](https://github.com/seunghwak)
- Update `conda` recipes for Enhanced Compatibility effort ([#1889](https://github.com/rapidsai/cugraph/pull/1889)) [@ajschmidt8](https://github.com/ajschmidt8)
- Minor code clean-up ([#1888](https://github.com/rapidsai/cugraph/pull/1888)) [@seunghwak](https://github.com/seunghwak)
- Sort local neighbors in the graph adjacency list. ([#1886](https://github.com/rapidsai/cugraph/pull/1886)) [@seunghwak](https://github.com/seunghwak)
- initial creation of libcugraph_etl.so ([#1885](https://github.com/rapidsai/cugraph/pull/1885)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fixing Nx and Graph/DiGraph issues ([#1882](https://github.com/rapidsai/cugraph/pull/1882)) [@BradReesWork](https://github.com/BradReesWork)
- Remove unnecessary explicit template instantiation ([#1878](https://github.com/rapidsai/cugraph/pull/1878)) [@seunghwak](https://github.com/seunghwak)
- node2vec Sampling Implementation ([#1875](https://github.com/rapidsai/cugraph/pull/1875)) [@aschaffer](https://github.com/aschaffer)
- update docstring and examples ([#1866](https://github.com/rapidsai/cugraph/pull/1866)) [@jnke2016](https://github.com/jnke2016)
- Copy v transform reduce out test ([#1856](https://github.com/rapidsai/cugraph/pull/1856)) [@kaatish](https://github.com/kaatish)
- Unpin `dask` &amp; `distributed` ([#1849](https://github.com/rapidsai/cugraph/pull/1849)) [@galipremsagar](https://github.com/galipremsagar)
- Fix automerger for `branch-21.12` ([#1848](https://github.com/rapidsai/cugraph/pull/1848)) [@galipremsagar](https://github.com/galipremsagar)
- Extract BFS paths SG implementation ([#1838](https://github.com/rapidsai/cugraph/pull/1838)) [@ChuckHastings](https://github.com/ChuckHastings)
- Initial cuGraph C API - biased RW, C tests, script updates, cmake files, C library helpers ([#1799](https://github.com/rapidsai/cugraph/pull/1799)) [@aschaffer](https://github.com/aschaffer)

# cuGraph 21.10.00 (7 Oct 2021)

## 🚨 Breaking Changes

- remove tsp implementation from 21.10 ([#1812](https://github.com/rapidsai/cugraph/pull/1812)) [@ChuckHastings](https://github.com/ChuckHastings)
- multi seeds BFS with one seed per component ([#1591](https://github.com/rapidsai/cugraph/pull/1591)) [@afender](https://github.com/afender)

## 🐛 Bug Fixes

- make_zip_iterator should be on a make_tuple ([#1857](https://github.com/rapidsai/cugraph/pull/1857)) [@ChuckHastings](https://github.com/ChuckHastings)
- Removed NetworkX requirement for type checks, fixed docstring, added new docstrings, import cleanups ([#1853](https://github.com/rapidsai/cugraph/pull/1853)) [@rlratzel](https://github.com/rlratzel)
- Temporarily disable input argument checks for a currently disabled feature ([#1840](https://github.com/rapidsai/cugraph/pull/1840)) [@seunghwak](https://github.com/seunghwak)
- Changed value of the expensive check param to `false` in `populate_graph_container` ([#1839](https://github.com/rapidsai/cugraph/pull/1839)) [@rlratzel](https://github.com/rlratzel)
- Accommodate cudf change to is_string_dtype method ([#1827](https://github.com/rapidsai/cugraph/pull/1827)) [@ChuckHastings](https://github.com/ChuckHastings)
- Changed code to disable `k_truss` on CUDA 11.4 differently ([#1811](https://github.com/rapidsai/cugraph/pull/1811)) [@rlratzel](https://github.com/rlratzel)
- Clean-up artifacts from the multi-source BFS PR ([#1591) (#1804](https://github.com/rapidsai/cugraph/pull/1591) (#1804)) [@seunghwak](https://github.com/seunghwak)
- MG WCC bug fix ([#1802](https://github.com/rapidsai/cugraph/pull/1802)) [@seunghwak](https://github.com/seunghwak)
- Fix MG Louvain test compile errors ([#1797](https://github.com/rapidsai/cugraph/pull/1797)) [@seunghwak](https://github.com/seunghwak)
- force_atlas2 to support nx hypercube_graph ([#1779](https://github.com/rapidsai/cugraph/pull/1779)) [@jnke2016](https://github.com/jnke2016)
- Bug louvain reverted fix ([#1766](https://github.com/rapidsai/cugraph/pull/1766)) [@ChuckHastings](https://github.com/ChuckHastings)
- Bug dask cudf personalization ([#1764](https://github.com/rapidsai/cugraph/pull/1764)) [@Iroy30](https://github.com/Iroy30)

## 📖 Documentation

- updated to new doc theme ([#1793](https://github.com/rapidsai/cugraph/pull/1793)) [@BradReesWork](https://github.com/BradReesWork)
- Change python docs to pydata theme ([#1785](https://github.com/rapidsai/cugraph/pull/1785)) [@galipremsagar](https://github.com/galipremsagar)
- Initial doc update for running the python E2E benchmarks in a MNMG environment. ([#1781](https://github.com/rapidsai/cugraph/pull/1781)) [@rlratzel](https://github.com/rlratzel)

## 🚀 New Features

- C++ benchmarking for additional algorithms ([#1762](https://github.com/rapidsai/cugraph/pull/1762)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Updating cuco to latest ([#1859](https://github.com/rapidsai/cugraph/pull/1859)) [@BradReesWork](https://github.com/BradReesWork)
- fix benchmark exit status ([#1850](https://github.com/rapidsai/cugraph/pull/1850)) [@jnke2016](https://github.com/jnke2016)
- add try/catch for python-louvain ([#1842](https://github.com/rapidsai/cugraph/pull/1842)) [@BradReesWork](https://github.com/BradReesWork)
- Pin max dask and distributed versions to 2021.09.1 ([#1841](https://github.com/rapidsai/cugraph/pull/1841)) [@galipremsagar](https://github.com/galipremsagar)
- add compiler version checks to cmake to fail early ([#1836](https://github.com/rapidsai/cugraph/pull/1836)) [@ChuckHastings](https://github.com/ChuckHastings)
- Make sure we keep the rapids-cmake and cugraph cal version in sync ([#1830](https://github.com/rapidsai/cugraph/pull/1830)) [@robertmaynard](https://github.com/robertmaynard)
- Remove obsolete file ([#1829](https://github.com/rapidsai/cugraph/pull/1829)) [@ChuckHastings](https://github.com/ChuckHastings)
- Improve memory scaling for low average vertex degree graphs &amp; many GPUs ([#1823](https://github.com/rapidsai/cugraph/pull/1823)) [@seunghwak](https://github.com/seunghwak)
- Added the reduction op input parameter to host_scalar_(all)reduce utility functions. ([#1822](https://github.com/rapidsai/cugraph/pull/1822)) [@seunghwak](https://github.com/seunghwak)
- Count if e test ([#1821](https://github.com/rapidsai/cugraph/pull/1821)) [@kaatish](https://github.com/kaatish)
- Added Sorensen algorithm to Python API ([#1820](https://github.com/rapidsai/cugraph/pull/1820)) [@jnke2016](https://github.com/jnke2016)
- Updated to enforce only supported dtypes, changed to use legacy connected_components API ([#1817](https://github.com/rapidsai/cugraph/pull/1817)) [@rlratzel](https://github.com/rlratzel)
- Group return values of renumber_edgelist and input parameters of graph_t &amp; graph_view_t constructors. ([#1816](https://github.com/rapidsai/cugraph/pull/1816)) [@seunghwak](https://github.com/seunghwak)
- remove tsp implementation from 21.10 ([#1812](https://github.com/rapidsai/cugraph/pull/1812)) [@ChuckHastings](https://github.com/ChuckHastings)
- Changed pylibcugraph connected_components APIs to use duck typing for CAI inputs, added doc placeholders ([#1810](https://github.com/rapidsai/cugraph/pull/1810)) [@rlratzel](https://github.com/rlratzel)
- Add new new raft symlink path to .gitignore ([#1808](https://github.com/rapidsai/cugraph/pull/1808)) [@trxcllnt](https://github.com/trxcllnt)
- Initial version of `pylibcugraph` conda package and CI build script updates ([#1806](https://github.com/rapidsai/cugraph/pull/1806)) [@rlratzel](https://github.com/rlratzel)
- Also building cpp MG tests as part of conda/CI libcugraph builds ([#1805](https://github.com/rapidsai/cugraph/pull/1805)) [@rlratzel](https://github.com/rlratzel)
- Split many files to separate SG from MG template instantiations ([#1803](https://github.com/rapidsai/cugraph/pull/1803)) [@ChuckHastings](https://github.com/ChuckHastings)
- Graph primitives memory scaling improvements for low average vertex degree graphs and many GPUs (Part 1) ([#1801](https://github.com/rapidsai/cugraph/pull/1801)) [@seunghwak](https://github.com/seunghwak)
- Pylibcugraph connected components ([#1800](https://github.com/rapidsai/cugraph/pull/1800)) [@Iroy30](https://github.com/Iroy30)
- Transform Reduce E test ([#1798](https://github.com/rapidsai/cugraph/pull/1798)) [@kaatish](https://github.com/kaatish)
- Update with rapids cmake new features ([#1790](https://github.com/rapidsai/cugraph/pull/1790)) [@robertmaynard](https://github.com/robertmaynard)
- Update thrust/RMM deprecated calls ([#1789](https://github.com/rapidsai/cugraph/pull/1789)) [@dantegd](https://github.com/dantegd)
- Update UCX-Py to 0.22 ([#1788](https://github.com/rapidsai/cugraph/pull/1788)) [@pentschev](https://github.com/pentschev)
- Initial version of `pylibcugraph` source tree and build script updates ([#1787](https://github.com/rapidsai/cugraph/pull/1787)) [@rlratzel](https://github.com/rlratzel)
- Fix Forward-Merge Conflicts ([#1786](https://github.com/rapidsai/cugraph/pull/1786)) [@ajschmidt8](https://github.com/ajschmidt8)
- add conda environment for CUDA 11.4 ([#1784](https://github.com/rapidsai/cugraph/pull/1784)) [@seunghwak](https://github.com/seunghwak)
- Temporarily pin RMM while refactor removes deprecated calls ([#1775](https://github.com/rapidsai/cugraph/pull/1775)) [@dantegd](https://github.com/dantegd)
- MNMG memory footprint improvement for low average vertex degree graphs (part 2) ([#1774](https://github.com/rapidsai/cugraph/pull/1774)) [@seunghwak](https://github.com/seunghwak)
- Fix unused variables/parameters warnings ([#1772](https://github.com/rapidsai/cugraph/pull/1772)) [@seunghwak](https://github.com/seunghwak)
- MNMG memory footprint improvement for low average vertex degree graphs (part 1) ([#1769](https://github.com/rapidsai/cugraph/pull/1769)) [@seunghwak](https://github.com/seunghwak)
- Transform reduce v test ([#1768](https://github.com/rapidsai/cugraph/pull/1768)) [@kaatish](https://github.com/kaatish)
- Move experimental source files and a few implementation headers ([#1763](https://github.com/rapidsai/cugraph/pull/1763)) [@ChuckHastings](https://github.com/ChuckHastings)
- updating notebooks ([#1761](https://github.com/rapidsai/cugraph/pull/1761)) [@BradReesWork](https://github.com/BradReesWork)
- consolidate tests to use the fixture dask_client ([#1758](https://github.com/rapidsai/cugraph/pull/1758)) [@jnke2016](https://github.com/jnke2016)
- Move all new graph objects out of experimental namespace ([#1757](https://github.com/rapidsai/cugraph/pull/1757)) [@ChuckHastings](https://github.com/ChuckHastings)
- C++ benchmarking for MG PageRank ([#1755](https://github.com/rapidsai/cugraph/pull/1755)) [@seunghwak](https://github.com/seunghwak)
- Move legacy implementations into legacy directories ([#1752](https://github.com/rapidsai/cugraph/pull/1752)) [@ChuckHastings](https://github.com/ChuckHastings)
- Remove hardcoded Pagerank dtype ([#1751](https://github.com/rapidsai/cugraph/pull/1751)) [@jnke2016](https://github.com/jnke2016)
- Add python end to end benchmark and create new directories ([#1750](https://github.com/rapidsai/cugraph/pull/1750)) [@jnke2016](https://github.com/jnke2016)
- Modify MNMG louvain to support an empty vertex partition ([#1744](https://github.com/rapidsai/cugraph/pull/1744)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fea renumbering test ([#1742](https://github.com/rapidsai/cugraph/pull/1742)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix auto-merger for Branch 21.10 coming from 21.08 ([#1740](https://github.com/rapidsai/cugraph/pull/1740)) [@galipremsagar](https://github.com/galipremsagar)
- Use the new RAPIDS.cmake to fetch rapids-cmake ([#1734](https://github.com/rapidsai/cugraph/pull/1734)) [@robertmaynard](https://github.com/robertmaynard)
- Biased Random Walks for GNN ([#1732](https://github.com/rapidsai/cugraph/pull/1732)) [@aschaffer](https://github.com/aschaffer)
- Updated MG python tests to run in single and multi-node environments ([#1731](https://github.com/rapidsai/cugraph/pull/1731)) [@rlratzel](https://github.com/rlratzel)
- ENH Replace gpuci_conda_retry with gpuci_mamba_retry ([#1720](https://github.com/rapidsai/cugraph/pull/1720)) [@dillon-cullinan](https://github.com/dillon-cullinan)
- Apply modifications to account for RAFT changes ([#1707](https://github.com/rapidsai/cugraph/pull/1707)) [@viclafargue](https://github.com/viclafargue)
- multi seeds BFS with one seed per component ([#1591](https://github.com/rapidsai/cugraph/pull/1591)) [@afender](https://github.com/afender)

# cuGraph 21.08.00 (4 Aug 2021)

## 🚨 Breaking Changes

- Removed depricated code ([#1705](https://github.com/rapidsai/cugraph/pull/1705)) [@BradReesWork](https://github.com/BradReesWork)
- Delete legacy renumbering implementation ([#1681](https://github.com/rapidsai/cugraph/pull/1681)) [@ChuckHastings](https://github.com/ChuckHastings)
- Migrate old graph to legacy directory/namespace ([#1675](https://github.com/rapidsai/cugraph/pull/1675)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🐛 Bug Fixes

- Changed cuco cmake function to return early if cuco has already been added as a target ([#1746](https://github.com/rapidsai/cugraph/pull/1746)) [@rlratzel](https://github.com/rlratzel)
- revert cuco to latest dev branch, issues should be fixed ([#1721](https://github.com/rapidsai/cugraph/pull/1721)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix `conda` uploads ([#1712](https://github.com/rapidsai/cugraph/pull/1712)) [@ajschmidt8](https://github.com/ajschmidt8)
- Updated for CUDA-specific py packages ([#1709](https://github.com/rapidsai/cugraph/pull/1709)) [@rlratzel](https://github.com/rlratzel)
- Use `library_dirs` for cython linking, link cudatoolkit libs, allow setting UCX install location ([#1698](https://github.com/rapidsai/cugraph/pull/1698)) [@trxcllnt](https://github.com/trxcllnt)
- Fix the Louvain failure with 64 bit vertex IDs ([#1696](https://github.com/rapidsai/cugraph/pull/1696)) [@seunghwak](https://github.com/seunghwak)
- Use nested include in destination of install headers to avoid docker permission issues ([#1656](https://github.com/rapidsai/cugraph/pull/1656)) [@dantegd](https://github.com/dantegd)
- Added accidentally-removed cpp-mgtests target back to the valid args list ([#1652](https://github.com/rapidsai/cugraph/pull/1652)) [@rlratzel](https://github.com/rlratzel)
- Update UCX-Py version to 0.21 ([#1650](https://github.com/rapidsai/cugraph/pull/1650)) [@pentschev](https://github.com/pentschev)

## 📖 Documentation

- Docs for RMAT ([#1735](https://github.com/rapidsai/cugraph/pull/1735)) [@BradReesWork](https://github.com/BradReesWork)
- Doc updates ([#1719](https://github.com/rapidsai/cugraph/pull/1719)) [@BradReesWork](https://github.com/BradReesWork)

## 🚀 New Features

- Fea cleanup stream part1 ([#1653](https://github.com/rapidsai/cugraph/pull/1653)) [@ChuckHastings](https://github.com/ChuckHastings)

## 🛠️ Improvements

- Pinning cuco to a specific commit hash for release ([#1741](https://github.com/rapidsai/cugraph/pull/1741)) [@rlratzel](https://github.com/rlratzel)
- Pin max version for `dask` &amp; `distributed` ([#1736](https://github.com/rapidsai/cugraph/pull/1736)) [@galipremsagar](https://github.com/galipremsagar)
- Fix libfaiss dependency to not expressly depend on conda-forge ([#1728](https://github.com/rapidsai/cugraph/pull/1728)) [@Ethyling](https://github.com/Ethyling)
- Fix MG_test bug ([#1718](https://github.com/rapidsai/cugraph/pull/1718)) [@jnke2016](https://github.com/jnke2016)
- Cascaded dispatch for type-erased API ([#1711](https://github.com/rapidsai/cugraph/pull/1711)) [@aschaffer](https://github.com/aschaffer)
- ReduceV test ([#1710](https://github.com/rapidsai/cugraph/pull/1710)) [@kaatish](https://github.com/kaatish)
- Removed depricated code ([#1705](https://github.com/rapidsai/cugraph/pull/1705)) [@BradReesWork](https://github.com/BradReesWork)
- Delete unused/out-dated primitives ([#1704](https://github.com/rapidsai/cugraph/pull/1704)) [@seunghwak](https://github.com/seunghwak)
- Update primitives to support DCSR (DCSC) segments (Part 2/2) ([#1703](https://github.com/rapidsai/cugraph/pull/1703)) [@seunghwak](https://github.com/seunghwak)
- Fea speedup compile ([#1702](https://github.com/rapidsai/cugraph/pull/1702)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update `conda` environment name for CI ([#1699](https://github.com/rapidsai/cugraph/pull/1699)) [@ajschmidt8](https://github.com/ajschmidt8)
- Count if test ([#1697](https://github.com/rapidsai/cugraph/pull/1697)) [@kaatish](https://github.com/kaatish)
- replace cudf assert_eq ([#1693](https://github.com/rapidsai/cugraph/pull/1693)) [@jnke2016](https://github.com/jnke2016)
- Fix int64 vertex_t ([#1691](https://github.com/rapidsai/cugraph/pull/1691)) [@Iroy30](https://github.com/Iroy30)
- Update primitives to support DCSR (DCSC) segments (Part 1) ([#1690](https://github.com/rapidsai/cugraph/pull/1690)) [@seunghwak](https://github.com/seunghwak)
- remove hardcoded dtype ([#1689](https://github.com/rapidsai/cugraph/pull/1689)) [@Iroy30](https://github.com/Iroy30)
- Updating Clang Version to 11.0.0 ([#1688](https://github.com/rapidsai/cugraph/pull/1688)) [@codereport](https://github.com/codereport)
- `CHECK_CUDA` macros in debug builds ([#1687](https://github.com/rapidsai/cugraph/pull/1687)) [@trxcllnt](https://github.com/trxcllnt)
- fixing symmetrize_ddf ([#1686](https://github.com/rapidsai/cugraph/pull/1686)) [@jnke2016](https://github.com/jnke2016)
- Improve Random Walks performance ([#1685](https://github.com/rapidsai/cugraph/pull/1685)) [@aschaffer](https://github.com/aschaffer)
- Use the 21.08 branch of rapids-cmake as rmm requires it ([#1683](https://github.com/rapidsai/cugraph/pull/1683)) [@robertmaynard](https://github.com/robertmaynard)
- Delete legacy renumbering implementation ([#1681](https://github.com/rapidsai/cugraph/pull/1681)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fix vertex partition offsets ([#1680](https://github.com/rapidsai/cugraph/pull/1680)) [@Iroy30](https://github.com/Iroy30)
- Ues std::optional (or thrust::optional) for optional parameters &amp; first part of DCSR (DCSC) implementation. ([#1676](https://github.com/rapidsai/cugraph/pull/1676)) [@seunghwak](https://github.com/seunghwak)
- Migrate old graph to legacy directory/namespace ([#1675](https://github.com/rapidsai/cugraph/pull/1675)) [@ChuckHastings](https://github.com/ChuckHastings)
- Expose epsilon parameter (precision) through python layer ([#1674](https://github.com/rapidsai/cugraph/pull/1674)) [@ChuckHastings](https://github.com/ChuckHastings)
- Fea hungarian expose precision ([#1673](https://github.com/rapidsai/cugraph/pull/1673)) [@ChuckHastings](https://github.com/ChuckHastings)
- Branch 21.08 merge 21.06 ([#1672](https://github.com/rapidsai/cugraph/pull/1672)) [@BradReesWork](https://github.com/BradReesWork)
- Update pins to Dask/Distributed &gt;= 2021.6.0 ([#1666](https://github.com/rapidsai/cugraph/pull/1666)) [@pentschev](https://github.com/pentschev)
- Fix conflicts in `1643` ([#1651](https://github.com/rapidsai/cugraph/pull/1651)) [@ajschmidt8](https://github.com/ajschmidt8)
- Rename include/cugraph/patterns to include/cugraph/prims ([#1644](https://github.com/rapidsai/cugraph/pull/1644)) [@seunghwak](https://github.com/seunghwak)
- Fix merge conflicts in 1631 ([#1639](https://github.com/rapidsai/cugraph/pull/1639)) [@ajschmidt8](https://github.com/ajschmidt8)
- Update to changed `rmm::device_scalar` API ([#1637](https://github.com/rapidsai/cugraph/pull/1637)) [@harrism](https://github.com/harrism)
- Fix merge conflicts ([#1614](https://github.com/rapidsai/cugraph/pull/1614)) [@ajschmidt8](https://github.com/ajschmidt8)

# cuGraph 21.06.00 (9 Jun 2021)

## 🐛 Bug Fixes

- Delete CUDA_ARCHITECTURES=OFF ([#1638](https://github.com/rapidsai/cugraph/pull/1638)) [@seunghwak](https://github.com/seunghwak)
- transform_reduce_e bug fixes ([#1633](https://github.com/rapidsai/cugraph/pull/1633)) [@ChuckHastings](https://github.com/ChuckHastings)
- Correct install path for include folder to avoid double nesting ([#1630](https://github.com/rapidsai/cugraph/pull/1630)) [@dantegd](https://github.com/dantegd)
- Remove thread local thrust::sort (thrust::sort with the execution policy thrust::seq) from copy_v_transform_reduce_key_aggregated_out_nbr ([#1627](https://github.com/rapidsai/cugraph/pull/1627)) [@seunghwak](https://github.com/seunghwak)

## 🚀 New Features

- SG &amp; MG Weakly Connected Components ([#1604](https://github.com/rapidsai/cugraph/pull/1604)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Remove Pascal guard and test cuGraph use of cuco::static_map on Pascal ([#1640](https://github.com/rapidsai/cugraph/pull/1640)) [@seunghwak](https://github.com/seunghwak)
- Upgraded recipe and dev envs to NCCL 2.9.9 ([#1636](https://github.com/rapidsai/cugraph/pull/1636)) [@rlratzel](https://github.com/rlratzel)
- Use UCX-Py 0.20 ([#1634](https://github.com/rapidsai/cugraph/pull/1634)) [@jakirkham](https://github.com/jakirkham)
- Updated dependencies for CalVer ([#1629](https://github.com/rapidsai/cugraph/pull/1629)) [@rlratzel](https://github.com/rlratzel)
- MG WCC improvements ([#1628](https://github.com/rapidsai/cugraph/pull/1628)) [@seunghwak](https://github.com/seunghwak)
- Initialize force_atlas2 `old_forces` device_uvector, use new `rmm::exec_policy` ([#1625](https://github.com/rapidsai/cugraph/pull/1625)) [@trxcllnt](https://github.com/trxcllnt)
- Fix developer guide examples for device_buffer ([#1619](https://github.com/rapidsai/cugraph/pull/1619)) [@harrism](https://github.com/harrism)
- Pass rmm memory allocator to cuco::static_map ([#1617](https://github.com/rapidsai/cugraph/pull/1617)) [@seunghwak](https://github.com/seunghwak)
- Undo disabling MG C++ testing outputs for non-root processes ([#1615](https://github.com/rapidsai/cugraph/pull/1615)) [@seunghwak](https://github.com/seunghwak)
- WCC bindings ([#1612](https://github.com/rapidsai/cugraph/pull/1612)) [@Iroy30](https://github.com/Iroy30)
- address &#39;ValueError: Series contains NULL values&#39; from from_cudf_edge… ([#1610](https://github.com/rapidsai/cugraph/pull/1610)) [@mattf](https://github.com/mattf)
- Fea rmm device buffer change ([#1609](https://github.com/rapidsai/cugraph/pull/1609)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update `CHANGELOG.md` links for calver ([#1608](https://github.com/rapidsai/cugraph/pull/1608)) [@ajschmidt8](https://github.com/ajschmidt8)
- Handle int64 in force atlas wrapper and update to uvector ([#1607](https://github.com/rapidsai/cugraph/pull/1607)) [@hlinsen](https://github.com/hlinsen)
- Update docs build script ([#1606](https://github.com/rapidsai/cugraph/pull/1606)) [@ajschmidt8](https://github.com/ajschmidt8)
- WCC performance/memory footprint optimization ([#1605](https://github.com/rapidsai/cugraph/pull/1605)) [@seunghwak](https://github.com/seunghwak)
- adding test graphs - part 2 ([#1603](https://github.com/rapidsai/cugraph/pull/1603)) [@ChuckHastings](https://github.com/ChuckHastings)
- Update the Random Walk binding ([#1599](https://github.com/rapidsai/cugraph/pull/1599)) [@Iroy30](https://github.com/Iroy30)
- Add mnmg out degree ([#1592](https://github.com/rapidsai/cugraph/pull/1592)) [@Iroy30](https://github.com/Iroy30)
- Update `cugraph` to with newest CMake features, including CPM for dependencies ([#1585](https://github.com/rapidsai/cugraph/pull/1585)) [@robertmaynard](https://github.com/robertmaynard)
- Implement Graph Batching functionality ([#1580](https://github.com/rapidsai/cugraph/pull/1580)) [@aschaffer](https://github.com/aschaffer)
- add multi-column support in algorithms - part 2 ([#1571](https://github.com/rapidsai/cugraph/pull/1571)) [@Iroy30](https://github.com/Iroy30)

# cuGraph 0.19.0 (21 Apr 2021)

## 🐛 Bug Fixes

- Fixed copyright date and format ([#1526](https://github.com//rapidsai/cugraph/pull/1526)) [@rlratzel](https://github.com/rlratzel)
- fix mg_renumber non-deterministic errors ([#1523](https://github.com//rapidsai/cugraph/pull/1523)) [@Iroy30](https://github.com/Iroy30)
- Updated NetworkX version to 2.5.1 ([#1510](https://github.com//rapidsai/cugraph/pull/1510)) [@rlratzel](https://github.com/rlratzel)
- pascal renumbering fix ([#1505](https://github.com//rapidsai/cugraph/pull/1505)) [@Iroy30](https://github.com/Iroy30)
- Fix MNMG test failures and skip tests that are not supported on Pascal ([#1498](https://github.com//rapidsai/cugraph/pull/1498)) [@jnke2016](https://github.com/jnke2016)
- Revert &quot;Update conda recipes pinning of repo dependencies&quot; ([#1493](https://github.com//rapidsai/cugraph/pull/1493)) [@raydouglass](https://github.com/raydouglass)
- Update conda recipes pinning of repo dependencies ([#1485](https://github.com//rapidsai/cugraph/pull/1485)) [@mike-wendt](https://github.com/mike-wendt)
- Update to make notebook_list.py compatible with numba 0.53 ([#1455](https://github.com//rapidsai/cugraph/pull/1455)) [@rlratzel](https://github.com/rlratzel)
- Fix bugs in copy_v_transform_reduce_key_aggregated_out_nbr &amp; groupby_gpuid_and_shuffle ([#1434](https://github.com//rapidsai/cugraph/pull/1434)) [@seunghwak](https://github.com/seunghwak)
- update default path of setup to use the new directory paths in build … ([#1425](https://github.com//rapidsai/cugraph/pull/1425)) [@ChuckHastings](https://github.com/ChuckHastings)

## 📖 Documentation

- Create C++ documentation ([#1489](https://github.com//rapidsai/cugraph/pull/1489)) [@ChuckHastings](https://github.com/ChuckHastings)
- Create cuGraph developers guide ([#1431](https://github.com//rapidsai/cugraph/pull/1431)) [@ChuckHastings](https://github.com/ChuckHastings)
- Add boost 1.0 license file. ([#1401](https://github.com//rapidsai/cugraph/pull/1401)) [@seunghwak](https://github.com/seunghwak)

## 🚀 New Features

- Implement C/CUDA RandomWalks functionality ([#1439](https://github.com//rapidsai/cugraph/pull/1439)) [@aschaffer](https://github.com/aschaffer)
- Add R-mat generator ([#1411](https://github.com//rapidsai/cugraph/pull/1411)) [@seunghwak](https://github.com/seunghwak)

## 🛠️ Improvements

- Random Walks - Python Bindings ([#1516](https://github.com//rapidsai/cugraph/pull/1516)) [@jnke2016](https://github.com/jnke2016)
- Updating RAFT tag ([#1509](https://github.com//rapidsai/cugraph/pull/1509)) [@afender](https://github.com/afender)
- Clean up nullptr cuda_stream_view arguments ([#1504](https://github.com//rapidsai/cugraph/pull/1504)) [@hlinsen](https://github.com/hlinsen)
- Reduce the size of the cugraph libraries ([#1503](https://github.com//rapidsai/cugraph/pull/1503)) [@robertmaynard](https://github.com/robertmaynard)
- Add indirection and replace algorithms with new renumbering ([#1484](https://github.com//rapidsai/cugraph/pull/1484)) [@Iroy30](https://github.com/Iroy30)
- Multiple graph generator with power law distribution on sizes ([#1483](https://github.com//rapidsai/cugraph/pull/1483)) [@afender](https://github.com/afender)
- TSP solver bug fix ([#1480](https://github.com//rapidsai/cugraph/pull/1480)) [@hlinsen](https://github.com/hlinsen)
- Added cmake function and .hpp template for generating version_config.hpp file. ([#1476](https://github.com//rapidsai/cugraph/pull/1476)) [@rlratzel](https://github.com/rlratzel)
- Fix for bug in SCC on self-loops ([#1475](https://github.com//rapidsai/cugraph/pull/1475)) [@aschaffer](https://github.com/aschaffer)
- MS BFS python APIs + EgoNet updates ([#1469](https://github.com//rapidsai/cugraph/pull/1469)) [@afender](https://github.com/afender)
- Removed unused dependencies from libcugraph recipe, moved non-test script code from test script to gpu build script ([#1468](https://github.com//rapidsai/cugraph/pull/1468)) [@rlratzel](https://github.com/rlratzel)
- Remove literals passed to `device_uvector::set_element_async` ([#1453](https://github.com//rapidsai/cugraph/pull/1453)) [@harrism](https://github.com/harrism)
- ENH Change conda build directories to work with ccache ([#1452](https://github.com//rapidsai/cugraph/pull/1452)) [@dillon-cullinan](https://github.com/dillon-cullinan)
- Updating docs ([#1448](https://github.com//rapidsai/cugraph/pull/1448)) [@BradReesWork](https://github.com/BradReesWork)
- Improve graph primitives performance on graphs with widely varying vertex degrees ([#1447](https://github.com//rapidsai/cugraph/pull/1447)) [@seunghwak](https://github.com/seunghwak)
- Update Changelog Link ([#1446](https://github.com//rapidsai/cugraph/pull/1446)) [@ajschmidt8](https://github.com/ajschmidt8)
- Updated NCCL to version 2.8.4 ([#1445](https://github.com//rapidsai/cugraph/pull/1445)) [@BradReesWork](https://github.com/BradReesWork)
- Update FAISS to 1.7.0 ([#1444](https://github.com//rapidsai/cugraph/pull/1444)) [@BradReesWork](https://github.com/BradReesWork)
- Update graph partitioning scheme ([#1443](https://github.com//rapidsai/cugraph/pull/1443)) [@seunghwak](https://github.com/seunghwak)
- Add additional datasets to improve coverage ([#1441](https://github.com//rapidsai/cugraph/pull/1441)) [@jnke2016](https://github.com/jnke2016)
- Update C++ MG PageRank and SG PageRank, Katz Centrality, BFS, and SSSP to use the new R-mat graph generator ([#1438](https://github.com//rapidsai/cugraph/pull/1438)) [@seunghwak](https://github.com/seunghwak)
- Remove raft handle duplication ([#1436](https://github.com//rapidsai/cugraph/pull/1436)) [@Iroy30](https://github.com/Iroy30)
- Streams infra + support in egonet ([#1435](https://github.com//rapidsai/cugraph/pull/1435)) [@afender](https://github.com/afender)
- Prepare Changelog for Automation ([#1433](https://github.com//rapidsai/cugraph/pull/1433)) [@ajschmidt8](https://github.com/ajschmidt8)
- Update 0.18 changelog entry ([#1429](https://github.com//rapidsai/cugraph/pull/1429)) [@ajschmidt8](https://github.com/ajschmidt8)
- Update and Test Renumber bindings ([#1427](https://github.com//rapidsai/cugraph/pull/1427)) [@Iroy30](https://github.com/Iroy30)
- Update Louvain to use new graph primitives and pattern accelerators ([#1423](https://github.com//rapidsai/cugraph/pull/1423)) [@ChuckHastings](https://github.com/ChuckHastings)
- Replace rmm::device_vector &amp; thrust::host_vector with rmm::device_uvector &amp; std::vector, respectively. ([#1421](https://github.com//rapidsai/cugraph/pull/1421)) [@seunghwak](https://github.com/seunghwak)
- Update C++ MG PageRank test ([#1419](https://github.com//rapidsai/cugraph/pull/1419)) [@seunghwak](https://github.com/seunghwak)
- ENH Build with `cmake --build` &amp; Pass ccache variables to conda recipe &amp; use Ninja in CI ([#1415](https://github.com//rapidsai/cugraph/pull/1415)) [@Ethyling](https://github.com/Ethyling)
- Adding new primitives: copy_v_transform_reduce_key_aggregated_out_nbr &amp; transform_reduce_by_adj_matrix_row|col_key_e bug fixes ([#1399](https://github.com//rapidsai/cugraph/pull/1399)) [@seunghwak](https://github.com/seunghwak)
- Add new primitives: compute_in|out_degrees, compute_in|out_weight_sums to graph_view_t ([#1394](https://github.com//rapidsai/cugraph/pull/1394)) [@seunghwak](https://github.com/seunghwak)
- Rename sort_and_shuffle to groupby_gpuid_and_shuffle ([#1392](https://github.com//rapidsai/cugraph/pull/1392)) [@seunghwak](https://github.com/seunghwak)
- Matching updates for RAFT comms updates (device_sendrecv, device_multicast_sendrecv, gather, gatherv) ([#1391](https://github.com//rapidsai/cugraph/pull/1391)) [@seunghwak](https://github.com/seunghwak)
- Fix forward-merge conflicts for #1370 ([#1377](https://github.com//rapidsai/cugraph/pull/1377)) [@ajschmidt8](https://github.com/ajschmidt8)
- Add utility function for computing a secondary cost for BFS and SSSP output ([#1376](https://github.com//rapidsai/cugraph/pull/1376)) [@hlinsen](https://github.com/hlinsen)

# cuGraph 0.18.0 (24 Feb 2021)

## Bug Fixes 🐛

- Fixed TSP returned routes (#1412) @hlinsen
- Updated CI scripts to use a different error handling convention, updated LD_LIBRARY_PATH for project flash runs (#1386) @rlratzel
- Bug fixes for MNMG coarsen_graph, renumber_edgelist, relabel (#1364) @seunghwak
- Set a specific known working commit hash for gunrock instead of &quot;dev&quot; (#1336) @rlratzel
- Updated git utils used by copyright.py for compatibility with current CI env (#1325) @rlratzel
- Fix MNMG Louvain tests on Pascal architecture (#1322) @ChuckHastings
- FIX Set bash trap after PATH is updated (#1321) @dillon-cullinan
- Fix graph nodes function and renumbering from series (#1319) @Iroy30
- Fix Branch 0.18 merge 0.17 (#1314) @BradReesWork
- Fix EXPERIMENTAL_LOUVAIN_TEST on Pascal (#1312) @ChuckHastings
- Updated cuxfilter to 0.18, removed datashader indirect dependency in conda dev .yml files (#1311) @rlratzel
- Update SG PageRank C++ tests (#1307) @seunghwak

## Documentation 📖

- Enabled MultiGraph class and tests, updated SOURCEBUILD.md to include the latest build.sh options (#1351) @rlratzel

## New Features 🚀

- New EgoNet extractor (#1365) @afender
- Implement induced subgraph extraction primitive (SG C++) (#1354) @seunghwak

## Improvements 🛠️

- Update stale GHA with exemptions &amp; new labels (#1413) @mike-wendt
- Add GHA to mark issues/prs as stale/rotten (#1408) @Ethyling
- update subgraph tests and remove legacy pagerank (#1378) @Iroy30
- Update the conda environments and README file (#1369) @BradReesWork
- Prepare Changelog for Automation (#1368) @ajschmidt8
- Update CMakeLists.txt files for consistency with RAPIDS and to support cugraph as an external project and other tech debt removal (#1367) @rlratzel
- Use new coarsen_graph primitive in Louvain (#1362) @ChuckHastings
- Added initial infrastructure for MG C++ testing and a Pagerank MG test using it (#1361) @rlratzel
- Add SG TSP (#1360) @hlinsen
- Build a Dendrogram class, adapt Louvain/Leiden/ECG to use it (#1359) @ChuckHastings
- Auto-label PRs based on their content (#1358) @jolorunyomi
- Implement MNMG Renumber (#1355) @aschaffer
- Enabling pytest code coverage output by default (#1352) @jnke2016
- Added configuration for new cugraph-doc-codeowners review group (#1344) @rlratzel
- API update to match RAFT PR #120 (#1343) @drobison00
- Pin gunrock to v1.2 for version 0.18 (#1342) @ChuckHastings
- Fix #1340 - Use generic from_edgelist() methods (#1341) @miguelusque
- Using RAPIDS_DATASET_ROOT_DIR env var in place of absolute path to datasets in tests (#1337) @jnke2016
- Expose dense implementation of Hungarian algorithm (#1333) @ChuckHastings
- SG Pagerank transition (#1332) @Iroy30
- improving error checking and docs (#1327) @BradReesWork
- Fix MNMG cleanup exceptions (#1326) @Iroy30
- Create labeler.yml (#1318) @jolorunyomi
- Updates to support nightly MG test automation (#1308) @rlratzel
- Add C++ graph functions (coarsen_grpah, renumber_edgelist, relabel) and primitvies (transform_reduce_by_adj_matrix_row_key, transform_reduce_by_adj_matrix_col_key, copy_v_transform_reduce_key_aggregated_out_nbr) (#1257) @seunghwak

# cuGraph 0.17.0 (10 Dec 2020)
## New Features
- PR #1276 MST
- PR #1245 Add functions to add pandas and numpy compatibility
- PR #1260 Add katz_centrality mnmg wrapper
- PR #1264 CuPy sparse matrix input support for WCC, SCC, SSSP, and BFS
- PR #1265 Implement Hungarian Algorithm
- PR #1274 Add generic from_edgelist() and from_adjlist() APIs
- PR #1279 Add self loop check variable in graph
- PR #1277 SciPy sparse matrix input support for WCC, SCC, SSSP, and BFS
- PR #1278 Add support for shortest_path_length and fix graph vertex checks
- PR #1280 Add Multi(Di)Graph support

## Improvements
- PR #1227 Pin cmake policies to cmake 3.17 version
- PR #1267 Compile time improvements via Explicit Instantiation Declarations.
- PR #1269 Removed old db code that was not being used
- PR #1271 Add extra check to make SG Louvain deterministic
- PR #1273 Update Force Atlas 2 notebook, wrapper and coding style
- PR #1289 Update api.rst for MST
- PR #1281 Update README
- PR #1293: Updating RAFT to latest

## Bug Fixes
- PR #1237 update tests for assymetric graphs, enable personalization pagerank
- PR #1242 Calling gunrock cmake using explicit -D options, re-enabling C++ tests
- PR #1246 Use latest Gunrock, update HITS implementation
- PR #1250 Updated cuco commit hash to latest as of 2020-10-30 and removed unneeded GIT_SHALLOW param
- PR #1251 Changed the MG context testing class to use updated parameters passed in from the individual tests
- PR #1253 MG test fixes: updated additional comms.initialize() calls, fixed dask DataFrame comparisons
- PR #1270 Raise exception for p2p, disable bottom up approach for bfs
- PR #1275 Force local artifact conda install
- PR #1285 Move codecov upload to gpu build script
- PR #1290 Update weights check in bc and graph prims wrappers
- PR #1299 Update doc and notebook
- PR #1304 Enable all GPU archs for test builds

# cuGraph 0.16.0 (21 Oct 2020)

## New Features
- PR #1098 Add new graph classes to support 2D partitioning
- PR #1124 Sub-communicator initialization for 2D partitioning support
- PR #838 Add pattern accelerator API functions and pattern accelerator API based implementations of PageRank, Katz Centrality, BFS, and SSSP
- PR #1147 Added support for NetworkX graphs as input type
- PR #1157 Louvain API update to use graph_container_t
- PR #1151 MNMG extension for pattern accelerator based PageRank, Katz Centrality, BFS, and SSSP implementations (C++ part)
- PR #1163 Integrated 2D shuffling and Louvain updates
- PR #1178 Refactored cython graph factory code to scale to additional data types
- PR #1175 Integrated 2D pagerank python/cython infra
- PR #1177 Integrated 2D bfs and sssp python/cython infra
- PR #1172 MNMG Louvain implementation

## Improvements
- PR 1081 MNMG Renumbering - sort partitions by degree
- PR 1115 Replace deprecated rmm::mr::get_default_resource with rmm::mr::get_current_device_resource
- PR #1133 added python 2D shuffling
- PR 1129 Refactored test to use common dataset and added additional doc pages
- PR 1135 SG Updates to Louvain et. al.
- PR 1132 Upgrade Thrust to latest commit
- PR #1129 Refactored test to use common dataset and added additional doc pages
- PR #1145 Simple edge list generator
- PR #1144 updated documentation and APIs
- PR #1139 MNMG Louvain Python updates, Cython cleanup
- PR #1156 Add aarch64 gencode support
- PR #1149 Parquet read and concat within workers
- PR #1152 graph container cleanup, added arg for instantiating legacy types and switch statements to factory function
- PR #1164 MG symmetrize and conda env updates
- PR #1162 enhanced networkx testing
- PR #1169 Added RAPIDS cpp packages to cugraph dev env
- PR #1165 updated remaining algorithms to be NetworkX compatible
- PR #1176 Update ci/local/README.md
- PR #1184 BLD getting latest tags
- PR #1222 Added min CUDA version check to MG Louvain
- PR #1217 NetworkX Transition doc
- PR #1223 Update mnmg docs
- PR #1230 Improve gpuCI scripts

## Bug Fixes
- PR #1131 Show style checker errors with set +e
- PR #1150 Update RAFT git tag
- PR #1155 Remove RMM library dependency and CXX11 ABI handling
- PR #1158 Pass size_t* & size_t* instead of size_t[] & int[] for raft allgatherv's input parameters recvcounts & displs
- PR #1168 Disabled MG tests on single GPU
- PR #1166 Fix misspelling of function calls in asserts causing debug build to fail
- PR #1180 BLD Adopt RAFT model for cuhornet dependency
- PR #1181 Fix notebook error handling in CI
- PR #1199 BUG segfault in python test suite
- PR #1186 BLD Installing raft headers under cugraph
- PR #1192 Fix benchmark notes and documentation issues in graph.py
- PR #1196 Move subcomms init outside of individual algorithm functions
- PR #1198 Remove deprecated call to from_gpu_matrix
- PR #1174 Fix bugs in MNMG pattern accelerators and pattern accelerator based implementations of MNMG PageRank, BFS, and SSSP
- PR #1233 Temporarily disabling C++ tests for 0.16
- PR #1240 Require `ucx-proc=*=gpu`
- PR #1241 Fix a bug in personalized PageRank with the new graph primitives API.
- PR #1249 Fix upload script syntax

# cuGraph 0.15.0 (26 Aug 2020)

## New Features
- PR #940 Add MG Batch BC
- PR #937 Add wrapper for gunrock HITS algorithm
- PR #939 Updated Notebooks to include new features and benchmarks
- PR #944 MG pagerank (dask)
- PR #947 MG pagerank (CUDA)
- PR #826 Bipartite Graph python API
- PR #963 Renumbering refactor, add multi GPU support
- PR #964 MG BFS (CUDA)
- PR #990 MG Consolidation
- PR #993 Add persistent Handle for Comms
- PR #979 Add hypergraph implementation to convert DataFrames into Graphs
- PR #1010 MG BFS (dask)
- PR #1018 MG personalized pagerank
- PR #1047 Updated select tests to use new dataset list that includes asymmetric directed graph
- PR #1090 Add experimental Leiden function
- PR #1077 Updated/added copyright notices, added copyright CI check from cuml
- PR #1100 Add support for new build process (Project Flash)
- PR #1093 New benchmarking notebook

## Improvements
- PR #898 Add Edge Betweenness Centrality, and endpoints to BC
- PR #913 Eliminate `rmm.device_array` usage
- PR #903 Add short commit hash to conda package
- PR #920 modify bfs test, update graph number_of_edges, update storage of transposedAdjList in Graph
- PR #933 Update mg_degree to use raft, add python tests
- PR #930 rename test_utils.h to utilities/test_utils.hpp and remove thrust dependency
- PR #934 Update conda dev environment.yml dependencies to 0.15
- PR #942 Removed references to deprecated RMM headers.
- PR #941 Regression python/cudf fix
- PR #945 Simplified benchmark --no-rmm-reinit option, updated default options
- PR #946 Install meta packages for dependencies
- PR #952 Updated get_test_data.sh to also (optionally) download and install datasets for benchmark runs
- PR #953 fix setting RAFT_DIR from the RAFT_PATH env var
- PR #954 Update cuGraph error handling to use RAFT
- PR #968 Add build script for CI benchmark integration
- PR #959 Add support for uint32_t and int64_t types for BFS (cpp side)
- PR #962 Update dask pagerank
- PR #975 Upgrade GitHub template
- PR #976 Fix error in Graph.edges(), update cuDF rename() calls
- PR #977 Update force_atlas2 to call on_train_end after iterating
- PR #980 Replace nvgraph Spectral Clustering (SC) functionality with RAFT SC
- PR #987 Move graph out of experimental namespace
- PR #984 Removing codecov until we figure out how to interpret failures that block CI
- PR #985 Add raft handle to BFS, BC and edge BC
- PR #991 Update conda upload versions for new supported CUDA/Python
- PR #988 Add clang and clang tools to the conda env
- PR #997 Update setup.cfg to run pytests under cugraph tests directory only
- PR #1007 Add tolerance support to MG Pagerank and fix
- PR #1009 Update benchmarks script to include requirements used
- PR #1014 Fix benchmarks script variable name
- PR #1021 Update cuGraph to use RAFT CUDA utilities
- PR #1019 Remove deprecated CUDA library calls
- PR #1024 Updated condata environment YML files
- PR #1026 update chunksize for mnmg, remove files and unused code
- PR #1028 Update benchmarks script to use ASV_LABEL
- PR #1030 MG directory org and documentation
- PR #1020 Updated Louvain to honor max_level, ECG now calls Louvain for 1 level, then full run.
- PR #1031 MG notebook
- PR #1034 Expose resolution (gamma) parameter in Louvain
- PR #1037 Centralize test main function and replace usage of deprecated `cnmem_memory_resource`
- PR #1041 Use S3 bucket directly for benchmark plugin
- PR #1056 Fix MG BFS performance
- PR #1062 Compute max_vertex_id in mnmg local data computation
- PR #1068 Remove unused thirdparty code
- PR #1105 Update `master` references to `main`

## Bug Fixes
- PR #936 Update Force Atlas 2 doc and wrapper
- PR #938 Quote conda installs to avoid bash interpretation
- PR #966 Fix build error (debug mode)
- PR #983 Fix offset calculation in COO to CSR
- PR #989: Fix issue with incorrect docker image being used in local build script
- PR #992 Fix unrenumber of predecessor
- PR #1008 Fix for cudf updates disabling iteration of Series/Columns/Index
- PR #1012 Fix Local build script README
- PR #1017 Fix more mg bugs
- PR #1022 Fix support for using a cudf.DataFrame with a MG graph
- PR #1025: Explicitly skip raft test folder for pytest 6.0.0
- PR #1027 Fix documentation
- PR #1033 Fix reparition error in big datasets, updated coroutine, fixed warnings
- PR #1036 Fixed benchmarks for new renumbering API, updated comments, added quick test-only benchmark run to CI
- PR #1040 Fix spectral clustering renumbering issue
- PR #1057 Updated raft dependency to pull fixes on cusparse selection in CUDA 11
- PR #1066 Update cugunrock to not build for unsupported CUDA architectures
- PR #1069 Fixed CUDA 11 Pagerank crash, by replacing CUB's SpMV with raft's.
- PR #1083 Fix NBs to run in nightly test run, update renumbering text, cleanup
- PR #1087 Updated benchmarks README to better describe how to get plugin, added rapids-pytest-benchmark plugin to conda dev environments
- PR #1101 Removed unnecessary device-to-host copy which caused a performance regression
- PR #1106 Added new release.ipynb to notebook test skip list
- PR #1125 Patch Thrust to workaround `CUDA_CUB_RET_IF_FAIL` macro clearing CUDA errors


# cuGraph 0.14.0 (03 Jun 2020)

## New Features
- PR #756 Add Force Atlas 2 layout
- PR #822 Added new functions in python graph class, similar to networkx
- PR #840 MG degree
- PR #875 UVM notebook
- PR #881 Raft integration infrastructure

## Improvements
- PR #917 Remove gunrock option from Betweenness Centrality
- PR #764 Updated sssp and bfs with GraphCSR, removed gdf_column, added nullptr weights test for sssp
- PR #765 Remove gdf_column from connected components
- PR #780 Remove gdf_column from cuhornet features
- PR #781 Fix compiler argument syntax for ccache
- PR #782 Use Cython's `new_build_ext` (if available)
- PR #788 Added options and config file to enable codecov
- PR #793 Fix legacy cudf imports/cimports
- PR #798 Edit return graph type in algorithms return graphs
- PR #799 Refactored graph class with RAII
- PR #802 Removed use of gdf_column from db code
- PR #803 Enable Ninja build
- PR #804 Cythonize in parallel
- PR #807 Updating the Python docs
- PR #817 Add native Betweenness Centrality with sources subset
- PR #818 Initial version of new "benchmarks" folder
- PR #820 MG infra and all-gather smoke test
- PR #823 Remove gdf column from nvgraph
- PR #829 Updated README and CONTRIBUTIOIN docs
- PR #831 Updated Notebook - Added K-Truss, ECG, and Betweenness Centrality
- PR #832 Removed RMM ALLOC from db subtree
- PR #833 Update graph functions to use new Graph class
- PR #834 Updated local gpuci build
- PR #836 Remove SNMG code
- PR #845 Add .clang-format & format all files
- PR #859 Updated main docs
- PR #862 Katz Centrality : Auto calculation of alpha parameter if set to none
- PR #865 Added C++ docs
- PR #866 Use RAII graph class in KTruss
- PR #867 Updates to support the latest flake8 version
- PR #874 Update setup.py to use custom clean command
- PR #876 Add BFS C++ tests
- PR #878 Updated build script
- PR #887 Updates test to common datasets
- PR #879 Add docs build script to repository
- PR #880 Remove remaining gdf_column references
- PR #882 Add Force Atlas 2 to benchmarks
- PR #891 A few gdf_column stragglers
- PR #893 Add external_repositories dir and raft symlink to .gitignore
- PR #897 Remove RMM ALLOC calls
- PR #899 Update include paths to remove deleted cudf headers
- PR #906 Update Louvain notebook
- PR #948 Move doc customization scripts to Jenkins

## Bug Fixes
- PR #927 Update scikit learn dependency
- PR #916 Fix CI error on Force Atlas 2 test
- PR #763 Update RAPIDS conda dependencies to v0.14
- PR #795 Fix some documentation
- PR #800 Fix bfs error in optimization path
- PR #825 Fix outdated CONTRIBUTING.md
- PR #827 Fix indexing CI errors due to cudf updates
- PR #844 Fixing tests, converting __getitem__ calls to .iloc
- PR #851 Removed RMM from tests
- PR #852 Fix BFS Notebook
- PR #855 Missed a file in the original SNMG PR
- PR #860 Fix all Notebooks
- PR #870 Fix Louvain
- PR #889 Added missing conftest.py file to benchmarks dir
- PR #896 mg dask infrastructure fixes
- PR #907 Fix bfs directed missing vertices
- PR #911 Env and changelog update
- PR #923 Updated pagerank with @afender 's temp fix for double-free crash
- PR #928 Fix scikit learn test install to work with libgcc-ng 7.3
- PR 935 Merge
- PR #956 Use new gpuCI image in local build script


# cuGraph 0.13.0 (31 Mar 2020)

## New Features
- PR #736 cuHornet KTruss integration
- PR #735 Integration gunrock's betweenness centrality
- PR #760 cuHornet Weighted KTruss

## Improvements
- PR #688 Cleanup datasets after testing on gpuCI
- PR #694 Replace the expensive cudaGetDeviceProperties call in triangle counting with cheaper cudaDeviceGetAttribute calls
- PR #701 Add option to filter datasets and tests when run from CI
- PR #715 Added new YML file for CUDA 10.2
- PR #719 Updated docs to remove CUDA 9.2 and add CUDA 10.2
- PR #720 Updated error messages
- PR #722 Refactor graph to remove gdf_column
- PR #723 Added notebook testing to gpuCI gpu build
- PR #734 Updated view_edge_list for Graph, added unrenumbering test, fixed column access issues
- PR #738 Move tests directory up a level
- PR #739 Updated Notebooks
- PR #740 added utility to extract paths from SSSP/BFS results
- PR #742 Rremove gdf column from jaccard
- PR #741 Added documentation for running and adding new benchmarks and shell script to automate
- PR #747 updated viewing of graph, datatypecasting and two hop neighbor unrenumbering for multi column
- PR #766 benchmark script improvements/refactorings: separate ETL steps, averaging, cleanup

## Bug Fixes
- PR #697 Updated versions in conda environments.
- PR #692 Add check after opening golden result files in C++ Katz Centrality tests.
- PR #702 Add libcypher include path to target_include_directories
- PR #716 Fixed bug due to disappearing get_column_data_ptr function in cudf
- PR #726 Fixed SSSP notebook issues in last cell
- PR #728 Temporary fix for dask attribute error issue
- PR #733 Fixed multi-column renumbering issues with indexes
- PR #746 Dask + Distributed 2.12.0+
- PR #753 ECG Error
- PR #758 Fix for graph comparison failure
- PR #761 Added flag to not treat deprecation warnings as errors, for now
- PR #771 Added unrenumbering in wcc and scc. Updated tests to compare vertices of largest component
- PR #774 Raise TypeError if a DiGraph is used with spectral*Clustering()

# cuGraph 0.12.0 (04 Feb 2020)

## New Features
- PR #628 Add (Di)Graph constructor from Multi(Di)Graph
- PR #630 Added ECG clustering
- PR #636 Added Multi-column renumbering support

## Improvements
- PR #640 remove gdf_column in sssp
- PR #629 get rid of gdf_column in pagerank
- PR #641 Add codeowners
- PR #646 Skipping all tests in test_bfs_bsp.py since SG BFS is not formally supported
- PR #652 Remove gdf_column in BFS
- PR #660 enable auto renumbering
- PR #664 Added support for Louvain early termination.
- PR #667 Drop `cython` from run requirements in conda recipe
- PR #666 Incorporate multicolumn renumbering in python graph class for Multi(Di)Graph
- PR #685 Avoid deep copy in index reset

## Bug Fixes
- PR #634 renumber vertex ids passed in analytics
- PR #649 Change variable names in wjaccard and woverlap to avoid exception
- PR #651 fix cudf error in katz wrapper and test nstart
- PR #663 Replaced use of cudf._lib.gdf_dtype_from_value based on cudf refactoring
- PR #670 Use cudf pandas version
- PR #672 fix snmg pagerank based on cudf Buffer changes
- PR #681 fix column length mismatch cudf issue
- PR #684 Deprecated cudf calls
- PR #686 Balanced cut fix
- PR #689 Check graph input type, disable Multi(Di)Graph, add cugraph.from_cudf_edgelist


# cuGraph 0.11.0 (11 Dec 2019)

## New Features
- PR #588 Python graph class and related changes
- PR #630 Adds ECG clustering functionality

## Improvements
- PR #569 Added exceptions
- PR #554 Upgraded namespace so that cugraph can be used for the API.
- PR #564 Update cudf type aliases
- PR #562 Remove pyarrow dependency so we inherit the one cudf uses
- PR #576 Remove adj list conversion automation from c++
- PR #587 API upgrade
- PR #585 Remove BUILD_ABI references from CI scripts
- PR #591 Adding initial GPU metrics to benchmark utils
- PR #599 Pregel BFS
- PR #601 add test for type conversion, edit createGraph_nvgraph
- PR #614 Remove unused CUDA conda labels
- PR #616 Remove c_ prefix
- PR #618 Updated Docs
- PR #619 Transition guide

## Bug Fixes
- PR #570 Temporarily disabling 2 DB tests
- PR #573 Fix pagerank test and symmetrize for cudf 0.11
- PR #574 dev env update
- PR #580 Changed hardcoded test output file to a generated tempfile file name
- PR #595 Updates to use the new RMM Python reinitialize() API
- PR #625 use destination instead of target when adding edgelist

# cuGraph 0.10.0 (16 Oct 2019)


## New Features
- PR #469 Symmetrize a COO
- PR #477 Add cuHornet as a submodule
- PR #483 Katz Centrality
- PR #524 Integrated libcypher-parser conda package into project.
- PR #493 Added C++ findMatches operator for OpenCypher query.
- PR #527 Add testing with asymmetric graph (where appropriate)
- PR #520 KCore and CoreNumber
- PR #496 Gunrock submodule + SM prelimis.
- PR #575 Added updated benchmark files that use new func wrapper pattern and asvdb

## Improvements
- PR #466 Add file splitting test; Update to reduce dask overhead
- PR #468 Remove unnecessary print statement
- PR #464 Limit initial RMM pool allocator size to 128mb so pytest can run in parallel
- PR #474 Add csv file writing, lazy compute - snmg pagerank
- PR #481 Run bfs on unweighted graphs when calling sssp
- PR #491 Use YYMMDD tag in nightly build
- PR #487 Add woverlap test, add namespace in snmg COO2CSR
- PR #531 Use new rmm python package

## Bug Fixes
- PR #458 Fix potential race condition in SSSP
- PR #471 Remove nvidia driver installation from ci/cpu/build.sh
- PR #473 Re-sync cugraph with cudf (cudf renamed the bindings directory to _lib).
- PR #480 Fixed DASK CI build script
- PR #478 Remove requirements and setup for pi
- PR #495 Fixed cuhornet and cmake for Turing cards
- PR #489 Handle negative vertex ids in renumber
- PR #519 Removed deprecated cusparse calls
- PR #522 Added the conda dev env file for 10.1
- PR #525 Update build scripts and YYMMDD tagging for nightly builds
- PR #548 Added missing cores documentation
- PR #556 Fixed recursive remote options for submodules
- PR #559 Added RMM init check so RMM free APIs are not called if not initialized


# cuGraph 0.9.0 (21 Aug 2019)

## New Features
- PR #361 Prototypes for cusort functions
- PR #357 Pagerank cpp API
- PR #366 Adds graph.degrees() function returning both in and out degree.
- PR #380 First implemention of cusort - SNMG key/value sorting
- PR #416 OpenCypher: Added C++ implementation of db_object class and assorted other classes
- PR #411 Integrate dask-cugraph in cugraph
- PR #411 Integrate dask-cugraph in cugraph #411
- PR #418 Update cusort to handle SNMG key-only sorting
- PR #423 Add Strongly Connected Components (GEMM); Weakly CC updates;
- PR #437 Streamline CUDA_REL environment variable
- PR #449 Fix local build generated file ownerships
- PR #454 Initial version of updated script to run benchmarks


## Improvements
- PR #353 Change snmg python wrapper in accordance to cpp api
- PR #362 Restructured python/cython directories and files.
- PR #365 Updates for setting device and vertex ids for snmg pagerank
- PR #383 Exposed MG pagerank solver parameters
- PR #399 Example Prototype of Strongly Connected Components using primitives
- PR #419 Version test
- PR #420 drop duplicates, remove print, compute/wait read_csv in pagerank.py
- PR #439 More efficient computation of number of vertices from edge list
- PR #445 Update view_edge_list, view_adj_list, and view_transposed_adj_list to return edge weights.
- PR #450 Add a multi-GPU section in cuGraph documentation.

## Bug Fixes
- PR #368 Bump cudf dependency versions for cugraph conda packages
- PR #354 Fixed bug in building a debug version
- PR #360 Fixed bug in snmg coo2csr causing intermittent test failures.
- PR #364 Fixed bug building or installing cugraph when conda isn't installed
- PR #375 Added a function to initialize gdf columns in cugraph #375
- PR #378 cugraph was unable to import device_of_gpu_pointer
- PR #384 Fixed bug in snmg coo2csr causing error in dask-cugraph tests.
- PR #382 Disabled vertex id check to allow Azure deployment
- PR #410 Fixed overflow error in SNMG COO2CSR
- PR #395 run omp_ge_num_threads in a parallel context
- PR #412 Fixed formatting issues in cuGraph documentation.
- PR #413 Updated python build instructions.
- PR #414 Add weights to wjaccrd.py
- PR #436 Fix Skip Test Functionality
- PR #438 Fix versions of packages in build script and conda yml
- PR #441 Import cudf_cpp.pxd instead of duplicating cudf definitions.
- PR #441 Removed redundant definitions of python dictionaries and functions.
- PR #442 Updated versions in conda environments.
- PR #442 Added except + to cython bindings to C(++) functions.
- PR #443 Fix accuracy loss issue for snmg pagerank
- PR #444 Fix warnings in strongly connected components
- PR #446 Fix permission for source (-x) and script (+x) files.
- PR #448 Import filter_unreachable
- PR #453 Re-sync cugraph with cudf (dependencies, type conversion & scatter functions).
- PR #463 Remove numba dependency and use the one from cudf

# cuGraph 0.8.0 (27 June 2019)

## New Features
- PR #287 SNMG power iteration step1
- PR #297 SNMG degree calculation
- PR #300 Personalized Page Rank
- PR #302 SNMG CSR Pagerank (cuda/C++)
- PR #315 Weakly Connected Components adapted from cuML (cuda/C++)
- PR #323 Add test skipping function to build.sh
- PR #308 SNMG python wrapper for pagerank
- PR #321 Added graph initialization functions for NetworkX compatibility.
- PR #332 Added C++ support for strings in renumbering function
- PR #325 Implement SSSP with predecessors (cuda/C++)
- PR #331 Python bindings and test for Weakly Connected Components.
- PR #339 SNMG COO2CSR (cuda/C++)
- PR #341 SSSP with predecessors (python) and function for filtering unreachable nodes in the traversal
- PR #348 Updated README for release

## Improvements
- PR #291 nvGraph is updated to use RMM instead of directly invoking cnmem functions.
- PR #286 Reorganized cugraph source directory
- PR #306 Integrated nvgraph to libcugraph.so (libnvgraph_rapids.so will not be built anymore).
- PR #306 Updated python test files to run pytest with all four RMM configurations.
- PR #321 Added check routines for input graph data vertex IDs and offsets (cugraph currently supports only 32-bit integers).
- PR #333 Various general improvements at the library level

## Bug Fixes
- PR #283 Automerge fix
- PR #291 Fixed a RMM memory allocation failure due to duplicate copies of cnmem.o
- PR #291 Fixed a cub CsrMV call error when RMM pool allocator is used.
- PR #306 Fixed cmake warnings due to library conflicts.
- PR #311 Fixed bug in SNMG degree causing failure for three gpus
- PR #309 Update conda build recipes
- PR #314 Added datasets to gitignore
- PR #322 Updates to accommodate new cudf include file locations
- PR #324 Fixed crash in WeakCC for larger graph and added adj matrix symmetry check
- PR #327 Implemented a temporary fix for the build failure due to gunrock updates.
- PR #345 Updated CMakeLists.txt to apply RUNPATH to transitive dependencies.
- PR #350 Configure Sphinx to render params correctly
- PR #359 Updates to remove libboost_system as a runtime dependency on libcugraph.so


# cuGraph 0.7.0 (10 May 2019)

## New Features
- PR #195 Added Graph.get_two_hop_neighbors() method
- PR #195 Updated Jaccard and Weighted Jaccard to accept lists of vertex pairs to compute for
- PR #202 Added methods to compute the overlap coefficient and weighted overlap coefficient
- PR #230 SNMG SPMV and helpers functions
- PR #210 Expose degree calculation kernel via python API
- PR #220 Added bindings for Nvgraph triangle counting
- PR #234 Added bindings for renumbering, modify renumbering to use RMM
- PR #246 Added bindings for subgraph extraction
- PR #250 Add local build script to mimic gpuCI
- PR #261 Add docs build script to cuGraph
- PR #301 Added build.sh script, updated CI scripts and documentation

## Improvements
- PR #157 Removed cudatoolkit dependency in setup.py
- PR #185 Update docs version
- PR #194 Open source nvgraph in cugraph repository #194
- PR #190 Added a copy option in graph creation
- PR #196 Fix typos in readme intro
- PR #207 mtx2csv script
- PR #203 Added small datasets directly in the repo
- PR #215 Simplified get_rapids_dataset_root_dir(), set a default value for the root dir
- PR #233 Added csv datasets and edited test to use cudf for reading graphs
- PR #247 Added some documentation for renumbering
- PR #252 cpp test upgrades for more convenient testing on large input
- PR #264 Add cudatoolkit conda dependency
- PR #267 Use latest release version in update-version CI script
- PR #270 Updated the README.md and CONTRIBUTING.md files
- PR #281 Updated README with algorithm list


## Bug Fixes
- PR #256 Add pip to the install, clean up conda instructions
- PR #253 Add rmm to conda configuration
- PR #226 Bump cudf dependencies to 0.7
- PR #169 Disable terminal output in sssp
- PR #191 Fix double upload bug
- PR #181 Fixed crash/rmm free error when edge values provided
- PR #193 Fixed segfault when egde values not provided
- PR #190 Fixed a memory reference counting error between cudf & cugraph
- PR #190 Fixed a language level warning (cython)
- PR #214 Removed throw exception from dtor in TC
- PR #211 Remove hardcoded dataset paths, replace with build var that can be overridden with an env var
- PR #206 Updated versions in conda envs
- PR #218 Update c_graph.pyx
- PR #224 Update erroneous comments in overlap_wrapper.pyx, woverlap_wrapper.pyx, test_louvain.py, and spectral_clustering.pyx
- PR #220 Fixed bugs in Nvgraph triangle counting
- PR #232 Fixed memory leaks in managing cudf columns.
- PR #236 Fixed issue with v0.7 nightly yml environment file.  Also updated the README to remove pip
- PR #239 Added a check to prevent a cugraph object to store two different graphs.
- PR #244 Fixed issue with nvgraph's subgraph extraction if the first vertex in the vertex list is not incident on an edge in the extracted graph
- PR #249 Fix oudated cuDF version in gpu/build.shi
- PR #262 Removed networkx conda dependency for both build and runtime
- PR #271 Removed nvgraph conda dependency
- PR #276 Removed libgdf_cffi import from bindings
- PR #288 Add boost as a conda dependency

# cuGraph 0.6.0 (22 Mar 2019)

## New Features

- PR #73 Weighted Jaccard bindings
- PR #41 RMAT graph bindings
- PR #43 Louvain binings
- PR #44 SSSP bindings
- PR #47 BSF bindings
- PR #53 New Repo structure
- PR #67 RMM Integration with rmm as as submodule
- PR #82 Spectral Clustering bindings
- PR #82 Clustering metrics binding
- PR #85 Helper functions on python Graph object
- PR #106 Add gpu/build.sh file for gpuCI

## Improvements

- PR #50 Reorganize directory structure to match cuDF
- PR #85 Deleted setup.py and setup.cfg which had been replaced
- PR #95 Code clean up
- PR #96 Relocated mmio.c and mmio.h (external files) to thirdparty/mmio
- PR #97 Updated python tests to speed them up
- PR #100 Added testing for returned vertex and edge identifiers
- PR #105 Updated python code to follow PEP8 (fixed flake8 complaints)
- PR #121 Cleaned up READEME file
- PR #130 Update conda build recipes
- PR #144 Documentation for top level functions

## Bug Fixes

- PR #48 ABI Fixes
- PR #72 Bug fix for segfault issue getting transpose from adjacency list
- PR #105 Bug fix for memory leaks and python test failures
- PR #110 Bug fix for segfault calling Louvain with only edge list
- PR #115 Fixes for changes in cudf 0.6, pick up RMM from cudf instead of thirdpary
- PR #116 Added netscience.mtx dataset to datasets.tar.gz
- PR #120 Bug fix for segfault calling spectral clustering with only edge list
- PR #123 Fixed weighted Jaccard to assume the input weights are given as a cudf.Series
- PR #152 Fix conda package version string
- PR #160 Added additional link directory to support building on CentOS-7
- PR #221 Moved two_hop_neighbors.cuh to src folder to prevent it being installed
- PR #223 Fixed compiler warning in cpp/src/cugraph.cu
- PR #284 Commented out unit test code that fails due to a cudf bug


# cuGraph 0.5.0 (28 Jan 2019)
