/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/dynamic/allocator/block_array.hpp>
#include <cugraph/large_buffer_manager.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/thrust_tuple_utils.hpp>

#include <raft/core/device_span.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/tuple>
#include <cuda/stream>

#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cugraph {
namespace dynamic {

namespace detail {

template <typename F>
struct field_slab_table_t {
  static constexpr size_t num_bins_v = sizeof(size_t) * 8;

  field_slab_table_t() : slab_iterator_ptrs(size_t{0}, cuda::stream_ref{cudaStream_t{nullptr}}) {}

  void initialize(cuda::stream_ref stream)
  {
    slab_iterators.reserve(num_bins_v);
    for (size_t bin = 0; bin < num_bins_v; ++bin) {
      slab_iterators.emplace_back(size_t{0}, stream);
    }
    slab_iterator_ptrs = rmm::device_uvector<F* const*>(num_bins_v, stream);
    std::vector<F* const*> empty_bins(num_bins_v, nullptr);
    raft::update_device(slab_iterator_ptrs.data(), empty_bins.data(), empty_bins.size(), stream);
    stream.sync();
  }

  void set_slab_iterator(size_t bin, size_t slab_id, F* slab_iterator, cuda::stream_ref stream)
  {
    raft::update_device(slab_iterators[bin].data() + slab_id, &slab_iterator, size_t{1}, stream);
    stream.sync();
  }

  void resize_and_publish_slab_iterators(size_t bin, size_t num_slabs, cuda::stream_ref stream)
  {
    slab_iterators[bin].resize(num_slabs, stream);
    F* const* slab_iterator_table{slab_iterators[bin].is_empty() ? nullptr
                                                                 : slab_iterators[bin].data()};
    raft::update_device(slab_iterator_ptrs.data() + bin, &slab_iterator_table, size_t{1}, stream);
    stream.sync();
  }

  auto view() const
  {
    return raft::device_span<F* const* const>(slab_iterator_ptrs.data(), slab_iterator_ptrs.size());
  }

  std::vector<rmm::device_uvector<F*>> slab_iterators{};  // size: 0 or num_bins_v
  rmm::device_uvector<F* const*> slab_iterator_ptrs;      // size: 0 or num_bins_v
};

template <typename T>
struct field_slab_tables {
  using type = std::tuple<field_slab_table_t<T>>;
};

template <typename... Ts>
struct field_slab_tables<cuda::std::tuple<Ts...>> {
  using type = std::tuple<field_slab_table_t<Ts>...>;
};

}  // namespace detail

/**
 * @brief Passive slab buffers indexed by `(bin, slab_id)` from `block_allocator_t`.
 *
 * An allocate or release that stays inside existing slabs does not change this object. A returned
 * slab id creates a buffer, or frees one. A middle slab keeps its id and is replaced by a
 * zero-capacity `block_array_t`, which releases the old buffer. The tail, and any already-freed
 * slabs that become the tail, are popped.
 *
 * @tparam T Arithmetic type or cuda::std::tuple of arithmetic types.
 */
template <typename T>
class block_storage_t {
 public:
  static constexpr size_t num_bins_v = sizeof(size_t) * 8;

  using iterator = typename block_array_t<T>::iterator;

  // an empty placeholder (no device memory); must be replaced before use
  block_storage_t() = default;

  // slab buffers are allocated in large_buffer_type (the slab directory is always in device memory)
  explicit block_storage_t(size_t max_elements_per_slab,
                           cuda::stream_ref stream,
                           std::optional<large_buffer_type_t> large_buffer_type = std::nullopt)
    : max_elements_per_slab_(max_elements_per_slab), large_buffer_type_(large_buffer_type)
  {
    CUGRAPH_EXPECTS(std::has_single_bit(max_elements_per_slab_),
                    "Invalid input argument: max_elements_per_slab must be a power of 2.");
    std::apply([stream](auto&... tables) { (tables.initialize(stream), ...); }, field_slab_tables_);
  }

  block_storage_t(block_storage_t const&)            = delete;
  block_storage_t& operator=(block_storage_t const&) = delete;

  block_storage_t(block_storage_t&&)            = default;
  block_storage_t& operator=(block_storage_t&&) = default;

  void allocate_slab(size_t bin, size_t slab_id, cuda::stream_ref stream)
  {
    CUGRAPH_EXPECTS(is_initialized(), "Invalid call: block_storage_t is an empty placeholder.");
    CUGRAPH_EXPECTS(bin < num_bins_v, "Invalid input argument: bin is out of range.");
    auto const block_capacity = size_t{1} << bin;
    CUGRAPH_EXPECTS(block_capacity <= max_elements_per_slab_,
                    "Invalid input argument: bin exceeds max_elements_per_slab.");
    auto const num_blocks = max_elements_per_slab_ / block_capacity;

    auto& slabs         = slabs_[bin];
    auto const appended = slab_id == slabs.size();
    if (appended) {
      slabs.emplace_back(block_capacity, num_blocks, stream, large_buffer_type_);
    } else {
      CUGRAPH_EXPECTS(slab_id < slabs.size(), "Invalid input argument: slab_id is out of range.");
      CUGRAPH_EXPECTS(slabs[slab_id].block_capacity() == size_t{0},
                      "Invalid input argument: slab buffer is already allocated.");
      slabs[slab_id] = block_array_t<T>(block_capacity, num_blocks, stream, large_buffer_type_);
    }

    if (appended) { resize_and_publish_slab_iterators(bin, slabs.size(), stream); }
    set_slab_iterator(bin, slab_id, slabs[slab_id].begin(), stream);
  }

  void release_slab(size_t bin, size_t slab_id, cuda::stream_ref stream)
  {
    CUGRAPH_EXPECTS(is_initialized(), "Invalid call: block_storage_t is an empty placeholder.");
    CUGRAPH_EXPECTS(bin < num_bins_v, "Invalid input argument: bin is out of range.");
    auto& slabs = slabs_[bin];
    CUGRAPH_EXPECTS(slab_id < slabs.size(), "Invalid input argument: slab_id is out of range.");
    CUGRAPH_EXPECTS(slabs[slab_id].block_capacity() != size_t{0},
                    "Invalid input argument: slab buffer is already freed.");

    if (slab_id + size_t{1} == slabs.size()) {
      auto new_size = slab_id;
      while (new_size > size_t{0} && slabs[new_size - size_t{1}].block_capacity() == size_t{0}) {
        --new_size;
      }
      resize_and_publish_slab_iterators(bin, new_size, stream);
      while (slabs.size() > new_size) {
        slabs.pop_back();
      }
      return;
    }

    set_slab_iterator(bin, slab_id, iterator{}, stream);
    slabs[slab_id] = block_array_t<T>(size_t{0}, size_t{0}, stream);
  }

  // [bin][slab_id] is the pointer to the first element of the slab; a cuda::std::tuple of one such
  // table per field if T is a cuda::std::tuple
  auto slab_iterator_ptrs() const
  {
    CUGRAPH_EXPECTS(is_initialized(), "Invalid call: block_storage_t is an empty placeholder.");
    if constexpr (std::is_arithmetic_v<T>) {
      return std::get<0>(field_slab_tables_).view();
    } else {
      return std::apply(
        [](auto const&... tables) { return cuda::std::make_tuple(tables.view()...); },
        field_slab_tables_);
    }
  }

 private:
  bool is_initialized() const
  {
    return std::get<0>(field_slab_tables_).slab_iterator_ptrs.size() == num_bins_v;
  }

  void set_slab_iterator(size_t bin,
                         size_t slab_id,
                         iterator slab_iterator,
                         cuda::stream_ref stream)
  {
    auto field_slab_iterators = to_thrust_iterator_tuple(slab_iterator);
    [&]<size_t... Is>(std::index_sequence<Is...>) {
      (std::get<Is>(field_slab_tables_)
         .set_slab_iterator(bin, slab_id, cuda::std::get<Is>(field_slab_iterators), stream),
       ...);
    }(std::make_index_sequence<std::tuple_size_v<field_slab_tables_type>>{});
  }

  void resize_and_publish_slab_iterators(size_t bin, size_t num_slabs, cuda::stream_ref stream)
  {
    std::apply(
      [bin, num_slabs, stream](auto&... tables) {
        (tables.resize_and_publish_slab_iterators(bin, num_slabs, stream), ...);
      },
      field_slab_tables_);
  }

  using field_slab_tables_type = typename detail::field_slab_tables<T>::type;

  std::array<std::vector<block_array_t<T>>, num_bins_v> slabs_{};
  field_slab_tables_type field_slab_tables_{};
  size_t max_elements_per_slab_{};
  std::optional<large_buffer_type_t> large_buffer_type_{std::nullopt};
};

}  // namespace dynamic
}  // namespace cugraph
