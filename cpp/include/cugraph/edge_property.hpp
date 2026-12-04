/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/dynamic/allocator/block_storage.hpp>
#include <cugraph/export.hpp>
#include <cugraph/utilities/dataframe_buffer.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/packed_bool_utils.hpp>
#include <cugraph/utilities/thrust_tuple_utils.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/host_span.hpp>

#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/zip_iterator.h>

#include <optional>
#include <type_traits>
#include <utility>

namespace CUGRAPH_EXPORT cugraph {

namespace detail {

// [bin][slab_id] is the iterator to the first element of the slab; one such table per zipped
// iterator if ValueIterator is a thrust::zip_iterator
template <typename ValueIterator>
struct slab_value_firsts_type {
  using type = raft::device_span<ValueIterator const* const>;
};

template <typename... Iterators>
struct slab_value_firsts_type<thrust::zip_iterator<cuda::std::tuple<Iterators...>>> {
  using type = cuda::std::tuple<raft::device_span<Iterators const* const>...>;
};

template <typename ValueIterator>
using slab_value_firsts_type_t = typename slab_value_firsts_type<ValueIterator>::type;

template <typename Iterator>
#ifdef __CUDACC__
__host__ __device__
#endif
  Iterator
  get_slab_value_first(raft::device_span<Iterator const* const> slab_value_firsts,
                       size_t bin,
                       size_t slab_id)
{
  return slab_value_firsts[bin][slab_id];
}

template <typename... Iterators, size_t... Is>
#ifdef __CUDACC__
__host__ __device__
#endif
  auto
  get_slab_value_first_impl(
    cuda::std::tuple<raft::device_span<Iterators const* const>...> const& slab_value_firsts,
    size_t bin,
    size_t slab_id,
    std::index_sequence<Is...>)
{
  return thrust::make_zip_iterator(cuda::std::get<Is>(slab_value_firsts)[bin][slab_id]...);
}

template <typename... Iterators>
#ifdef __CUDACC__
__host__ __device__
#endif
  auto
  get_slab_value_first(
    cuda::std::tuple<raft::device_span<Iterators const* const>...> const& slab_value_firsts,
    size_t bin,
    size_t slab_id)
{
  return get_slab_value_first_impl(
    slab_value_firsts, bin, slab_id, std::index_sequence_for<Iterators...>{});
}

template <typename Iterator>
auto to_slab_value_firsts_tuple(raft::device_span<Iterator const* const> slab_value_firsts)
{
  return cuda::std::make_tuple(slab_value_firsts);
}

template <typename... Iterators>
auto to_slab_value_firsts_tuple(
  cuda::std::tuple<raft::device_span<Iterators const* const>...> slab_value_firsts)
{
  return slab_value_firsts;
}

template <typename F>
auto to_const_slab_value_firsts(raft::device_span<F* const* const> slab_value_firsts)
{
  return raft::device_span<F const* const* const>(slab_value_firsts.data(),
                                                  slab_value_firsts.size());
}

template <typename... Fs>
auto to_const_slab_value_firsts(
  cuda::std::tuple<raft::device_span<Fs* const* const>...> slab_value_firsts)
{
  return cuda::std::apply(
    [](auto... field_slab_value_firsts) {
      return cuda::std::make_tuple(to_const_slab_value_firsts(field_slab_value_firsts)...);
    },
    slab_value_firsts);
}

template <typename edge_t, typename ValueIterator>
struct dynamic_edge_property_view_t {
  slab_value_firsts_type_t<ValueIterator> slab_value_firsts{};
};

template <typename edge_t, typename ValueIterator>
struct static_edge_property_view_t {
  std::vector<ValueIterator> edge_partition_value_firsts{};
  std::vector<edge_t> edge_partition_edge_counts{};
};

template <typename edge_t, typename T>
struct dynamic_edge_property_t {
  dynamic_edge_property_t(dynamic::block_storage_t<T>&& storage) : storage(std::move(storage)) {}

  // one element per neighbor slot of the graph's adjacency block storage (bool values are not
  // packed)
  dynamic::block_storage_t<T> storage;
};

template <typename edge_t, typename T>
struct static_edge_property_t {
  std::vector<dataframe_buffer_type_t<std::conditional_t<std::is_same_v<T, bool>, uint32_t, T>>>
    edge_partition_buffers{};
  std::vector<edge_t> edge_partition_edge_counts{};
};

}  // namespace detail

template <typename edge_t,
          typename ValueIterator,
          typename value_t = typename thrust::iterator_traits<ValueIterator>::value_type,
          bool dynamic     = false>
class edge_property_view_t {
 public:
  static_assert(
    std::is_same_v<typename thrust::iterator_traits<ValueIterator>::value_type, value_t> ||
    cugraph::has_packed_bool_element<ValueIterator, value_t>());

  using edge_type                  = edge_t;
  using value_type                 = value_t;
  using value_iterator             = ValueIterator;
  static constexpr bool is_dynamic = dynamic;

  edge_property_view_t() = default;

  edge_property_view_t(detail::slab_value_firsts_type_t<ValueIterator> slab_value_firsts)
    requires(dynamic)
    : view_{slab_value_firsts}
  {
  }

  edge_property_view_t(std::vector<ValueIterator> const& edge_partition_value_firsts,
                       std::vector<edge_t> const& edge_partition_edge_counts) requires(!dynamic)
    : view_{edge_partition_value_firsts, edge_partition_edge_counts}
  {
  }

  detail::slab_value_firsts_type_t<ValueIterator> slab_value_firsts() const requires(dynamic)
  {
    return view_.slab_value_firsts;
  }

  std::vector<ValueIterator> const& value_firsts() const requires(!dynamic)
  {
    return view_.edge_partition_value_firsts;
  }

  std::vector<edge_t> const& edge_counts() const requires(!dynamic)
  {
    return view_.edge_partition_edge_counts;
  }

 private:
  std::conditional_t<dynamic,
                     detail::dynamic_edge_property_view_t<edge_t, ValueIterator>,
                     detail::static_edge_property_view_t<edge_t, ValueIterator>>
    view_{};
};

template <typename edge_t, typename vertex_t>
class edge_multi_index_property_view_t {
 public:
  using edge_type      = edge_t;
  using value_type     = edge_t;
  using value_iterator = void*;

  edge_multi_index_property_view_t() = default;

  edge_multi_index_property_view_t(
    raft::host_span<raft::device_span<edge_t const> const> edge_partition_offsets,
    raft::host_span<raft::device_span<vertex_t const> const> edge_partition_indices)
    : edge_partition_offsets_(edge_partition_offsets),
      edge_partition_indices_(edge_partition_indices)
  {
  }

  raft::host_span<raft::device_span<edge_t const> const> offsets() const
  {
    return edge_partition_offsets_;
  }

  raft::host_span<raft::device_span<vertex_t const> const> indices() const
  {
    return edge_partition_indices_;
  }

 private:
  raft::host_span<raft::device_span<edge_t const> const> edge_partition_offsets_{};
  raft::host_span<raft::device_span<vertex_t const> const> edge_partition_indices_{};
};

class edge_dummy_property_view_t {
 public:
  using value_type     = cuda::std::nullopt_t;
  using value_iterator = void*;
};

template <typename edge_t, typename T, bool dynamic = false>
class edge_property_t {
 public:
  static_assert(cugraph::is_arithmetic_or_thrust_tuple_of_arithmetic<T>::value);

  using edge_type                  = edge_t;
  using value_type                 = T;
  static constexpr bool is_dynamic = dynamic;
  using buffer_type =
    dataframe_buffer_type_t<std::conditional_t<std::is_same_v<T, bool>, uint32_t, T>>;

  edge_property_t(raft::handle_t const& handle) requires(dynamic)
    : property_(dynamic::block_storage_t<T>())
  {
  }

  // storage must use detail::dynamic_graph_max_elements_per_edge_data_slab and have the same slabs
  // as the graph's adjacency block storage
  edge_property_t(raft::handle_t const& handle, dynamic::block_storage_t<T>&& storage)
    requires(dynamic)
    : property_(std::move(storage))
  {
  }

  edge_property_t(raft::handle_t const& handle) requires(!dynamic) {}

  template <typename GraphViewType>
  edge_property_t(raft::handle_t const& handle, GraphViewType const& graph_view) requires(!dynamic)
  {
    property_.edge_partition_buffers.reserve(graph_view.number_of_local_edge_partitions());
    property_.edge_partition_edge_counts =
      std::vector<edge_type>(graph_view.number_of_local_edge_partitions(), 0);
    for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
      auto num_edges =
        static_cast<size_t>(graph_view.local_edge_partition_view(i).number_of_edges());
      size_t buffer_size =
        std::is_same_v<T, bool> ? cugraph::packed_bool_size(num_edges) : num_edges;
      property_.edge_partition_buffers.push_back(
        allocate_dataframe_buffer<std::conditional_t<std::is_same_v<T, bool>, uint32_t, T>>(
          buffer_size, handle.get_stream()));
      property_.edge_partition_edge_counts[i] = num_edges;
    }
  }

  edge_property_t(std::vector<buffer_type>&& edge_partition_buffers)
    requires(!dynamic && !std::is_same_v<T, bool>)
    : property_{std::move(edge_partition_buffers)}
  {
    property_.edge_partition_edge_counts.resize(property_.edge_partition_buffers.size());
    for (size_t i = 0; i < property_.edge_partition_edge_counts.size(); ++i) {
      property_.edge_partition_edge_counts[i] =
        size_dataframe_buffer(property_.edge_partition_buffers[i]);
    }
  }

  edge_property_t(std::vector<buffer_type>&& edge_partition_buffers,
                  std::vector<edge_type>&& edge_partition_edge_counts) requires(!dynamic)
    : property_{std::move(edge_partition_buffers), std::move(edge_partition_edge_counts)}
  {
  }

  void clear(raft::handle_t const& handle) requires(!dynamic)
  {
    property_.edge_partition_buffers.clear();
    property_.edge_partition_buffers.shrink_to_fit();
    property_.edge_partition_edge_counts.clear();
    property_.edge_partition_edge_counts.shrink_to_fit();
  }

  auto view() const requires(dynamic)
  {
    return edge_property_view_t<edge_type, dataframe_buffer_const_iterator_type_t<T>, T, true>(
      detail::to_const_slab_value_firsts(property_.storage.slab_iterator_ptrs()));
  }

  auto mutable_view() requires(dynamic)
  {
    return edge_property_view_t<edge_type, dataframe_buffer_iterator_type_t<T>, T, true>(
      property_.storage.slab_iterator_ptrs());
  }

  auto view() const requires(!dynamic)
  {
    using const_value_iterator =
      decltype(get_dataframe_buffer_cbegin(property_.edge_partition_buffers[0]));

    std::vector<const_value_iterator> edge_partition_value_firsts(
      property_.edge_partition_buffers.size());
    for (size_t i = 0; i < edge_partition_value_firsts.size(); ++i) {
      edge_partition_value_firsts[i] =
        get_dataframe_buffer_cbegin(property_.edge_partition_buffers[i]);
    }

    return edge_property_view_t<edge_type, const_value_iterator, T>(
      edge_partition_value_firsts, property_.edge_partition_edge_counts);
  }

  auto mutable_view() requires(!dynamic)
  {
    using value_iterator =
      decltype(get_dataframe_buffer_begin(property_.edge_partition_buffers[0]));

    std::vector<value_iterator> edge_partition_value_firsts(
      property_.edge_partition_buffers.size());
    for (size_t i = 0; i < edge_partition_value_firsts.size(); ++i) {
      edge_partition_value_firsts[i] =
        get_dataframe_buffer_begin(property_.edge_partition_buffers[i]);
    }

    return edge_property_view_t<edge_type, value_iterator, T>(edge_partition_value_firsts,
                                                              property_.edge_partition_edge_counts);
  }

 private:
  std::conditional_t<dynamic,
                     detail::dynamic_edge_property_t<edge_t, T>,
                     detail::static_edge_property_t<edge_t, T>>
    property_;
};

// multi-edge index to index a specific edge (along with source & vertex IDs) in multi-graphs; note
// that multi-edge indices may not be consecutive integers starting from 0 if an edge mask is
// attached to a graph_view object.
template <typename edge_t, typename vertex_t>
class edge_multi_index_property_t {
 public:
  using value_type = edge_t;

  template <typename GraphViewType>
  edge_multi_index_property_t(raft::handle_t const& handle, GraphViewType const& graph_view)
  {
    CUGRAPH_EXPECTS(graph_view.is_multigraph(),
                    "Invalid input argument: graph_view is not a multi-graph");
    edge_partition_offsets_.resize(graph_view.number_of_local_edge_partitions());
    edge_partition_indices_.resize(graph_view.number_of_local_edge_partitions());
    for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
      edge_partition_offsets_[i] = graph_view.local_edge_partition_offsets(i);
      edge_partition_indices_[i] = graph_view.local_edge_partition_indices(i);
    }
  }

  auto view() const
  {
    return edge_multi_index_property_view_t<edge_t, vertex_t>(
      raft::host_span<raft::device_span<edge_t const> const>(edge_partition_offsets_.data(),
                                                             edge_partition_offsets_.size()),
      raft::host_span<raft::device_span<vertex_t const> const>(edge_partition_indices_.data(),
                                                               edge_partition_indices_.size()));
  }

 private:
  std::vector<raft::device_span<edge_t const>> edge_partition_offsets_{};
  std::vector<raft::device_span<vertex_t const>> edge_partition_indices_{};
};

class edge_dummy_property_t {
 public:
  using value_type = cuda::std::nullopt_t;

  auto view() const { return edge_dummy_property_view_t{}; }
};

template <typename GraphViewType, typename EdgeValueType, typename Enable = void>
struct edge_property_view_type;

template <typename GraphViewType, typename EdgeValueType>
struct edge_property_view_type<
  GraphViewType,
  EdgeValueType,
  std::enable_if_t<std::is_same_v<EdgeValueType, cuda::std::nullopt_t>>> {
  using value = edge_dummy_property_view_t;
};

template <typename GraphViewType, typename EdgeValueType>
struct edge_property_view_type<
  GraphViewType,
  EdgeValueType,
  std::enable_if_t<!std::is_same_v<EdgeValueType, cuda::std::nullopt_t>>> {
  using value = decltype(edge_property_t<GraphViewType, EdgeValueType>(raft::handle_t{}).view());
};

template <typename GraphViewType, typename EdgeValueType>
using edge_property_view_type_t =
  typename edge_property_view_type<GraphViewType, EdgeValueType>::value;

// concatenate static edge property views
template <typename edge_t, typename... Iters, typename... Types>
auto view_concat(edge_property_view_t<edge_t, Iters, Types, false> const&... views)
{
  using concat_value_iterator = decltype(thrust::make_zip_iterator(
    thrust_tuple_cat(to_thrust_iterator_tuple(views.value_firsts()[0])...)));
  using concat_value_type     = decltype(thrust_tuple_cat(to_thrust_tuple(Types{})...));

  std::vector<concat_value_iterator> edge_partition_concat_value_firsts{};
  auto first_view = get_first_of_pack(views...);
  edge_partition_concat_value_firsts.resize(first_view.value_firsts().size());
  for (size_t i = 0; i < edge_partition_concat_value_firsts.size(); ++i) {
    edge_partition_concat_value_firsts[i] = thrust::make_zip_iterator(
      thrust_tuple_cat(to_thrust_iterator_tuple(views.value_firsts()[i])...));
  }

  return edge_property_view_t<edge_t, concat_value_iterator, concat_value_type>(
    edge_partition_concat_value_firsts, first_view.edge_counts());
}

// concatenate dynamic edge property views
template <typename edge_t, typename... Iters, typename... Types>
auto view_concat(edge_property_view_t<edge_t, Iters, Types, true> const&... views)
{
  using concat_value_iterator = decltype(thrust::make_zip_iterator(
    thrust_tuple_cat(to_thrust_iterator_tuple(std::declval<Iters>())...)));
  using concat_value_type     = decltype(thrust_tuple_cat(to_thrust_tuple(Types{})...));

  return edge_property_view_t<edge_t, concat_value_iterator, concat_value_type, true>(
    thrust_tuple_cat(detail::to_slab_value_firsts_tuple(views.slab_value_firsts())...));
}

}  // namespace CUGRAPH_EXPORT cugraph
