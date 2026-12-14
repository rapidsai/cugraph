/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Device arrays leave C++ as DLPack capsules. Each capsule owns its device buffer through a
 * holder, so the data outlives both the array and the Graph.
 */
#include "common.hpp"

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include <cstdint>
#include <type_traits>
#include <variant>

namespace cugraph_python::bindings {

namespace {

template <typename vertex_t>
struct dlpack_holder_t {
  std::shared_ptr<rmm::device_uvector<vertex_t>> buffer;
  std::int64_t shape[1];
  DLManagedTensor managed;
};

template <typename vertex_t>
void dlpack_deleter(DLManagedTensor* self)
{
  delete static_cast<dlpack_holder_t<vertex_t>*>(self->manager_ctx);
}

// If a consumer took ownership it renames the capsule, so the name check prevents a double free.
void dlpack_capsule_destructor(PyObject* capsule)
{
  if (PyCapsule_IsValid(capsule, "dltensor")) {
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    managed->deleter(managed);
  }
}

template <typename value_t>
nb::object export_dlpack(std::shared_ptr<rmm::device_uvector<value_t>> buffer)
{
  int device = 0;
  cudaGetDevice(&device);

  auto* holder     = new dlpack_holder_t<value_t>();
  holder->buffer   = std::move(buffer);
  holder->shape[0] = static_cast<std::int64_t>(holder->buffer->size());

  constexpr auto code =
    static_cast<std::uint8_t>(std::is_floating_point_v<value_t> ? kDLFloat : kDLInt);
  constexpr auto bits = static_cast<std::uint8_t>(sizeof(value_t) * 8);

  auto& tensor                 = holder->managed;
  tensor.dl_tensor.data        = holder->buffer->data();
  tensor.dl_tensor.device      = DLDevice{kDLCUDA, device};
  tensor.dl_tensor.ndim        = 1;
  tensor.dl_tensor.dtype       = DLDataType{code, bits, 1};
  tensor.dl_tensor.shape       = holder->shape;
  tensor.dl_tensor.strides     = nullptr;  // contiguous
  tensor.dl_tensor.byte_offset = 0;
  tensor.manager_ctx           = holder;
  tensor.deleter               = dlpack_deleter<value_t>;

  PyObject* capsule = PyCapsule_New(&tensor, "dltensor", dlpack_capsule_destructor);
  if (capsule == nullptr) {
    delete holder;
    throw nb::python_error();
  }
  return nb::steal(capsule);
}

}  // namespace

void init_array(nb::module_& m)
{
  nb::class_<device_array_t>(
    m, "DeviceArray", "DLPack-capable view of a device array. Each export owns its buffer.")
    .def(
      "__dlpack__",
      [](device_array_t const& array, nb::handle stream) {
        (void)stream;
        return std::visit([](auto const& buffer) { return export_dlpack(buffer); }, array.buffer);
      },
      "stream"_a = nb::none())
    .def("__dlpack_device__", [](device_array_t const&) { return nb::make_tuple(2, 0); });
}

}  // namespace cugraph_python::bindings
