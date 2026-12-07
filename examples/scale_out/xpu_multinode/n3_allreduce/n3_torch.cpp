#include "n3_session.hpp"

#include <ATen/core/Tensor.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <c10/xpu/XPUStream.h>
#include <torch/csrc/utils/pybind.h>

namespace {
namespace n3 = ar_p2p::n3;
using Type = n3::Session::Type;

bool eligible(const at::Tensor& t) {
  if (!t.is_xpu() || t.layout() != at::kStrided || !t.is_contiguous() ||
      t.requires_grad() || t.is_neg() || t.is_conj())
    return false;
  const auto type = t.scalar_type();
  if (type != at::kBFloat16 && type != at::kHalf && type != at::kFloat)
    return false;
  const auto bytes = t.nbytes();
  return bytes > 0 && bytes <= n3::cutoff_bytes &&
         bytes % n3::payload_alignment == 0 &&
         reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
}

void enqueue(n3::Session& session, at::Tensor t) {
  TORCH_CHECK(eligible(t), "unsupported tensor for N3 allreduce");
  const auto stream = c10::xpu::getCurrentXPUStream(t.get_device());
  const auto type = t.scalar_type() == at::kBFloat16 ? Type::bf16
                    : t.scalar_type() == at::kHalf   ? Type::fp16
                                                     : Type::fp32;
  // Graph callers must keep static tensors alive through all replays.
  if (stream.queue().ext_oneapi_get_state() ==
      sycl::ext::oneapi::experimental::queue_state::executing)
    c10::xpu::XPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
  session.submit(stream.queue(), type, t.data_ptr(), t.nbytes());
  t.unsafeGetTensorImpl()->bump_version();
}
}  // namespace

PYBIND11_MODULE(_n3_torch, m) {
  pybind11::class_<n3::Session>(m, "Session")
      .def(pybind11::init([](int rank, int size, int local_rank, int device,
                             const pybind11::function& gather) {
        auto stream = c10::xpu::getCurrentXPUStream(device);
        return std::make_unique<n3::Session>(
            stream.queue(), rank, size, local_rank,
            [&](const std::string& value) {
              std::vector<std::string> records;
              for (auto item : gather(pybind11::bytes(value)))
                records.push_back(pybind11::cast<std::string>(item));
              return records;
            });
      }))
      .def("close",
           [](n3::Session& session, const pybind11::function& barrier) {
             session.close([&] { barrier(); });
           });
  m.def("eligible", &eligible);
  m.def("enqueue", &enqueue);
}