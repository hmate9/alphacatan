#pragma once

#ifdef CATAN_ENABLE_TORCH
#include <ATen/autocast_mode.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/torch.h>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

namespace catan_ai {

class ScopedIntraopThreads {
 public:
  explicit ScopedIntraopThreads(int count) : previous_(at::get_num_threads()) {
    at::set_num_threads(count);
  }
  ~ScopedIntraopThreads() { at::set_num_threads(previous_); }
  ScopedIntraopThreads(const ScopedIntraopThreads&) = delete;
  ScopedIntraopThreads& operator=(const ScopedIntraopThreads&) = delete;

 private:
  int previous_;
};

// CUDA inference workers own streams. CPU and MPS do not need a stream guard.
class InferenceStream {
 public:
  explicit InferenceStream(const torch::Device& device) {
    if (!device.is_cuda()) return;
    c10::impl::VirtualGuardImpl guard(device.type());
    const auto resolved = device.has_index() ? device : guard.getDevice();
    stream_.reset_stream(guard.getStreamFromGlobalPool(resolved));
  }

 private:
  c10::OptionalStreamGuard stream_;
};

// Pageable cudaMemcpyAsync can still wait for preceding GPU work. Pin staging
// tensors so minibatch index transfers actually overlap queued CUDA kernels.
inline torch::Tensor CopyToDevice(const torch::Tensor& tensor, const torch::Device& device) {
  if (device.is_cuda() && tensor.device().is_cpu()) {
    return tensor.pin_memory().to(device, /*non_blocking=*/true);
  }
  return tensor.to(device);
}

inline std::optional<at::ScalarType> AutocastDtypeFromEnvironment(const char* name) {
  const char* value = std::getenv(name);
  if (!value) return std::nullopt;
  const std::string mode(value);
  if (mode == "bf16" || mode == "bfloat16") return at::kBFloat16;
  if (mode == "fp16" || mode == "half") return at::kHalf;
  if (mode == "off" || mode == "fp32" || mode == "none" || mode == "0") return std::nullopt;
  throw std::invalid_argument(std::string(name) + " must be bf16, fp16 or off");
}

// Restore the caller's precision even when a forward throws. Clear casted
// parameter caches before the next optimizer step, so no stale weights survive.
class ScopedAutocast {
 public:
  ScopedAutocast(const torch::Device& device, std::optional<at::ScalarType> dtype)
      : type_(device.type()),
        active_(dtype.has_value() && (device.is_cuda() || type_ == at::kMPS)) {
    if (!active_) return;
    enabled_before_ = at::autocast::is_autocast_enabled(type_);
    dtype_before_ = at::autocast::get_autocast_dtype(type_);
    at::autocast::set_autocast_dtype(type_, *dtype);
    at::autocast::set_autocast_enabled(type_, true);
    at::autocast::increment_nesting();
  }
  ~ScopedAutocast() {
    if (!active_) return;
    if (at::autocast::decrement_nesting() == 0) at::autocast::clear_cache();
    at::autocast::set_autocast_enabled(type_, enabled_before_);
    at::autocast::set_autocast_dtype(type_, dtype_before_);
  }
  ScopedAutocast(const ScopedAutocast&) = delete;
  ScopedAutocast& operator=(const ScopedAutocast&) = delete;

 private:
  at::DeviceType type_;
  bool active_, enabled_before_ = false;
  at::ScalarType dtype_before_ = at::kFloat;
};

inline int PositiveEnvironmentInteger(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (!value) return fallback;
  std::size_t used = 0;
  const int parsed = std::stoi(value, &used);
  if (used != std::string(value).size() || parsed <= 0)
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
  return parsed;
}
}  // namespace catan_ai
#endif
