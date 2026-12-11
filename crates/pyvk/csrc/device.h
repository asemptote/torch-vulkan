// Several devices, vk:0, vk:1, ... (docs/log/M150).
//
// The Rust runtime keeps one Vulkan device, memory pool and stream per
// device, and a current device per thread: every kernel launch, allocation
// and synchronization goes to the current device's runtime. Kernels are
// registered through DeviceLibrary, which makes the device of an op's first
// vk tensor (or of its `device` argument) current while the op runs, as
// PyTorch's generated CUDA wrappers do with their device guard.
#pragma once

#include <torch/library.h>

#include <array>
#include <mutex>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

extern "C" {
uint32_t vkt_device_count();
uint32_t vkt_current_device();
int vkt_set_device(uint32_t device);
}

namespace vk {

// The most devices DeviceLocal holds a value for.
constexpr int kMaxDevices = 16;

int device_count();  // (vkt_device_count, cached: TORCH_VK_DEVICE's entries)

// This thread's current device, as an index and as "vk:i".
inline int current_device_index() { return static_cast<int>(vkt_current_device()); }
inline c10::Device current_device() {
  return c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(vkt_current_device()));
}

// Makes `device` current for this scope (nothing for a negative index).
class DeviceScope {
 public:
  explicit DeviceScope(int device);
  ~DeviceScope();
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_ = -1;
};

// A value per device, computed on its first use on that device by `make`
// (with the device current): the device's properties that ops look up on
// every call, and the tables they keep on it.
template <typename T>
class DeviceLocal {
 public:
  template <typename F>
  const T& get(F&& make) {
    int d = static_cast<int>(vkt_current_device());
    TORCH_CHECK(d < kMaxDevices, "torch_vulkan: more than ", kMaxDevices, " devices");
    std::call_once(once_[d], [&] { values_[d] = make(); });
    return *values_[d];
  }

 private:
  std::array<std::once_flag, kMaxDevices> once_;
  std::array<std::optional<T>, kMaxDevices> values_;
};

// `const type name = expr;` computed once per device (`expr` evaluated with
// that device current): for a device's properties that a static would
// otherwise fix to the first device's.
#define VK_PER_DEVICE(type, name, ...)              \
  static ::vk::DeviceLocal<type> name##_per_device; \
  const type name = name##_per_device.get([&] { return static_cast<type>(__VA_ARGS__); })

namespace detail {

// The device index of the first vk tensor (or vk device) among an op's
// arguments, in `d` if it is still -1.
inline void note_tensor(int& d, const at::TensorBase& t) {
  if (d < 0 && t.defined() && t.device().type() == c10::DeviceType::PrivateUse1) d = t.device().index();
}

// The devices of an op's vk tensors: the first, and another if there is one.
struct ArgDevices {
  int first = -1, other = -1;
  void tensor(const at::TensorBase& t) {
    if (!t.defined() || t.device().type() != c10::DeviceType::PrivateUse1) return;
    int d = t.device().index();
    if (first < 0) {
      first = d;
    } else if (d != first && other < 0) {
      other = d;
    }
  }
  void device(const at::Device& dev) {
    if (first < 0 && dev.type() == c10::DeviceType::PrivateUse1 && dev.has_index()) first = dev.index();
  }
};

template <typename T>
void note(ArgDevices& d, const T& a) {
  using U = std::decay_t<T>;
  if constexpr (std::is_base_of_v<at::TensorBase, U>) {
    d.tensor(a);
  } else if constexpr (std::is_same_v<U, std::optional<at::Tensor>>) {
    if (a.has_value()) d.tensor(*a);
  } else if constexpr (std::is_same_v<U, at::TensorList>) {
    for (const at::Tensor& t : a) d.tensor(t);
  } else if constexpr (std::is_same_v<U, at::ITensorListRef>) {
    for (const at::Tensor& t : a) d.tensor(t);
  } else if constexpr (std::is_same_v<U, c10::List<std::optional<at::Tensor>>>) {
    for (std::optional<at::Tensor> t : a) {
      if (t.has_value()) d.tensor(*t);
    }
  } else if constexpr (std::is_same_v<U, std::optional<at::Device>>) {
    if (a.has_value()) d.device(*a);
  } else if constexpr (std::is_same_v<U, at::Device>) {
    d.device(a);
  }
}

[[noreturn]] void throw_two_devices(int a, int b);

// The device an op runs on: its first vk tensor's (or its vk `device`
// argument's); -1 for none, or with one device. With `same`, its vk tensors
// must all be on that device, as CUDA's kernels check: copies between
// devices are the only ops that take two.
template <typename... Args>
int device_of_args(bool same, const Args&... args) {
  if (device_count() <= 1) return -1;  // (vk:1 and up are errors earlier: check_device_index)
  ArgDevices d;
  (note(d, args), ...);
  if (same && d.other >= 0) throw_two_devices(d.first, d.other);
  return d.first;
}

template <typename FT, FT* fn, typename R, typename... Args>
auto guarded_static(bool same, c10::guts::typelist::typelist<Args...>*) {
  return [same](Args... args) -> R {
    DeviceScope scope(device_of_args(same, args...));
    return (*fn)(std::forward<Args>(args)...);
  };
}

template <typename F, typename R, typename... Args>
auto guarded_dynamic(bool same, F f, c10::guts::typelist::typelist<Args...>*) {
  return [same, f](Args... args) -> R {
    DeviceScope scope(device_of_args(same, args...));
    return f(std::forward<Args>(args)...);
  };
}

// Whether op `name` (an overload name, "copy_" or "_to_copy.out") may take
// tensors on two devices.
bool takes_two_devices(std::string_view name);

}  // namespace detail

// Kernel `fn` running with its arguments' device current; with `same`, an
// error for vk tensors on two devices.
template <typename FT, FT* fn>
auto guarded(c10::CompileTimeFunctionPointer<FT, fn>, bool same) {
  using traits = c10::guts::infer_function_traits_t<FT>;
  return detail::guarded_static<FT, fn, typename traits::return_type>(
      same, static_cast<typename traits::parameter_types*>(nullptr));
}

template <typename F>
auto guarded(F&& f, bool same) {
  using D = std::decay_t<F>;  // (a function decays to its pointer)
  using traits = c10::guts::infer_function_traits_t<std::remove_pointer_t<D>>;
  return detail::guarded_dynamic<D, typename traits::return_type>(
      same, D(std::forward<F>(f)), static_cast<typename traits::parameter_types*>(nullptr));
}

// torch::Library for TORCH_LIBRARY_IMPL blocks of vk kernels: each kernel
// runs with the device of its arguments current (`guarded`).
class DeviceLibrary {
 public:
  explicit DeviceLibrary(torch::Library& lib) : lib_(lib) {}

  template <typename Name, typename F>
  DeviceLibrary& impl(Name name, F&& f) {
    if constexpr (std::is_same_v<std::decay_t<F>, torch::CppFunction>) {
      lib_.impl(name, std::forward<F>(f));
    } else {
      bool same = !detail::takes_two_devices(std::string_view(name));
      lib_.impl(name, guarded(std::forward<F>(f), same));
    }
    return *this;
  }

  template <typename Schema>
  DeviceLibrary& def(Schema&& schema) {
    lib_.def(std::forward<Schema>(schema));
    return *this;
  }

 private:
  torch::Library& lib_;
};

}  // namespace vk
