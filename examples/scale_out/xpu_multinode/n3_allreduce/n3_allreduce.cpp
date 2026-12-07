#include "n3_allreduce.hpp"

#include <limits>
#include <stdexcept>

namespace ar_p2p::n3 {
namespace {

using u2 = sycl::vec<std::uint32_t, 2>;
using u4 = sycl::vec<std::uint32_t, 4>;
constexpr int half = ranks_per_node / 2;
constexpr int lanes = 16;
constexpr int work_group_size = 256;
constexpr std::size_t max_local_slots =
    2 * 2 * ranks_per_node;  // Two IPC phases, two parity slots.
constexpr std::uint64_t spin_limit = 1ull << 26;

void validate(const Config& config) {
  if (config.local_rank < 0 || config.local_rank >= ranks_per_node ||
      config.work_groups_per_peer < 1 ||
      config.work_groups_per_peer > max_work_groups / (half - 1) ||
      config.max_payload_bytes == 0 ||
      config.max_payload_bytes % payload_alignment ||
      config.max_payload_bytes >
          std::numeric_limits<std::uint32_t>::max() / 2 ||
      config.max_payload_bytes >
          std::numeric_limits<std::size_t>::max() / (2 * max_local_slots)) {
    throw std::invalid_argument("invalid N3 allreduce configuration");
  }
}

bool aligned(const void* ptr, std::size_t alignment) {
  return ptr && reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

// An LL line always carries eight payload bytes: four 16-bit values or two FP32
// values.
template <typename T>
struct Codec {
  static constexpr int elements = sizeof(u2) / sizeof(T);
  using Acc = sycl::vec<float, elements>;

  static u2 load(const T* data, std::size_t index) {
    u2 words;
    __builtin_memcpy(&words, data + index * elements, sizeof(words));
    return words;
  }

  static void store(T* data, std::size_t index, u2 words) {
    __builtin_memcpy(data + index * elements, &words, sizeof(words));
  }

  static Acc unpack(u2 words) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
      const auto bits = sycl::bit_cast<sycl::vec<std::uint16_t, 4>>(words)
                            .convert<std::uint32_t>();
      return sycl::bit_cast<Acc>(bits << 16u);
    } else if constexpr (std::is_same_v<T, sycl::half>) {
      return sycl::bit_cast<sycl::vec<sycl::half, 4>>(words).convert<float>();
    } else {
      return sycl::bit_cast<Acc>(words);
    }
  }

  static u2 pack(Acc values) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
      const auto bits = sycl::bit_cast<u4>(values);
      const auto rounded = ((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u)
                               .template convert<std::uint16_t>();
      return sycl::bit_cast<u2>(rounded);
    } else if constexpr (std::is_same_v<T, sycl::half>) {
      return sycl::bit_cast<u2>(
          values.template convert<sycl::half, sycl::rounding_mode::rte>());
    } else {
      return sycl::bit_cast<u2>(values);
    }
  }
};

static inline u4 pack_ll(u2 words, std::uint32_t seq) {
  return u4(words[0], seq, words[1], seq);
}

#if defined(__SYCL_DEVICE_ONLY__)
  #if !defined(__SPIR__) && !defined(__SPIRV__)
    #error "N3 LL loads/stores require Intel GPU vISA via SPIR-V"
  #endif
using native_u4 = std::uint32_t __attribute__((ext_vector_type(4)));
#endif

static inline void store_ll(void* dst, u4 value) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "\nlsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32x4\n" ::"rw"(dst),
      "rw"(reinterpret_cast<native_u4&>(value)));
#else
  (void)dst;
  (void)value;
#endif
}

template <bool FromNic>
static inline u2 poll_ll(sycl::sub_group sg, const u4* src, std::uint32_t seq,
                         bool& timeout) {
  for (std::uint64_t spin = 0;; ++spin) {
    u4 value(0u);
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (FromNic) {
      asm volatile("\nlsc_load.ugm.uc.uc (M1, 16) %0:d32x4 flat[%1]:a64\n"
                   : "=rw"(reinterpret_cast<native_u4&>(value))
                   : "rw"(src));
    } else {
      asm volatile("\nlsc_load.ugm.uc.ca (M1, 16) %0:d32x4 flat[%1]:a64\n"
                   : "=rw"(reinterpret_cast<native_u4&>(value))
                   : "rw"(src));
    }
#else
    (void)src;
#endif
    if (!sycl::any_of_group(sg, value[1] != seq || value[3] != seq)) {
      return u2(value[0], value[2]);
    }
    if (spin == spin_limit) {
      timeout = true;
      return u2(0u);
    }
  }
}

template <typename T, bool CrossNode>
class N3AllreduceKernel;

template <typename T, bool CrossNode>
sycl::event launch(sycl::queue& queue, const Config& config,
                   const Buffers& buffers, const T* input, T* output,
                   std::size_t bytes,
                   const std::vector<sycl::event>& dependencies) {
  using C = Codec<T>;
  const int groups = work_group_count(config);
  const std::size_t stride = 2 * config.max_payload_bytes;
  const auto rows = static_cast<std::uint32_t>(bytes / (lanes * sizeof(u2)));
  const int me = config.local_rank;
  const int half_base = (me / half) * half;
  const int local = me % half;
  const int partner = (me + half) % ranks_per_node;

  return queue.submit([&](sycl::handler& handler) {
    handler.depends_on(dependencies);
    handler.parallel_for<N3AllreduceKernel<T, CrossNode>>(
        sycl::nd_range<1>(groups * work_group_size, work_group_size),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(lanes)]] {
          const auto group = item.get_group();
          const auto sg = item.get_sub_group();
          const auto wg = item.get_group_linear_id();
          const auto lid = item.get_local_linear_id();
          const auto lane = sg.get_local_linear_id();
          constexpr int subgroups = work_group_size / lanes;
          const auto first_row = wg * subgroups + sg.get_group_linear_id();
          const auto row_step = groups * subgroups;
          // Each WG advances once per collective, including graph replay. All
          // WGs start at zero; a fast WG cannot bump another WG's generation
          // mid-kernel.
          const auto seq = sycl::group_broadcast(
              group, lid == 0 ? buffers.generations[wg] + 1 : 0u, 0);
          const auto parity = seq & 1u;
          auto* send = reinterpret_cast<u4*>(buffers.rail_send[parity]);
          auto* recv = reinterpret_cast<const u4*>(buffers.rail_recv[parity]);
          bool timeout = false;

          auto slot = [&](int rank, int phase, int src, std::size_t row) {
            auto offset =
                ((phase * 2 + parity) * ranks_per_node + src) * stride;
            return reinterpret_cast<u4*>(buffers.peer_windows[rank] + offset) +
                   row * lanes + lane;
          };
          // Exchange full inputs within each NUMA half.
          for (auto row = first_row; row < rows; row += row_step) {
            const auto message =
                pack_ll(C::load(input, row * lanes + lane), seq);
            for (int j = 1; j < half; ++j) {
              const int peer = (local + j) % half;
              store_ll(slot(half_base + peer, 0, me, row), message);
            }
          }
          // Exchange full NUMA partial sums with the paired rank in the other
          // half.
          for (auto row = first_row; row < rows; row += row_step) {
            const auto idx = row * lanes + lane;
            typename C::Acc sum(0.f);
            for (int j = 0; j < half; ++j) {
              const auto value =
                  j == local
                      ? C::load(input, idx)
                      : poll_ll<false>(sg, slot(me, 0, half_base + j, row), seq,
                                       timeout);
              sum += C::unpack(value);
            }
            const auto partial = C::pack(sum);
            C::store(output, idx, partial);
            store_ll(slot(partner, 1, me, row), pack_ll(partial, seq));
          }
          for (auto row = first_row; row < rows; row += row_step) {
            const auto idx = row * lanes + lane;
            const auto peer =
                poll_ll<false>(sg, slot(me, 1, partner, row), seq, timeout);
            const auto partial = C::load(output, idx);
            const auto sum = C::pack(C::unpack(partial) + C::unpack(peer));
            C::store(output, idx, sum);
            if constexpr (CrossNode)
              send[row * lanes + lane] = pack_ll(sum, seq);
          }

          if constexpr (CrossNode) {
            // GPU -> host proxy: publish only after this WG's rail writes are
            // released.
            sycl::atomic_fence(sycl::memory_order::release,
                               sycl::memory_scope::system);
            sycl::group_barrier(group);
            if (lid == 0) {
              if (wg == 0) {
                volatile std::uint32_t* descriptor =
                    buffers.descriptors + 2 * parity;
                descriptor[0] = groups;
                descriptor[1] = rows * lanes * sizeof(u4);
              }
              sycl::atomic_fence(sycl::memory_order::release,
                                 sycl::memory_scope::system);
              static_cast<volatile std::uint32_t*>(
                  buffers.ready)[wg * flag_stride] = seq;
              sycl::atomic_fence(sycl::memory_order::release,
                                 sycl::memory_scope::system);
            }

            // NIC -> GPU: no host release flag; poll both sequence words of
            // each line.
            for (auto row = first_row; row < rows; row += row_step) {
              const auto idx = row * lanes + lane;
              const auto remote =
                  poll_ll<true>(sg, recv + row * lanes + lane, seq, timeout);
              const auto node_sum = C::load(output, idx);
              const auto sum = C::pack(C::unpack(node_sum) + C::unpack(remote));
              C::store(output, idx, sum);
            }
          }
          const bool failed = sycl::any_of_group(group, timeout);
          if (lid == 0) {
            buffers.generations[wg] = seq;
            if (failed) {
              sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                               sycl::memory_scope::device,
                               sycl::access::address_space::global_space>
                  error(*buffers.error);
              error.store(1);
            }
          }
        });
  });
}

}  // namespace

int work_group_count(const Config& config) {
  validate(config);
  return (half - 1) * config.work_groups_per_peer;
}

std::size_t local_window_bytes(const Config& config) {
  validate(config);
  return max_local_slots * 2 * config.max_payload_bytes;
}

std::size_t rail_bytes(const Config& config, std::size_t payload_bytes) {
  validate(config);
  if (payload_bytes == 0 || payload_bytes > config.max_payload_bytes ||
      payload_bytes % payload_alignment) {
    throw std::invalid_argument(
        "N3 payload must be a nonzero multiple of 512 bytes within capacity");
  }
  return config.cross_node ? 2 * payload_bytes : 0;
}

template <typename T>
std::enable_if_t<is_supported_element_v<T>, sycl::event> allreduce_n3(
    sycl::queue& queue, const Config& config, const Buffers& buffers,
    const T* input, T* output, std::size_t payload_bytes,
    const std::vector<sycl::event>& dependencies) {
  (void)rail_bytes(config, payload_bytes);
  const auto in_addr = reinterpret_cast<std::uintptr_t>(input);
  const auto out_addr = reinterpret_cast<std::uintptr_t>(output);
  const auto separation =
      in_addr < out_addr ? out_addr - in_addr : in_addr - out_addr;
  if (!queue.has_property<sycl::property::queue::in_order>() ||
      queue.get_backend() != sycl::backend::ext_oneapi_level_zero ||
      !queue.get_device().is_gpu() || !aligned(input, 16) ||
      !aligned(output, 16) || (separation && separation < payload_bytes) ||
      !aligned(buffers.generations, 4) || !aligned(buffers.error, 4) ||
      (config.cross_node &&
       (!aligned(buffers.ready, 4) || !aligned(buffers.descriptors, 4)))) {
    throw std::invalid_argument("invalid N3 queue or buffers");
  }
  for (const auto* window : buffers.peer_windows) {
    if (!aligned(window, 16))
      throw std::invalid_argument("invalid N3 IPC window");
  }
  for (int p = 0; config.cross_node && p < 2; ++p) {
    if (!aligned(buffers.rail_send[p], 16) ||
        !aligned(buffers.rail_recv[p], 16)) {
      throw std::invalid_argument("invalid N3 rail buffer");
    }
  }
  if (config.cross_node)
    return launch<T, true>(queue, config, buffers, input, output, payload_bytes,
                           dependencies);
  return launch<T, false>(queue, config, buffers, input, output, payload_bytes,
                          dependencies);
}

template sycl::event allreduce_n3(sycl::queue&, const Config&, const Buffers&,
                                  const sycl::ext::oneapi::bfloat16*,
                                  sycl::ext::oneapi::bfloat16*, std::size_t,
                                  const std::vector<sycl::event>&);
template sycl::event allreduce_n3(sycl::queue&, const Config&, const Buffers&,
                                  const sycl::half*, sycl::half*, std::size_t,
                                  const std::vector<sycl::event>&);
template sycl::event allreduce_n3(sycl::queue&, const Config&, const Buffers&,
                                  const float*, float*, std::size_t,
                                  const std::vector<sycl::event>&);

}  // namespace ar_p2p::n3

#ifdef N3_ALLREDUCE_TEST_MAIN
int run_n3_allreduce_test(
    int argc, char** argv);  // Defined by the separate smoke-test driver.

int main(int argc, char** argv) { return run_n3_allreduce_test(argc, argv); }
#endif