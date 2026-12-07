#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ar_p2p::n3 {

template <typename T>
inline constexpr bool is_supported_element_v =
    std::is_same_v<T, sycl::ext::oneapi::bfloat16> ||
    std::is_same_v<T, sycl::half> || std::is_same_v<T, float>;

inline constexpr int ranks_per_node = 8;
inline constexpr int flag_stride = 64 / sizeof(std::uint32_t);
inline constexpr int max_work_groups = 24;
inline constexpr std::size_t payload_alignment = 512;

struct Config {
  std::size_t max_payload_bytes;
  int local_rank;                // 0..7, NUMA halves 0..3 and 4..7
  int work_groups_per_peer = 4;  // Three peers per half
  bool cross_node = true;        // False for single-node hier1_ll
};

struct Buffers {
  // Each entry is the IPC mapping of that rank's zeroed local_window_bytes()
  // allocation.
  std::array<std::byte*, ranks_per_node> peer_windows;
  // Two parity slots per direction; each slot is rail_bytes(config,
  // max_payload_bytes).
  std::array<std::byte*, 2> rail_send;
  std::array<const std::byte*, 2> rail_recv;
  std::uint32_t*
      generations;  // Zeroed device array, work_group_count(config) entries
  std::uint32_t*
      error;  // Zeroed device word; sticky nonzero on GPU polling timeout
  std::uint32_t* ready;  // Zeroed host USM, max_work_groups * flag_stride words
  std::uint32_t* descriptors;  // Four host-USM words: [parity][work-group
                               // count, wire bytes]
};

int work_group_count(const Config& config);
std::size_t local_window_bytes(const Config& config);
std::size_t rail_bytes(const Config& config, std::size_t payload_bytes);

// Submit one hierarchical full-exchange sum across one or two eight-rank nodes.
// Every rank exchanges its full input within its NUMA half, its full partial
// sum with its cross-NUMA partner, and (if cross_node) its full node sum with
// its cross-node peer. T is deduced from the typed pointers: BF16, FP16, or
// FP32. Every stage sums in FP32 and packs back to T. Input and output must be
// identical or disjoint, contiguous GPU buffers. Device data buffers must be
// 16-byte aligned. Sizes are bytes for every T (multiply element count by
// sizeof(T)). Use one in-order queue per rank (or record on it for replay). All
// ranks must submit the same sequence of types and sizes, with matching
// configurations. Keep the config fixed while state is live, do not mix
// concurrent streams, and reset before the 32-bit generation wraps. The
// external proxy processes s = 1, 2, ... in order. It waits for ready[wg *
// flag_stride]
// >= s for every WG, then acquires before reading descriptors[2*(s&1) + 1] for
// the byte count. It writes that many bytes from rail_send[s&1] to
// rail_recv[s&1] on the other node's same local rank. Wait for local TX
// completion of s-2 before posting s and keep driving progress. The kernel
// polls incoming LL data directly; no target CQ event or CPU release is needed.
// The caller owns all state, including IPC and MR lifetimes through graph
// replay. Treat nonzero error as fatal to that state; discard outputs and reset
// all peers together.
template <typename T>
std::enable_if_t<is_supported_element_v<T>, sycl::event> allreduce_n3(
    sycl::queue& queue, const Config& config, const Buffers& buffers,
    const T* input, T* output, std::size_t payload_bytes,
    const std::vector<sycl::event>& dependencies = {});

}  // namespace ar_p2p::n3