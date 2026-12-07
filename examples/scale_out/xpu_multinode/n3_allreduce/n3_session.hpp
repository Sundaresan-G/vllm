#pragma once

#include "n3_allreduce.hpp"

#include <memory>
#include <functional>
#include <string>

namespace ar_p2p::n3 {

inline constexpr std::size_t cutoff_bytes = 16 * 1024;

using Exchange = std::function<std::vector<std::string>(const std::string&)>;
using Barrier = std::function<void()>;

// One rank group (1 x 8 or 2 x 8), one in-order queue per rank. Construction
// and close are collective and must happen outside capture. Destroy all graphs
// before close.
class Session {
 public:
  Session(sycl::queue queue, int rank, int size, int local_rank,
          const Exchange& exchange);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  enum class Type { bf16, fp16, fp32 };
  void submit(const sycl::queue& queue, Type type, void* data,
              std::size_t bytes);
  void close(const Barrier& barrier);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ar_p2p::n3