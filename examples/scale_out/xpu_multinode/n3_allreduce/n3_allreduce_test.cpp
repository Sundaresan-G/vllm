#if defined(N3_ALLREDUCE_TEST_MAIN) || defined(N3_ALLREDUCE_SESSION)
  #include "n3_allreduce.hpp"
  #ifdef N3_ALLREDUCE_SESSION
    #include "n3_session.hpp"
  #endif

  #include <level_zero/ze_api.h>
  #ifdef N3_ALLREDUCE_TEST_MAIN
    #include <mpi.h>
  #endif
  #include <rdma/fi_cm.h>
  #include <rdma/fi_domain.h>
  #include <rdma/fi_endpoint.h>
  #include <rdma/fi_rma.h>
  #include <sycl/ext/oneapi/backend/level_zero.hpp>
  #include <sycl/ext/oneapi/experimental/graph.hpp>
  #include <sys/prctl.h>
  #include <sys/syscall.h>
  #include <unistd.h>

  #include <algorithm>
  #include <atomic>
  #include <chrono>
  #include <cstdlib>
  #include <functional>
  #include <cstring>
  #include <iostream>
  #include <stdexcept>
  #include <string>
  #include <string_view>
  #include <thread>
  #include <utility>

namespace {
namespace n3 = ar_p2p::n3;
namespace graph = sycl::ext::oneapi::experimental;
constexpr auto l0 = sycl::backend::ext_oneapi_level_zero;
using Clock = std::chrono::steady_clock;
constexpr int graph1_reps = 15, graphk_reps = 5, graphk_ops = 1000;
using Gather = std::function<std::vector<std::string>(const std::string&)>;

template <typename T>
std::string pack(const T& value) {
  return {reinterpret_cast<const char*>(&value), sizeof(T)};
}

template <typename T>
T unpack(const std::string& data) {
  if (data.size() != sizeof(T))
    throw std::runtime_error("invalid N3 bootstrap record size");
  T value{};
  std::memcpy(&value, data.data(), sizeof(T));
  return value;
}

  #ifdef N3_ALLREDUCE_TEST_MAIN
Gather mpi_gather(MPI_Comm comm) {
  return [comm](const std::string& local) {
    int size = 0;
    MPI_Comm_size(comm, &size);
    std::string data(size * local.size(), '\0');
    MPI_Allgather(local.data(), local.size(), MPI_BYTE, data.data(),
                  local.size(), MPI_BYTE, comm);
    std::vector<std::string> result;
    for (int i = 0; i < size; ++i)
      result.push_back(data.substr(i * local.size(), local.size()));
    return result;
  };
}
  #endif

void check_ze(ze_result_t rc, const char* op) {
  if (rc != ZE_RESULT_SUCCESS)
    throw std::runtime_error(std::string(op) + ": " + std::to_string(rc));
}

void check_fi(ssize_t rc, const char* op) {
  if (rc < 0)
    throw std::runtime_error(std::string(op) + ": " +
                             fi_strerror(static_cast<int>(-rc)));
}

std::string rail_domain(int local_rank) {
  const char* value = std::getenv("CCL_OFI_DOMAIN_NAMES");
  if (!value || !*value) return {};
  std::string_view names(value);
  std::string selected;
  int rank = 0;
  for (;;) {
    const auto comma = names.find(',');
    auto name = names.substr(0, comma);
    const auto first = name.find_first_not_of(" \t");
    if (first == name.npos || name.find(':') != name.npos)
      throw std::invalid_argument(
          "N3 requires one OFI domain per local rank in CCL_OFI_DOMAIN_NAMES");
    name = name.substr(first, name.find_last_not_of(" \t") - first + 1);
    if (rank++ == local_rank) selected = name;
    if (comma == names.npos) break;
    names.remove_prefix(comma + 1);
  }
  if (rank != n3::ranks_per_node || selected.empty())
    throw std::invalid_argument(
        "N3 requires eight entries in CCL_OFI_DOMAIN_NAMES (one per local "
        "rank)");
  return selected;
}

struct Rail {
  fi_info* info = nullptr;
  fid_fabric* fabric = nullptr;
  fid_domain* domain = nullptr;
  fid_cq* cq = nullptr;
  fid_av* av = nullptr;
  fid_ep* ep = nullptr;
  fid_mr* mr = nullptr;
  fi_addr_t peer = FI_ADDR_UNSPEC;
  std::array<std::uint64_t, 2> remote{};  // address (or offset zero), key
  std::size_t slot_bytes = 0;
  std::array<fi_context2, 2> contexts{};

  void open(const Gather& gather, int peer_rank, int local_rank,
            const sycl::device& device, std::byte* memory, std::size_t stride) {
    slot_bytes = stride;
    const auto requested_domain = rail_domain(local_rank);
    auto* hints = fi_allocinfo();
    if (!hints) throw std::bad_alloc();
    hints->caps = FI_MSG | FI_HMEM | FI_RMA;
    hints->mode = FI_CONTEXT | FI_CONTEXT2;
    hints->ep_attr->type = FI_EP_RDM;
    hints->domain_attr->threading = FI_THREAD_DOMAIN;
    hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_HMEM | FI_MR_VIRT_ADDR |
                                  FI_MR_ALLOCATED | FI_MR_PROV_KEY |
                                  FI_MR_ENDPOINT;
    if (!requested_domain.empty()) {
      hints->domain_attr->name = strdup(requested_domain.c_str());
      if (!hints->domain_attr->name) {
        fi_freeinfo(hints);
        throw std::bad_alloc();
      }
    }
    const auto rc =
        fi_getinfo(FI_VERSION(1, 18), nullptr, nullptr, 0, hints, &info);
    fi_freeinfo(hints);
    if (rc < 0 && !requested_domain.empty())
      throw std::runtime_error("N3 cannot open OFI domain " + requested_domain +
                               ": " + fi_strerror(-rc));
    check_fi(rc, "fi_getinfo");
    if (!requested_domain.empty()) {
      if (!info->domain_attr->name ||
          requested_domain != info->domain_attr->name)
        throw std::runtime_error(
            "N3 libfabric returned a different OFI domain than " +
            requested_domain);
      std::cerr << "N3 local rank " << local_rank << ": OFI domain "
                << requested_domain << '\n';
    }
    check_fi(fi_fabric(info->fabric_attr, &fabric, nullptr), "fi_fabric");
    check_fi(fi_domain(fabric, info, &domain, nullptr), "fi_domain");
    fi_cq_attr cq_attr{};
    cq_attr.format = FI_CQ_FORMAT_CONTEXT;
    cq_attr.size = 64;
    check_fi(fi_cq_open(domain, &cq_attr, &cq, nullptr), "fi_cq_open");
    fi_av_attr av_attr{};
    av_attr.type = FI_AV_TABLE;
    check_fi(fi_av_open(domain, &av_attr, &av, nullptr), "fi_av_open");
    check_fi(fi_endpoint(domain, info, &ep, nullptr), "fi_endpoint");
    check_fi(fi_ep_bind(ep, &cq->fid, FI_TRANSMIT | FI_RECV), "bind CQ");
    check_fi(fi_ep_bind(ep, &av->fid, 0), "bind AV");
    check_fi(fi_enable(ep), "fi_enable");

    std::array<char, 256> addr{}, peer_addr{};
    size_t len = addr.size();
    check_fi(fi_getname(&ep->fid, addr.data(), &len), "fi_getname");
    peer_addr = unpack<decltype(peer_addr)>(gather(pack(addr)).at(peer_rank));
    if (fi_av_insert(av, peer_addr.data(), 1, &peer, 0, nullptr) != 1)
      throw std::runtime_error("fi_av_insert failed");

    const auto driver = sycl::get_native<l0>(device.get_platform());
    const auto gpu = sycl::get_native<l0>(device);
    std::uint32_t count = 0;
    check_ze(zeDeviceGet(driver, &count, nullptr), "zeDeviceGet count");
    if (!count) throw std::runtime_error("no Level Zero devices");
    std::vector<ze_device_handle_t> devices(count);
    check_ze(zeDeviceGet(driver, &count, devices.data()), "zeDeviceGet list");
    auto it = std::find(devices.begin(), devices.end(), gpu);
    if (it == devices.end())
      throw std::runtime_error("GPU missing from Level Zero device list");
    iovec vec{memory, 4 * slot_bytes};
    fi_mr_attr attr{};
    attr.mr_iov = &vec;
    attr.iov_count = 1;
    attr.access = FI_SEND | FI_RECV | FI_WRITE | FI_REMOTE_WRITE;
    attr.iface = FI_HMEM_ZE;
    attr.device.ze = static_cast<int>(it - devices.begin());
    check_fi(fi_mr_regattr(domain, &attr, 0, &mr), "FI_HMEM_ZE registration");
    if (info->domain_attr->mr_mode & FI_MR_ENDPOINT) {
      check_fi(fi_mr_bind(mr, &ep->fid, 0), "fi_mr_bind");
      check_fi(fi_mr_enable(mr), "fi_mr_enable");
    }
    const std::uint64_t base = (info->domain_attr->mr_mode & FI_MR_VIRT_ADDR)
                                   ? reinterpret_cast<std::uintptr_t>(memory)
                                   : 0;
    const std::array<std::uint64_t, 2> local{base, fi_mr_key(mr)};
    remote = unpack<decltype(remote)>(gather(pack(local)).at(peer_rank));
  }

  void progress(std::array<int, 2>& pending) {
    fi_cq_entry entry{};
    const auto rc = fi_cq_read(cq, &entry, 1);
    if (rc == -FI_EAGAIN) return;
    if (rc == -FI_EAVAIL) {
      fi_cq_err_entry error{};
      check_fi(fi_cq_readerr(cq, &error, 0), "fi_cq_readerr");
      check_fi(-error.err, "RDMA completion");
    }
    check_fi(rc, "fi_cq_read");
    for (int p = 0; p < 2; ++p) {
      if (rc == 1 && entry.op_context == &contexts[p]) pending[p] = 0;
    }
  }

  #ifdef N3_ALLREDUCE_SESSION
  // Nothing is queued on the host for an individual op. GPU execution alone
  // advances the sequence, including multiple replays of the same graph.
  void run_live(std::stop_token stop, const n3::Buffers& buffers, int groups,
                std::size_t capacity) {
    const volatile std::uint32_t* ready = buffers.ready;
    const volatile std::uint32_t* desc = buffers.descriptors;
    std::array<int, 2> pending{};
    for (std::uint32_t seq = 1; !stop.stop_requested();) {
      progress(pending);
      int wg = 0;
      while (wg < groups && ready[wg * n3::flag_stride] >= seq) ++wg;
      const int p = seq & 1u;
      if (wg != groups || pending[p]) continue;
      std::atomic_thread_fence(std::memory_order_acquire);
      const std::uint32_t bytes = desc[2 * p + 1];
      if (desc[2 * p] != static_cast<unsigned>(groups) || bytes == 0 ||
          bytes > capacity || bytes % (2 * n3::payload_alignment))
        throw std::runtime_error("invalid N3 proxy descriptor");
      const auto rc =
          fi_write(ep, buffers.rail_send[p], bytes, fi_mr_desc(mr), peer,
                   remote[0] + (2 + p) * slot_bytes, remote[1], &contexts[p]);
      if (rc == -FI_EAGAIN) continue;
      check_fi(rc, "fi_write");
      pending[p] = 1;
      if (++seq == 0)
        throw std::runtime_error("N3 generation counter exhausted");
    }
    const auto deadline = Clock::now() + std::chrono::seconds(15);
    while (pending[0] || pending[1]) {
      if (Clock::now() >= deadline)
        throw std::runtime_error("N3 proxy TX drain timed out");
      progress(pending);
    }
  }
  #endif

  // Keep progress on both parity slots while waiting for the GPU's next
  // descriptor.
  void run(std::stop_token stop, const n3::Buffers& buffers, int groups,
           std::size_t bytes, int iterations, std::atomic<int>& completed) {
    const volatile std::uint32_t* ready = buffers.ready;
    const volatile std::uint32_t* desc = buffers.descriptors;
    std::array<int, 2> pending{};
    auto poll = [&](int posted) {
      progress(pending);
      int done = posted;
      for (int s : pending)
        if (s) done = std::min(done, s - 1);
      if (done > completed.load(std::memory_order_relaxed)) {
        completed.store(done, std::memory_order_release);
        completed.notify_one();
      }
    };
    for (int s = 1; s <= iterations; ++s) {
      const auto deadline = Clock::now() + std::chrono::seconds(15);
      auto keep_waiting = [&] {
        if (Clock::now() >= deadline)
          throw std::runtime_error("proxy timeout at generation " +
                                   std::to_string(s));
        return !stop.stop_requested();
      };
      for (int wg = 0; wg < groups; ++wg) {
        while (ready[wg * n3::flag_stride] < static_cast<unsigned>(s)) {
          if (!keep_waiting()) return;
          poll(s - 1);
        }
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      const int p = s & 1;
      if (desc[2 * p] != static_cast<unsigned>(groups) ||
          desc[2 * p + 1] != bytes)
        throw std::runtime_error("unexpected GPU rail descriptor");
      while (pending[p]) {
        if (!keep_waiting()) return;
        poll(s - 1);
      }
      ssize_t rc;
      while ((rc = fi_write(ep, buffers.rail_send[p], bytes, fi_mr_desc(mr),
                            peer, remote[0] + (2 + p) * slot_bytes, remote[1],
                            &contexts[p])) == -FI_EAGAIN) {
        if (!keep_waiting()) return;
        poll(s - 1);
      }
      check_fi(rc, "fi_write");
      pending[p] = s;
      poll(s);
    }
    const auto deadline = Clock::now() + std::chrono::seconds(15);
    while (pending[0] || pending[1]) {
      if (stop.stop_requested()) return;
      if (Clock::now() >= deadline)
        throw std::runtime_error("proxy timeout draining final writes");
      poll(iterations);
    }
  }

  ~Rail() {
    if (ep) fi_close(&ep->fid);
    if (mr) fi_close(&mr->fid);
    if (av) fi_close(&av->fid);
    if (cq) fi_close(&cq->fid);
    if (domain) fi_close(&domain->fid);
    if (fabric) fi_close(&fabric->fid);
    if (info) fi_freeinfo(info);
  }
};

struct DeviceBuffers {
  sycl::queue queue;
  n3::Buffers buffers{};
  std::byte* window = nullptr;
  std::byte* rdma = nullptr;
  std::uint32_t* state = nullptr;
  std::uint32_t* host = nullptr;
  ze_ipc_mem_handle_t own{};
  bool exported = false;
  std::array<int, n3::ranks_per_node> imported_fds;

  explicit DeviceBuffers(const sycl::queue& q) : queue(q) {
    imported_fds.fill(-1);
  }

  void open(const n3::Config& config, const Gather& gather,
            std::size_t stride) {
    const auto groups = n3::work_group_count(config);
    const auto window_bytes = n3::local_window_bytes(config);
    const auto zctx = sycl::get_native<l0>(queue.get_context());
    const auto zdev = sycl::get_native<l0>(queue.get_device());
    constexpr auto host_words = n3::max_work_groups * n3::flag_stride + 4;
    window = sycl::malloc_device<std::byte>(window_bytes, queue);
    state = sycl::malloc_device<std::uint32_t>(groups + 1, queue);
    if (!window || !state) throw std::bad_alloc();
    queue.memset(window, 0, window_bytes);
    queue.memset(state, 0, (groups + 1) * sizeof(*state)).wait_and_throw();
    buffers.generations = state;
    buffers.error = state + groups;
    if (config.cross_node) {
      rdma = sycl::malloc_device<std::byte>(4 * stride, queue);
      host = sycl::malloc_host<std::uint32_t>(host_words, queue);
      if (!rdma || !host) throw std::bad_alloc();
      queue.memset(rdma, 0, 4 * stride).wait_and_throw();
      std::fill_n(host, host_words, 0u);
      buffers.ready = host;
      buffers.descriptors = host + n3::max_work_groups * n3::flag_stride;
      for (int p = 0; p < 2; ++p) {
        buffers.rail_send[p] = rdma + p * stride;
        buffers.rail_recv[p] = rdma + (2 + p) * stride;
      }
    }

    check_ze(zeMemGetIpcHandle(zctx, window, &own), "zeMemGetIpcHandle");
    exported = true;
    std::array<ze_ipc_mem_handle_t, n3::ranks_per_node> handles{};
    std::array<int, n3::ranks_per_node> pids{};
    const int pid = getpid();
    const auto all_handles = gather(pack(own));
    const auto all_pids = gather(pack(pid));
    for (int r = 0; r < n3::ranks_per_node; ++r) {
      handles[r] = unpack<ze_ipc_mem_handle_t>(all_handles.at(r));
      pids[r] = unpack<int>(all_pids.at(r));
    }
    for (int r = 0; r < n3::ranks_per_node; ++r) {
      if (r == config.local_rank) {
        buffers.peer_windows[r] = window;
        continue;
      }
      void* mapping = nullptr;
      if (zeMemOpenIpcHandle(zctx, zdev, handles[r], 0, &mapping) !=
          ZE_RESULT_SUCCESS) {
        int fd = -1;
        std::memcpy(&fd, handles[r].data, sizeof(fd));
        const auto pidfd = syscall(SYS_pidfd_open, pids[r], 0);
        if (pidfd < 0) throw std::runtime_error("pidfd_open failed");
        imported_fds[r] =
            static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, fd, 0));
        ::close(static_cast<int>(pidfd));
        if (imported_fds[r] < 0) throw std::runtime_error("pidfd_getfd failed");
        std::memcpy(handles[r].data, &imported_fds[r], sizeof(fd));
        check_ze(zeMemOpenIpcHandle(zctx, zdev, handles[r], 0, &mapping),
                 "open imported IPC handle");
      }
      buffers.peer_windows[r] = static_cast<std::byte*>(mapping);
    }
  }

  void unmap() {
    const auto zctx = sycl::get_native<l0>(queue.get_context());
    for (int r = 0; r < n3::ranks_per_node; ++r) {
      auto*& ptr = buffers.peer_windows[r];
      if (ptr && ptr != window) zeMemCloseIpcHandle(zctx, ptr);
      ptr = nullptr;
      if (imported_fds[r] >= 0) ::close(std::exchange(imported_fds[r], -1));
    }
  }

  ~DeviceBuffers() {
    unmap();
    if (exported)
      zeMemPutIpcHandle(sycl::get_native<l0>(queue.get_context()), own);
    if (host) sycl::free(host, queue);
    if (state) sycl::free(state, queue);
    if (rdma) sycl::free(rdma, queue);
    if (window) sycl::free(window, queue);
  }
};

  #ifdef N3_ALLREDUCE_TEST_MAIN
template <typename T>
void test(sycl::queue& queue, const n3::Config& config, int rank,
          int iterations, MPI_Comm node, MPI_Comm rail, int rail_peer,
          bool timings) {
  const auto bytes = config.max_payload_bytes;
  const auto groups = n3::work_group_count(config);
  const auto wire_bytes = n3::rail_bytes(config, bytes);
  const auto stride = (wire_bytes + 4095) & ~std::size_t(4095);
  const auto count = bytes / sizeof(T);
  DeviceBuffers allocations(queue);
  allocations.open(config, mpi_gather(node), stride);
  auto& buffers = allocations.buffers;
  auto* in = sycl::aligned_alloc_device<T>(16, count, queue);
  auto* out = sycl::aligned_alloc_device<T>(16, count, queue);
  if (!in || !out) throw std::bad_alloc();
  {
    Rail network;
    network.open(mpi_gather(rail), rail_peer, config.local_rank,
                 queue.get_device(), allocations.rdma, stride);
    std::vector<T> input(count), result(count);
    MPI_Barrier(MPI_COMM_WORLD);
    std::atomic<int> completed{0};
    const int total_ops =
        iterations +
        (timings ? 1 + graph1_reps + (1 + graphk_reps) * graphk_ops : 0);
    std::jthread proxy([&](std::stop_token stop) {
      try {
        network.run(stop, buffers, groups, wire_bytes, total_ops, completed);
      } catch (const std::exception& e) {
        std::cerr << "rank " << rank << " proxy: " << e.what() << '\n';
        completed.store(-1, std::memory_order_release);
        completed.notify_one();
      }
    });
    auto prepare = [&](int step) {
      for (std::size_t i = 0; i < count; ++i)
        input[i] = T(float(rank + (i + step) % 5));
      queue.memcpy(in, input.data(), bytes);
      queue.memset(out, 0xff, bytes).wait_and_throw();
    };
    auto verify = [&](int step) {
      std::uint32_t error = 0;
      queue.memcpy(result.data(), out, bytes);
      queue.memcpy(&error, buffers.error, sizeof(error)).wait_and_throw();
      if (error)
        throw std::runtime_error("GPU polling timed out at generation " +
                                 std::to_string(step));
      for (std::size_t i = 0; i < count; ++i) {
        const float expected = 120.f + 16.f * float((i + step) % 5);
        if (float(result[i]) != expected)
          throw std::runtime_error("wrong result at generation " +
                                   std::to_string(step) + ", element " +
                                   std::to_string(i));
      }
    };
    auto drain = [&](int generation) {
      int done;
      while ((done = completed.load(std::memory_order_acquire)) >= 0 &&
             done < generation)
        completed.wait(done);
      if (done < 0) throw std::runtime_error("RDMA progress failed");
    };
    for (int step = 1; step <= iterations; ++step) {
      prepare(step);
      n3::allreduce_n3(queue, config, buffers, in, out, bytes).wait_and_throw();
      verify(step);
      drain(step);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
      std::cout << "Correctness PASS: " << bytes << " bytes, " << iterations
                << " changing-input operations\n"
                << std::flush;
    if (timings) {
      int generation = iterations;
      for (const int ops : {1, graphk_ops}) {
        const int reps = ops == 1 ? graph1_reps : graphk_reps;
        graph::command_graph recorded(queue.get_context(), queue.get_device());
        recorded.begin_recording(queue);
        for (int i = 0; i < ops; ++i)
          n3::allreduce_n3(queue, config, buffers, in, out, bytes);
        recorded.end_recording(queue);
        const auto executable = recorded.finalize();
        std::vector<double> samples;
        for (int rep = -1; rep < reps; ++rep) {
          const int pattern = generation + 1;
          prepare(pattern);
          MPI_Barrier(MPI_COMM_WORLD);
          const auto start = Clock::now();
          queue.ext_oneapi_graph(executable).wait_and_throw();
          const double local_us =
              std::chrono::duration<double, std::micro>(Clock::now() - start)
                  .count() /
              ops;
          verify(pattern);
          generation += ops;
          drain(generation);
          double max_us = 0;
          MPI_Allreduce(&local_us, &max_us, 1, MPI_DOUBLE, MPI_MAX,
                        MPI_COMM_WORLD);
          if (rep >= 0) samples.push_back(max_us);
        }
        std::sort(samples.begin(), samples.end());
        if (rank == 0)
          std::cout << "GRAPH bytes=" << bytes << " ops=" << ops
                    << " reps=" << reps
                    << " us/op=" << samples[samples.size() / 2] << '\n'
                    << std::flush;
      }
    }
    proxy.join();
    MPI_Barrier(MPI_COMM_WORLD);
  }
  allocations.unmap();
  MPI_Barrier(node);
  sycl::free(in, queue);
  sycl::free(out, queue);
}
  #endif
}  // namespace

  #ifdef N3_ALLREDUCE_SESSION
namespace ar_p2p::n3 {

struct Session::Impl {
  static constexpr auto capacity = cutoff_bytes;
  Config config;
  DeviceBuffers allocations;
  Rail network;
  std::jthread proxy;
  Impl(sycl::queue q, int rank, int size, int local_rank,
       const Exchange& exchange)
      : config{capacity, local_rank}, allocations(q) {
    if (!q.has_property<sycl::property::queue::in_order>() ||
        q.get_backend() != l0 || !q.get_device().is_gpu() ||
        q.ext_oneapi_get_state() !=
            sycl::ext::oneapi::experimental::queue_state::executing)
      throw std::invalid_argument(
          "N3 requires an in-order Level Zero XPU stream outside capture at "
          "initialization");
    if ((size != ranks_per_node && size != 2 * ranks_per_node) || rank < 0 ||
        rank >= size || local_rank != rank % ranks_per_node)
      throw std::invalid_argument(
          "N3 requires contiguous blocks of eight ranks per node");
    config.cross_node = size == 2 * ranks_per_node;
    auto gather = [&](const std::string& data) {
      auto records = exchange(data);
      if (records.size() != static_cast<std::size_t>(size))
        throw std::runtime_error(
            "N3 bootstrap returned an incorrect rank count");
      return records;
    };
    auto local_gather = [&](const std::string& data) {
      auto records = gather(data);
      const auto first = records.begin() + rank - local_rank;
      return std::vector<std::string>(first, first + ranks_per_node);
    };
    // Opt in only on dedicated nodes where the fd-based fallback is needed.
    if (const char* allow = std::getenv("N3_ALLOW_PIDFD");
        allow && std::string(allow) == "1")
      prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    const auto bytes = rail_bytes(config, capacity);
    const auto stride = (bytes + 4095) & ~std::size_t(4095);
    allocations.open(config, local_gather, stride);
    if (config.cross_node)
      network.open(gather, (rank + ranks_per_node) % size, local_rank,
                   q.get_device(), allocations.rdma, stride);
    if (config.cross_node)
      proxy = std::jthread([this, bytes](std::stop_token stop) {
        try {
          network.run_live(stop, allocations.buffers, work_group_count(config),
                           bytes);
        } catch (const std::exception& e) {
          std::cerr << "N3 proxy: " << e.what() << std::endl;
          std::abort();
        }
      });
  }
};

Session::Session(sycl::queue q, int rank, int size, int local,
                 const Exchange& exchange)
    : impl_(std::make_unique<Impl>(q, rank, size, local, exchange)) {}

Session::~Session() {
  if (impl_) {
    // Never free IPC windows under another rank or an in-flight replay.
    std::cerr << "N3 session was not collectively closed" << std::endl;
    std::abort();
  }
}

void Session::submit(const sycl::queue& q, Type type, void* data,
                     std::size_t bytes) {
  if (!impl_ || q != impl_->allocations.queue)
    throw std::invalid_argument(
        "N3 calls must use the live session's bound XPU stream");
  auto& a = impl_->allocations;
  auto launch = [&]<typename T>() {
    auto* p = static_cast<T*>(data);
    (void)allreduce_n3(a.queue, impl_->config, a.buffers, p, p, bytes);
  };
  switch (type) {
    case Type::bf16:
      launch.template operator()<sycl::ext::oneapi::bfloat16>();
      break;
    case Type::fp16:
      launch.template operator()<sycl::half>();
      break;
    case Type::fp32:
      launch.template operator()<float>();
      break;
  }
}

void Session::close(const Barrier& barrier) {
  if (!impl_) return;
  auto& a = impl_->allocations;
  if (a.queue.ext_oneapi_get_state() !=
      sycl::ext::oneapi::experimental::queue_state::executing)
    throw std::runtime_error(
        "destroy the N3 graphs before closing the session");
  a.queue.wait_and_throw();
  std::uint32_t error = 0;
  a.queue.memcpy(&error, a.buffers.error, sizeof(error)).wait_and_throw();
  if (impl_->proxy.joinable()) {
    impl_->proxy.request_stop();
    impl_->proxy.join();
  }
  barrier();
  a.unmap();
  barrier();
  impl_.reset();
  if (error)
    throw std::runtime_error("N3 GPU polling timed out during the session");
}

}  // namespace ar_p2p::n3
  #endif

  #ifdef N3_ALLREDUCE_TEST_MAIN
int run_n3_allreduce_test(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << "n3_allreduce_test [bytes] [bf16|fp16|fp32] [iterations] "
                 "[--graph]\n";
    return 0;
  }
  int threading = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &threading);
  int rank = 0, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (threading < MPI_THREAD_FUNNELED)
      throw std::runtime_error("MPI_THREAD_FUNNELED unavailable");
    const auto bytes = argc > 1 ? std::stoull(argv[1]) : 7168u;
    const std::string type = argc > 2 ? argv[2] : "bf16";
    const int iterations = argc > 3 ? std::stoi(argv[3]) : 8;
    const bool timings = argc > 4 && std::string(argv[4]) == "--graph";
    if (argc > 5 || (argc == 5 && !timings) ||
        (type != "bf16" && type != "fp16" && type != "fp32") ||
        iterations < 1 || iterations > 10000)
      throw std::invalid_argument("invalid arguments; see --help");
    if (ranks != 2 * n3::ranks_per_node)
      throw std::runtime_error("expected 16 MPI ranks");
    MPI_Comm node, rail;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node);
    int local = 0, local_size = 0, rail_rank = 0;
    MPI_Comm_rank(node, &local);
    MPI_Comm_size(node, &local_size);
    if (local_size != n3::ranks_per_node)
      throw std::runtime_error("expected eight ranks per physical node");
    MPI_Comm_split(MPI_COMM_WORLD, local, rank, &rail);
    MPI_Comm_rank(rail, &rail_rank);
    // Permit same-UID peers to import IPC file descriptors if direct ZE import
    // fails.
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    const n3::Config config{static_cast<std::size_t>(bytes), local};
    const auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (gpus.size() != 1 || gpus.front().get_backend() != l0)
      throw std::runtime_error(
          "select one Level Zero GPU per rank (see run_slurm.sh)");
    sycl::queue queue(gpus.front(), sycl::property::queue::in_order{});
    if (type == "bf16")
      test<sycl::ext::oneapi::bfloat16>(queue, config, rank, iterations, node,
                                        rail, 1 - rail_rank, timings);
    if (type == "fp16")
      test<sycl::half>(queue, config, rank, iterations, node, rail,
                       1 - rail_rank, timings);
    if (type == "fp32")
      test<float>(queue, config, rank, iterations, node, rail, 1 - rail_rank,
                  timings);
    if (rank == 0)
      std::cout << "PASS: full exchange " << type << ' ' << bytes << " bytes, "
                << iterations << " iterations\n";
    MPI_Comm_free(&rail);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
  #endif
#endif