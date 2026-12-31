// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Host back end of the FSILS device solver: the runtime that executes the
// function objects of fsils_dev_kernels.h on the CPU.
//
// It is a stand-in for a device, not a fast CPU solver, and imitates one on
// purpose:
//   - Device memory is separate memory. A new block is filled with bytes
//     0xFF: its doubles are NaN and its integers -1, so that whatever is
//     read before it was written shows.
//   - The handle of a block is not its address. Handles start at
//     0x0060000000000000, outside every user address space, so that host
//     code which dereferences a device pointer is stopped by the operating
//     system, as it would be with a GPU. Two blocks never touch: at least
//     one page that belongs to no block lies between them, so the handle
//     just past the end of a block is not the handle of the next, and a
//     request that runs past the end of its block is refused instead of
//     continuing in the next. No handle is handed out twice in a process,
//     by whichever host back end: what one back end made, another refuses.
//   - A launch runs the threads of a grid of blocks, one after the other,
//     through the same for_thread, reduce_thread_sum and reduce_tree_step as
//     the CUDA kernels. With Options::grid_reduce a reduction uses the grid
//     of a device and so adds up in the order of a GPU; without it a
//     reduction has one thread per segment and adds up in the order of
//     FSILS. With Options::reverse the blocks and threads run in descending
//     order, which no result may depend on.
//
// Compile without fused multiply-add: the arithmetic is then the same on
// every machine, and the same as that of the CUDA back end built with
// --fmad=false. The CMake file adds the option for the compilers it knows
// one for (-ffp-contract=off for GCC and Clang) and says so at configure
// time when it knows none.

#include "fsils_dev_backend.h"

#include <cstdlib>
#include <cstring>

namespace fsils_dev {

namespace {

// Handles are handed out from here upward, in steps of whole pages, by one
// counter for all host back ends of the process: no two of them hand out
// the same handle, so a vector of one back end is unknown to another, also
// to one that is made after the first was destroyed. The counter is not
// synchronised (see 'Threads' in fsils_dev.h).
const std::uintptr_t FIRST_HANDLE = 0x0060000000000000ull;
const std::uintptr_t HANDLE_PAGE = 4096;
std::uintptr_t next_handle = FIRST_HANDLE;

//-------------
// HostRuntime
//-------------
//
class HostRuntime
{
  public:
    explicit HostRuntime(const Options& options) : grid_(options.grid_reduce), reverse_(options.reverse)
    {
    }

    const char* name() const
    {
      return "host";
    }

    std::string describe() const
    {
      return std::string("host back end (a CPU standing in for a device), reductions in the order of ")
          + (grid_ ? "a CUDA grid" : "FSILS") + (reverse_ ? ", threads in descending order" : "");
    }

    // The host back end has no device.
    std::string device() const
    {
      return "";
    }

    DevBlock alloc(const size_t bytes, const char* what)
    {
      DevBlock block;
      block.addr = std::malloc(bytes);
      if (block.addr == nullptr) {
        throw std::runtime_error(std::string("[fsils_dev host] ") + what + ": out of memory, " + std::to_string(bytes)
            + " bytes could not be allocated");
      }
      std::memset(block.addr, 0xFF, bytes);
      block.handle = reinterpret_cast<void*>(next_handle);
      next_handle += (bytes / HANDLE_PAGE + 2) * HANDLE_PAGE;
      return block;
    }

    void free(const DevBlock& block, const char*)
    {
      std::free(block.addr);
    }

    void upload(void* dev, const void* host, const size_t bytes, const char*)
    {
      std::memcpy(dev, host, bytes);
    }

    void download(void* host, const void* dev, const size_t bytes, const char*)
    {
      std::memcpy(host, dev, bytes);
    }

    void zero(void* dev, const size_t bytes, const char*)
    {
      std::memset(dev, 0, bytes);
    }

    template <class F>
    void parallel_for(const size_t blocks, const size_t n, const F& f, const char*)
    {
      for (size_t b = 0; b < blocks; b++) {
        const size_t block = reverse_ ? blocks - 1 - b : b;
        for (size_t t = 0; t < BLOCK_THREADS; t++) {
          const size_t thread = reverse_ ? BLOCK_THREADS - 1 - t : t;
          for_thread(f, n, block, BLOCK_THREADS, thread);
        }
      }
    }

    ReduceGrid reduce_grid(const size_t segLen) const
    {
      return grid_ ? device_reduce_grid(segLen) : ReduceGrid{1, 1};
    }

    // The threads of a block one after the other, then the levels of the
    // tree. Within a level a thread reads only sums that no thread of that
    // level writes, so their order does not matter there either.
    template <class F>
    void reduce(const size_t blocks, const ReduceGrid& grid, const F& f, double* partial, const char*)
    {
      double sums[BLOCK_THREADS];
      for (size_t b = 0; b < blocks; b++) {
        const size_t block = reverse_ ? blocks - 1 - b : b;
        for (size_t t = 0; t < grid.threads; t++) {
          const size_t thread = reverse_ ? grid.threads - 1 - t : t;
          sums[thread] = reduce_thread_sum(f, grid.segBlocks, block, grid.threads, thread);
        }
        for (size_t width = grid.threads / 2; width > 0; width /= 2) {
          for (size_t t = 0; t < grid.threads; t++) {
            const size_t thread = reverse_ ? grid.threads - 1 - t : t;
            reduce_tree_step(sums, width, thread);
          }
        }
        partial[block] = sums[0];
      }
    }

    void sync(const char*)
    {
    }

  private:
    bool grid_;
    bool reverse_;
};

};

//-------------------
// make_host_backend
//-------------------
//
Backend* make_host_backend(const Options& options)
{
  return new BackendImpl<HostRuntime>(options);
}

#ifndef FSILS_DEV_HAVE_CUDA

//-------------------
// make_cuda_backend
//-------------------
// The CUDA back end of a build without CUDA.
//
Backend* make_cuda_backend(const Options&)
{
  throw std::runtime_error("[fsils_dev cuda] this program was built without the CUDA back end: configure with "
      "-DSV_USE_CUDA=ON to get it, or use the host back end");
}

//----------------------
// cuda_visible_devices
//----------------------
// The same in a build without CUDA.
//
std::string cuda_visible_devices()
{
  make_cuda_backend(Options());
  return "";
}

#endif

};
