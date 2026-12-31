// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// CUDA back end of the FSILS device solver: the runtime that executes the
// function objects of fsils_dev_kernels.h on an NVIDIA GPU.
//
// This is the only file that nvcc compiles, and the only code of the device
// solver that a machine without a GPU cannot execute. It is kept to the
// primitives a runtime has to provide (see fsils_dev_backend.h): device
// memory, two generic kernels with their launches, and the choice of the
// device. It must not contain anything else. What a launch computes is in
// fsils_dev_kernels.h, and which launch is made with which buffers is in
// BackendImpl; both run on a CPU with the host runtime, which executes the
// same for_thread, reduce_thread_sum and reduce_tree_step as the kernels
// below.
//
// Build with --fmad=false (the CMake file does): without fused
// multiply-add the kernels do the same IEEE operations in the same order as
// the host back end in its grid order, so the two can be compared bit for
// bit on the machine that has the GPU.
//
// One process uses one device, chosen once. The file includes no MPI.

#include "fsils_dev_backend.h"

#include <cuda_runtime.h>

#include <cstring>

namespace fsils_dev {

//------------
// cuda_check
//------------
// Every call into CUDA goes through here: a failure names the operation
// of the interface, the call and the line where it was checked (the line
// of the call itself, except in alloc() and free()). 'hint' is added
// unless the device simply has no memory left, which no earlier launch
// explains; 'note' is added in any case.
//
static void cuda_check(const cudaError_t err, const char* call, const int line, const char* what, const char* hint,
    const char* note = "")
{
  if (err != cudaSuccess) {
    // The runtime also keeps a failed call as its 'last error'. Forget it,
    // or the check after the next launch would report this failure again.
    cudaGetLastError();
    throw std::runtime_error(std::string("[fsils_dev cuda] ") + what + ": " + call + " failed at fsils_dev_cuda.cu:"
        + std::to_string(line) + ": " + cudaGetErrorName(err) + ", " + cudaGetErrorString(err) + note
        + (err == cudaErrorMemoryAllocation ? "" : hint));
  }
}

#define CUDA_OK(call, what) cuda_check((call), #call, __LINE__, (what), hint_)

// The compute capabilities the kernels of this file are built for, as the
// build was given them (the CMake file passes CMAKE_CUDA_ARCHITECTURES).
#ifndef FSILS_DEV_CUDA_ARCHS
#define FSILS_DEV_CUDA_ARCHS "the build did not record"
#endif

//-----------------
// device_identity
//-----------------
// cuda_device_identity() of the device that has these properties.
//
static std::string device_identity(const cudaDeviceProp& prop)
{
  unsigned char uuid[16];
  std::memcpy(uuid, prop.uuid.bytes, sizeof(uuid));
  return cuda_device_identity(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, uuid);
}

//------------
// for_kernel
//------------
// f(t) for every t < n: one thread per entry.
//
template <class F>
__global__ void for_kernel(const size_t n, const F f)
{
  for_thread(f, n, blockIdx.x, blockDim.x, threadIdx.x);
}

//---------------
// reduce_kernel
//---------------
// One partial sum per block. Every thread adds its share of the terms of
// the segment the block belongs to; the block then adds the sums of its
// threads in a tree through shared memory.
//
template <class F>
__global__ void reduce_kernel(const size_t segBlocks, const F f, double* partial)
{
  __shared__ double sums[BLOCK_THREADS];
  sums[threadIdx.x] = reduce_thread_sum(f, segBlocks, blockIdx.x, blockDim.x, threadIdx.x);
  __syncthreads();
  for (size_t width = blockDim.x / 2; width > 0; width /= 2) {
    reduce_tree_step(sums, width, threadIdx.x);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = sums[0];
  }
}

//-------------
// CudaRuntime
//-------------
//
class CudaRuntime
{
  public:
    // Chooses the device and creates the context on it, so that a device
    // that cannot be used fails here and not in the first solve.
    explicit CudaRuntime(const Options& options)
    {
      int ndev = 0;
      CUDA_OK(cudaGetDeviceCount(&ndev), cuda_init_context(-1, 0, options).c_str());
      const int id = select_device(options, ndev);
      const std::string what = cuda_init_context(id, ndev, options);
      CUDA_OK(cudaSetDevice(id), what.c_str());
      // The device the runtime now works on is asked of the runtime: the
      // lines below describe that one.
      int current = -1;
      CUDA_OK(cudaGetDevice(&current), what.c_str());
      if (current != id) {
        throw std::runtime_error("[fsils_dev cuda] " + what + ": after cudaSetDevice(" + std::to_string(id)
            + ") the CUDA runtime works on device " + std::to_string(current));
      }
      cudaDeviceProp prop;
      CUDA_OK(cudaGetDeviceProperties(&prop, current), what.c_str());
      size_t freeBytes = 0, totalBytes = 0;
      CUDA_OK(cudaMemGetInfo(&freeBytes, &totalBytes), what.c_str());
      id_ = current;
      ndev_ = ndev;
      model_ = prop.name;
      device_ = device_identity(prop);
      describe_ = cuda_device_line(current, ndev, prop.name, prop.major, prop.minor, device_, freeBytes, totalBytes, options);
      // One launch over no entries. The kernels of this file are built for
      // the compute capabilities given to the build (CMAKE_CUDA_ARCHITECTURES);
      // if this device can load none of them, that is found here, with the
      // device and the capabilities named, and not at the first launch of a
      // solve.
      const std::string kernels = cuda_kernels_context(current, ndev, prop.name, prop.major, prop.minor, FSILS_DEV_CUDA_ARCHS, options);
      for_kernel<<<1, BLOCK_THREADS>>>(static_cast<size_t>(0), Copy{nullptr, nullptr});
      CUDA_OK(cudaGetLastError(), kernels.c_str());
      CUDA_OK(cudaDeviceSynchronize(), kernels.c_str());
      // A fault inside a kernel surfaces at whatever call comes next, unless the back end waits after every launch.
      hint_ = options.sync ? "" : " (if a kernel faulted earlier, this call only reports it: Options::sync, which"
          " SV_FSILS_DEVICE_SYNC=1 sets, makes the back end wait after every launch and so names the one that failed)";
    }

    const char* name() const
    {
      return "cuda";
    }

    std::string describe() const
    {
      return describe_;
    }

    std::string device() const
    {
      return device_;
    }

    // On a device the handle is the address. A device that refuses says in
    // its error only that it did: how much was asked of which device, and
    // what that device had left for all its processes, is added here.
    DevBlock alloc(const size_t bytes, const char* what)
    {
      DevBlock block;
      const cudaError_t err = cudaMalloc(&block.addr, bytes);
      if (err != cudaSuccess) {
        size_t freeBytes = 0, totalBytes = 0;
        const bool known = (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess);
        const std::string note = cuda_alloc_note(bytes, id_, ndev_, model_, device_, known, freeBytes, totalBytes);
        cuda_check(err, "cudaMalloc(&block.addr, bytes)", __LINE__, what, hint_, note.c_str());
      }
      block.handle = block.addr;
      return block;
    }

    // A kernel launched earlier may still use the block, and cudaFree is
    // not documented to wait for it: wait first. cudaFree is called also
    // when the wait reports an error, and the error of the wait is the one
    // thrown. If cudaFree fails as well (after a fault in a kernel every
    // later call does), the block stays allocated and that second error is
    // not reported.
    void free(const DevBlock& block, const char* what)
    {
      const cudaError_t waited = cudaDeviceSynchronize();
      const cudaError_t freed = cudaFree(block.addr);
      cuda_check(waited, "cudaDeviceSynchronize() before cudaFree(block.addr)", __LINE__, what, hint_);
      cuda_check(freed, "cudaFree(block.addr)", __LINE__, what, hint_);
    }

    void upload(void* dev, const void* host, const size_t bytes, const char* what)
    {
      CUDA_OK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice), what);
    }

    void download(void* host, const void* dev, const size_t bytes, const char* what)
    {
      CUDA_OK(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost), what);
    }

    void zero(void* dev, const size_t bytes, const char* what)
    {
      CUDA_OK(cudaMemset(dev, 0, bytes), what);
    }

    // BackendImpl has made sure that 1 <= blocks <= MAX_GRID_BLOCKS.
    template <class F>
    void parallel_for(const size_t blocks, const size_t n, const F& f, const char* what)
    {
      for_kernel<<<static_cast<unsigned>(blocks), BLOCK_THREADS>>>(n, f);
      CUDA_OK(cudaGetLastError(), what);
    }

    ReduceGrid reduce_grid(const size_t segLen) const
    {
      return device_reduce_grid(segLen);
    }

    template <class F>
    void reduce(const size_t blocks, const ReduceGrid& grid, const F& f, double* partial, const char* what)
    {
      reduce_kernel<<<static_cast<unsigned>(blocks), BLOCK_THREADS>>>(grid.segBlocks, f, partial);
      CUDA_OK(cudaGetLastError(), what);
    }

    void sync(const char* what)
    {
      CUDA_OK(cudaDeviceSynchronize(), what);
    }

  private:
    std::string describe_;
    std::string device_;
    std::string model_;
    int id_ = -1;
    int ndev_ = 0;
    const char* hint_ = "";
};

//-------------------
// make_cuda_backend
//-------------------
//
Backend* make_cuda_backend(const Options& options)
{
  return new BackendImpl<CudaRuntime>(options);
}

//----------------------
// cuda_visible_devices
//----------------------
// The properties of a device are asked without making it the current one.
//
std::string cuda_visible_devices()
{
  const char* const what = "the CUDA devices this process can see cannot be listed";
  int ndev = 0;
  cuda_check(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount(&ndev)", __LINE__, what, "");
  std::string seen;
  for (int id = 0; id < ndev; id++) {
    cudaDeviceProp prop;
    cuda_check(cudaGetDeviceProperties(&prop, id), "cudaGetDeviceProperties(&prop, id)", __LINE__, what, "");
    seen += device_identity(prop) + "\n";
  }
  return seen;
}

};
