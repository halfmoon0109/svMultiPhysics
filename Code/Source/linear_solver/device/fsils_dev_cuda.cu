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

namespace fsils_dev {

//------------
// cuda_check
//------------
// Every call into CUDA goes through here: a failure names the operation
// of the interface, the call and the line where it was checked (the line
// of the call itself, except in free()). 'hint' is added unless the
// device simply has no memory left, which no earlier launch explains.
//
static void cuda_check(const cudaError_t err, const char* call, const int line, const char* what, const char* hint)
{
  if (err != cudaSuccess) {
    // The runtime also keeps a failed call as its 'last error'. Forget it,
    // or the check after the next launch would report this failure again.
    cudaGetLastError();
    throw std::runtime_error(std::string("[fsils_dev cuda] ") + what + ": " + call + " failed at fsils_dev_cuda.cu:"
        + std::to_string(line) + ": " + cudaGetErrorName(err) + ", " + cudaGetErrorString(err)
        + (err == cudaErrorMemoryAllocation ? "" : hint));
  }
}

#define CUDA_OK(call, what) cuda_check((call), #call, __LINE__, (what), hint_)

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
      cudaDeviceProp prop;
      CUDA_OK(cudaGetDeviceProperties(&prop, id), what.c_str());
      size_t freeBytes = 0, totalBytes = 0;
      CUDA_OK(cudaMemGetInfo(&freeBytes, &totalBytes), what.c_str());
      describe_ = cuda_device_line(id, ndev, prop.name, prop.major, prop.minor, freeBytes, totalBytes, options);
      // One launch over no entries. The kernels of this file are built for
      // the compute capabilities given to the build (CMAKE_CUDA_ARCHITECTURES);
      // if this device can load none of them, that is found here, with the
      // device named, and not at the first launch of a solve.
      for_kernel<<<1, BLOCK_THREADS>>>(static_cast<size_t>(0), Copy{nullptr, nullptr});
      CUDA_OK(cudaGetLastError(), what.c_str());
      CUDA_OK(cudaDeviceSynchronize(), what.c_str());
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

    // On a device the handle is the address.
    DevBlock alloc(const size_t bytes, const char* what)
    {
      DevBlock block;
      CUDA_OK(cudaMalloc(&block.addr, bytes), what);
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

};
