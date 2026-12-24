# Device layer as built on 2026-11-22: report of its author

This is the part of the report that survived, word for word, from the agent that wrote
`fsils_dev.h`, `fsils_dev_kernels.h`, `fsils_dev_backend.h`, `fsils_dev_host.cpp`, `fsils_dev_cuda.cu`
and the first part of `fsils_dev_test.cpp`. "The design" is the design note of that day, which is lost;
"section" numbers refer to it. `<scratch>` stands for the scratch directory of the lost container.
The build it describes no longer exists (see `../README.md`); the text is kept because it says how
the two lost files behaved and what was never verified.


## Deviations from the design, as built

- **What:** The runtime primitive for reductions is smaller than in section 2.1. Design: reduce(nSeg, segLen, f, out_host) chooses the grid, launches, copies the partial sums and adds them. Built: the runtime has reduce_grid(segLen) and reduce(blocks, grid, f, partial), which only launches the kernel into a device buffer it is handed; the partial-sum buffer, its growth, the copy to the host and the addition in block order are in BackendImpl. Likewise parallel_for receives the number of blocks, and zero-length launches, the refusal above the grid limit and the wait after a launch are decided in BackendImpl.
  **Why:** Priority 1 of the task: this moves about 20 statements out of the file only a GPU can execute into code that runs here, and makes the two runtimes share them by construction.
- **What:** There is one registry of device memory, in BackendImpl, used with both runtimes, instead of one kept by each runtime. A runtime's alloc returns a pair (handle, address): equal on CUDA, different in the host runtime. The runtime has no init/shutdown/memory-info functions: start-up is its constructor, release goes through BackendImpl::shutdown() or the destructor, memory information comes from the registry.
  **Why:** Same check, same code, executed on a CPU; the design asked for the same registry and the same check in both.
- **What:** make_cuda_backend() is defined in every build. Without CUDA it throws a text that says how to get one. The design said declared always, defined only in CUDA builds.
  **Why:** Callers need no #ifdef, so there is no code path that exists only in the CUDA build, and 'cuda' in a build without CUDA is a run-time error by itself.
- **What:** The CUDA file is compiled with --fmad=false, the host back end and the test with -ffp-contract=off (set per source file in Code/Source/linear_solver/CMakeLists.txt).
  **Why:** Without fused multiply-add host grid order and GPU do the same IEEE operations in the same order and can be compared to the last bit on the node. Measured: with FMA on x86-64 the host test has 93 failing checks without the flag and none with it; on AArch64 the default build has 35 fused instructions in the host object and its values differ from x86-64 on 1225 of 2461 check lines, the flagged build on none. Cost on a GPU should be nil for these memory-bound kernels, but that is an assumption.
- **What:** The CUDA runtime library is not named in the CMake file (no find_package(CUDAToolkit), no CUDA::cudart). CMake adds the static runtime (-lcudadevrt -lcudart_static) to whatever links the FSILS library.
  **Why:** It works with only enable_language(CUDA), cannot disagree with the nvcc that was found, and leaves no libcudart.so to locate at run time. A shared runtime can be chosen with -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared through SV_ADDITIONAL_CMAKE_ARGS (not tried).
- **What:** The test program target is EXCLUDE_FROM_ALL in both builds; it is built with cmake --build <build>/svMultiPhysics-build --target fsils_dev_test.
  **Why:** The default build produces exactly what it produced before, and a problem in the test program on some machine cannot stop the solver from being built.
- **What:** Additions to the interface sketch: Options::reverse; Backend::vec_len, memory_use, counters, sync, shutdown; vec_create does not zero; operations refuse overlapping input and output vectors, vectors made for another vector length, and handles not offset by whole vectors.
  **Why:** sync() and counters serve the profile mode of section 4; the refusals turn mistakes that would be races or silent garbage on a GPU into messages on a CPU; reverse lets a CPU run show that no result depends on the order of the threads.
- **What:** matrix_set_halo and matrix_set_faces validate their lists and throw: halo nodes distinct, every buffer position used once and by its own node, positions of a node ascending; face scatter nodes distinct. For two faces sharing a node the design wanted the solve to fall back to the CPU path.
  **Why:** The checks are what guarantees that no two threads write the same node. The fall-back is still the solver layer's decision; it has to detect the case before calling, the back end is only the backstop.
- **What:** The reduction grid is fixed as one block per 4096 terms of the longest segment, at least 1 and at most 512 blocks per segment, 256 threads per block, on a one-dimensional grid of nSeg*B blocks (segment = block / B). The design left B to a small pure function and spoke of an nSeg x B grid.
  **Why:** One dimension has the larger limit (2^31-1 blocks). The numbers are a guess that could not be tuned here; they are in one place (fsils_dev_backend.h) and the test repeats them on purpose.
- **What:** The top-level CMake forwards the four CUDA variables only when SV_USE_CUDA is ON and they are non-empty.
  **Why:** An empty value passed down would override what CMake finds by itself.
- **What:** Two things were done outside the repository that the design does not mention: a stand-in for the CUDA runtime with a driver (scratch, <scratch>/gpu/mock) and the installation of g++-aarch64-linux-gnu and qemu-user in the container with apt-get.
  **Why:** To execute the host code of the nvcc-built object and the '--backend cuda' path of the test on a CPU, and to compile and emulate the host back end for AArch64. Neither touches the repository; both change only this container.

## Not done

- Nothing was executed on a GPU. The two kernels of fsils_dev_cuda.cu (17 lines), the real CUDA runtime's behaviour and any timing are untested.
- Nothing was executed on AArch64 hardware. The host back end and the test were cross-compiled with GCC 13.3 and run under qemu-aarch64 with MPI replaced by a stub header; the CUDA file was never compiled for AArch64 (no such nvcc here).
- The solver layer (fsils_dev_solver.*), the dispatch in solve.cpp, lhs.cpp and FsilsLinearAlgebra.cpp: not my part, not touched.
- Tests against FSILS routines and full solves (parts 2 and 3 of the test program), and with them the section 5 items 'face update switched off' and 'wrong halo list' as solve-level negative controls. At my level a halo list that is inconsistent is refused by matrix_set_halo; a list that is consistent but not the one FSILS uses can only show against FSILS.
- No comparison of anything with the FSILS functions: my references are loops written in the test. That the layout passed by lhs.rowPtr.data() is what the kernels expect was shown by yesterday's prototype, not by me.
- No tuning: the reduction grid (4096 terms per block, at most 512 blocks, 256 threads), transfers from pageable memory and the strided access of the reductions are untimed guesses.
- The stand-in CUDA runtime, its driver, the mutation, coverage and comparison scripts are scratch files under <scratch>/gpu; they are not in the repository (the file list of the design has no place for them) and are lost with the container unless someone copies them.
- A reduction grid of 251 x 512 blocks was not executed, only sized on the recording runtime; executed grids were 1 x 512 and 251 x 3 blocks (and 14 x 3 for the faces).
- bench/small was run on one process only; the executables being byte-identical to the reference I did not repeat it on 2 and 4.
- Builds on macOS or Windows, shared-library builds (BUILD_SHARED_LIBS) and a shared CUDA runtime were not tried.
- The device structure is copied once per matrix, so twice for the two equations of one lhs; sharing it was not attempted.
- The test program can die instead of reporting if the back end wrongly accepts a request the test expects to be refused (seen with 2 of the 55 deliberate defects, after the failures were printed).

## Risks on the GPU node

- The two kernels have never run. for_kernel is one call; reduce_kernel is nine statements (shared array of 256 doubles, barrier after the store and after each tree level, thread 0 writes the block's sum). What they call is executed here; the kernels themselves are only compiled (14 instantiations with code).
- Bit equality between the GPU and the host back end in grid order is an expectation: same IEEE operations in the same order with --fmad=false and -ffp-contract=off, division expanded by the GPU with fused instructions (20 DFMA in for_kernel<Div>) that NVIDIA documents as correctly rounded. If the test reports fewer exact comparisons than total on the node, the differences are rounding unless a check also FAILs. One check is strict even on a GPU: 'maxpy has the bits of successive axpy'.
- A build of the CUDA file without --fmad=false (by hand, or if the per-file CMake property is lost) would make that strict check and the exact-comparison count fail without anything being wrong.
- Functions objects are passed to kernels by value. This relies on host and device compiler laying out plain structs of pointers, size_t and double identically, which is the documented behaviour for such types; it was only exercised with the stand-in runtime.
- Error reporting after a failed call relies on the documented 'last error' behaviour of the runtime (cuda_runtime_api.h:1249). The test deliberately asks the device for 2^45 vectors and expects cudaMalloc to fail with out of memory and everything after it to work. If the real runtime behaves differently the test fails right there, in 'more vectors than any memory holds'.
- A fault inside a kernel is reported by a later call under that call's name unless Options::sync is set. Under the multi-process service a fatal fault in one process is reported to every process on that GPU, so the first message need not come from the culprit: debug with one process per GPU and sync.
- 48 processes per GPU: each process creates its own context in the constructor (cudaMemGetInfo). Context memory per process is not allocated by this layer and was not measured; without the multi-process service it is commonly hundreds of MB per process, which for 48 processes can exceed everything this layer allocates (about 10 GiB in the 192-process example). A 49th client per GPU, or a device in exclusive mode, fails in the constructor with device and local rank in the message. 'free at start' in describe() is a snapshot taken while other processes are still allocating.
- Device selection is by blocks of local ranks. It matches the hardware only if consecutive local ranks sit on the same CPU module; with ranks mapped round-robin over sockets every rank still gets a valid device, but not the near one.
- The static CUDA runtime is linked into the executable. If another library in the same process brings its own CUDA runtime (a CUDA-aware MPI built that way, Trilinos, PETSc), there are two runtime instances with separate error state (the header notes this case).
- nvcc and host compiler: nvcc 12.0 needs g++ 12 or older, hence -DCMAKE_CUDA_HOST_COMPILER here. The node's toolkit and GCC may need the same or not; a mismatch stops the configure step with nvcc's message.
- Vector handles and block rows up to 2^31-1 blocks per grid and offsets above 2^32 are computed in 64 bits and were tested with the host-compiled function objects; the device code is compiled from the same text by another compiler.
- A device may hand out two blocks that touch. Then a handle one vector past the end of one block is the start of the next and passes the registry check on the GPU; the host back end never hands out adjacent blocks, so this mistake shows on a CPU but not on the node.
- On AArch64 the FSILS routines themselves are compiled with contraction (the default), the device sources without. Comparisons of the device path with FSILS (parts 2 and 3) can therefore differ in the last bits on the node even in FSILS order; 'bit-identical' holds on x86-64 without FMA only.
- The fake handle range of the host back end (0x0060000000000000 upward) faults on x86-64 and under qemu-aarch64. On AArch64 hardware it relies on bits 53 and 54 being outside every user address space and below the ignored tag byte; if that were wrong the check 'host code that reads through a device handle is stopped by the operating system' fails, nothing else.
- The size tests reserve address space without memory (up to 256 GiB, never written). Where the system refuses such maps they are reported as NOT RUN, not as failures; a strict overcommit policy on the cluster would cause that.
- Speed is unknown: matrix values (6.4 GB for the FSI matrix in the one-process case) are copied from pageable memory before every solve, reductions read each segment in strides of blocks*256 values, and every operation checks its handles in a std::map.
