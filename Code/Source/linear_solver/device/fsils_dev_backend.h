// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Back-end logic of the FSILS device solver, one source for every back end.
//
// BackendImpl<RT> implements the interface of fsils_dev.h on top of a
// 'runtime' RT. A runtime only knows how to
//   - allocate, free, clear and copy device memory,
//   - run a function object for the entries of a range (parallel_for),
//   - run a reduction function object on a grid of blocks (reduce),
//   - wait for the device (sync).
// Everything else is here: sizes and offsets, the registry of device memory
// and the check of every handle against it, the validation of the lists a
// caller sends, the device copies of matrix, halo and face data, the work
// buffers, the choice of the launch grids and the order in which partial
// sums are added. With HostRuntime (fsils_dev_host.cpp) all of it runs on a
// CPU; with CudaRuntime (fsils_dev_cuda.cu) the same statements drive a GPU.
// What only a GPU can execute is therefore the runtime, and nothing in this
// file may depend on which runtime it is compiled for.
//
// A runtime provides (HostRuntime is the reference):
//
//   explicit RT(const Options&);
//   const char* name() const;
//   std::string describe() const;
//   std::string device() const;                                // see Backend::device()
//   DevBlock alloc(size_t bytes, const char* what);            // bytes > 0
//   void free(const DevBlock& block, const char* what);
//   void upload(void* dev, const void* host, size_t bytes, const char* what);
//   void download(void* host, const void* dev, size_t bytes, const char* what);
//   void zero(void* dev, size_t bytes, const char* what);
//   template <class F> void parallel_for(size_t blocks, size_t n, const F& f, const char* what);
//       // for_thread(f, n, block, BLOCK_THREADS, thread) for every thread of every block
//   ReduceGrid reduce_grid(size_t segLen) const;
//   template <class F> void reduce(size_t blocks, const ReduceGrid& grid, const F& f, double* partial, const char* what);
//       // partial[block] = sum over the threads of the block of reduce_thread_sum(...), added with reduce_tree_step
//   void sync(const char* what);
//
// 'what' is the operation of the interface on whose behalf the runtime is
// called; it only serves error messages. Pointers named 'dev' and 'partial'
// are addresses the runtime itself handed out in DevBlock::addr.

#ifndef FSILS_DEV_BACKEND_H
#define FSILS_DEV_BACKEND_H

#include "fsils_dev.h"
#include "fsils_dev_kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fsils_dev {

// A grid has at most this many blocks (the limit of CUDA in one dimension).
enum : size_t { MAX_GRID_BLOCKS = 2147483647 };

// Reductions on a device: a segment gets one block for every
// REDUCE_BLOCK_TERMS terms (16 per thread), at most REDUCE_MAX_SEG_BLOCKS.
// Changing these changes the order of summation, on the device and in the
// host back end alike; the test program repeats the numbers on purpose.
enum : size_t { REDUCE_BLOCK_TERMS = 16 * BLOCK_THREADS, REDUCE_MAX_SEG_BLOCKS = 512 };

//--------------
// refusal_head
//--------------
// How the text of every error of a back end starts:
// "[fsils_dev <back end>] <operation>: ". The size helpers below are free
// functions; a back end hands them its name ('who') so that their refusals
// read like its own. Without a name the back end is left out.
//
inline std::string refusal_head(const char* who, const char* what)
{
  const std::string name(who);
  return "[fsils_dev" + (name.empty() ? name : " " + name) + "] " + what + ": ";
}

//-------------
// checked_mul
//-------------
// a*b in size_t, refused if it does not fit.
//
inline size_t checked_mul(const size_t a, const size_t b, const char* what, const char* who = "")
{
  if (a != 0 && b > SIZE_MAX / a) {
    throw std::runtime_error(refusal_head(who, what) + "the size " + std::to_string(a) + " x " + std::to_string(b)
        + " does not fit into 64 bits");
  }
  return a * b;
}

//---------------
// launch_blocks
//---------------
// Blocks of BLOCK_THREADS threads that cover n entries. More entries than a
// grid can cover are refused: a truncated block count would silently leave
// the end of the range untouched.
//
inline size_t launch_blocks(const size_t n, const char* what, const char* who = "")
{
  const size_t blocks = n / BLOCK_THREADS + (n % BLOCK_THREADS != 0 ? 1 : 0);
  if (blocks > MAX_GRID_BLOCKS) {
    throw std::runtime_error(refusal_head(who, what) + "a launch over " + std::to_string(n) + " entries needs "
        + std::to_string(blocks) + " blocks, a grid has at most " + std::to_string(static_cast<size_t>(MAX_GRID_BLOCKS)));
  }
  return blocks;
}

// Grid of a reduction: blocks per segment and threads per block.
struct ReduceGrid
{
  size_t segBlocks;
  size_t threads;
};

//--------------------
// device_reduce_grid
//--------------------
// The grid a device uses for segments of up to segLen terms. The host back
// end calls the same function when it adds up in device order, so the two
// cannot drift apart.
//
inline ReduceGrid device_reduce_grid(const size_t segLen)
{
  size_t segBlocks = segLen / REDUCE_BLOCK_TERMS + (segLen % REDUCE_BLOCK_TERMS != 0 ? 1 : 0);
  if (segBlocks < 1) {
    segBlocks = 1;
  }
  if (segBlocks > REDUCE_MAX_SEG_BLOCKS) {
    segBlocks = REDUCE_MAX_SEG_BLOCKS;
  }
  return ReduceGrid{segBlocks, BLOCK_THREADS};
}

//---------------
// reduce_blocks
//---------------
// Blocks of a reduction over nSeg segments, refused beyond the grid limit.
//
inline size_t reduce_blocks(const size_t nSeg, const ReduceGrid& grid, const char* what, const char* who = "")
{
  const size_t blocks = checked_mul(nSeg, grid.segBlocks, what, who);
  if (blocks > MAX_GRID_BLOCKS) {
    throw std::runtime_error(refusal_head(who, what) + "a reduction over " + std::to_string(nSeg) + " segments with "
        + std::to_string(grid.segBlocks) + " blocks each needs more blocks than a grid has ("
        + std::to_string(static_cast<size_t>(MAX_GRID_BLOCKS)) + ")");
  }
  return blocks;
}

//------------------
// combine_partials
//------------------
// Last stage of a reduction, on the host: the partial sums of the blocks of
// a segment, added in block order.
//
inline void combine_partials(const double* partial, const size_t nSeg, const size_t segBlocks, double* out)
{
  for (size_t s = 0; s < nSeg; s++) {
    double sum = partial[s * segBlocks];
    for (size_t b = 1; b < segBlocks; b++) {
      sum = sum + partial[s * segBlocks + b];
    }
    out[s] = sum;
  }
}

//---------------
// select_device
//---------------
// The device of this process among ndev visible ones: the one asked for,
// or else the processes of a node in blocks over its devices. With one
// visible device every process uses it.
//
inline int select_device(const Options& o, const int ndev)
{
  const std::string who = " (local rank " + std::to_string(o.local_rank) + " of " + std::to_string(o.local_size) + ")";
  if (ndev < 1) {
    throw std::runtime_error("[fsils_dev cuda] no CUDA device is visible to this process" + who);
  }
  if (o.device_id >= 0) {
    if (o.device_id >= ndev) {
      throw std::runtime_error("[fsils_dev cuda] device " + std::to_string(o.device_id) + " was requested but only "
          + std::to_string(ndev) + " device(s) are visible to this process" + who);
    }
    return o.device_id;
  }
  if (o.device_id != -1) {
    throw std::runtime_error("[fsils_dev cuda] invalid device id " + std::to_string(o.device_id) + who);
  }
  if (o.local_size < 1 || o.local_rank < 0 || o.local_rank >= o.local_size) {
    throw std::runtime_error("[fsils_dev cuda] cannot choose a device: invalid local rank" + who);
  }
  return static_cast<int>(static_cast<long long>(o.local_rank) * ndev / o.local_size);
}

//-------------------
// cuda_init_context
//-------------------
// What the CUDA back end was about when a call failed during start-up;
// the error text begins with it. Before a device is chosen, id is -1.
//
inline std::string cuda_init_context(const int id, const int ndev, const Options& o)
{
  const std::string who = " (local rank " + std::to_string(o.local_rank) + " of " + std::to_string(o.local_size) + ")";
  if (id < 0) {
    return "no CUDA device can be used" + who;
  }
  return "CUDA device " + std::to_string(id) + " of " + std::to_string(ndev) + " cannot be used" + who;
}

//--------------
// format_bytes
//--------------
//
inline std::string format_bytes(const size_t bytes)
{
  const char* unit[] = {"bytes", "KiB", "MiB", "GiB", "TiB"};
  double v = static_cast<double>(bytes);
  int u = 0;
  while (v >= 1024.0 && u < 4) {
    v = v / 1024.0;
    u++;
  }
  char text[64];
  std::snprintf(text, sizeof(text), (u == 0) ? "%.0f %s" : "%.2f %s", v, unit[u]);
  return text;
}

//----------------------
// cuda_device_identity
//----------------------
// What tells one CUDA device from the others of its node: where it sits on
// the PCI bus and its 16-byte identifier, both written as nvidia-smi
// writes them (for example 00000009:01:00.0 and
// 5b0e0a0f-2b3c-4d5e-6f70-8192a3b4c5d6), so that a line of the solver can
// be looked up in the output of that tool. The number a process has for a
// device says less: it counts the devices that process can see.
//
inline std::string cuda_device_identity(const int pciDomain, const int pciBus, const int pciDevice, const unsigned char* uuid)
{
  char text[96];
  std::snprintf(text, sizeof(text), "%08X:%02X:%02X.0 UUID %02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
      static_cast<unsigned>(pciDomain), static_cast<unsigned>(pciBus) & 0xffu, static_cast<unsigned>(pciDevice) & 0xffu,
      uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7], uuid[8], uuid[9], uuid[10], uuid[11],
      uuid[12], uuid[13], uuid[14], uuid[15]);
  return text;
}

//------------------
// cuda_device_line
//------------------
// The device part of Backend::describe() for the CUDA back end.
//
inline std::string cuda_device_line(const int id, const int ndev, const char* model, const int major, const int minor,
    const std::string& identity, const size_t freeBytes, const size_t totalBytes, const Options& o)
{
  return "CUDA device " + std::to_string(id) + " of " + std::to_string(ndev) + " (" + model + ", compute capability "
      + std::to_string(major) + "." + std::to_string(minor) + ", " + identity + "), " + format_bytes(freeBytes) + " of "
      + format_bytes(totalBytes) + " free at start, local rank " + std::to_string(o.local_rank) + " of "
      + std::to_string(o.local_size) + " among the processes of the node that see the same devices ("
      + std::to_string(o.node_size) + " on the node)" + (o.sync ? ", waiting after every launch" : "");
}

//----------------------
// cuda_kernels_context
//----------------------
// What the CUDA back end was about when the first launch failed: the
// device may be one the kernels were not built for, so the text names what
// the device is and what the build was given.
//
inline std::string cuda_kernels_context(const int id, const int ndev, const char* model, const int major, const int minor,
    const char* builtFor, const Options& o)
{
  return cuda_init_context(id, ndev, o) + ": it is a " + model + " of compute capability " + std::to_string(major) + "."
      + std::to_string(minor) + ", and the kernels of this program were built for the compute capabilities " + builtFor
      + " (CMAKE_CUDA_ARCHITECTURES)";
}

//-----------------
// cuda_alloc_note
//-----------------
// What the CUDA back end adds to the error of an allocation the device
// refused: how much was asked of which device, and how much that device
// had free at that moment, for all the processes that use it together,
// if the runtime could still say.
//
inline std::string cuda_alloc_note(const size_t bytes, const int id, const int ndev, const std::string& model,
    const std::string& identity, const bool known, const size_t freeBytes, const size_t totalBytes)
{
  return " (" + format_bytes(bytes) + " were asked of CUDA device " + std::to_string(id) + " of " + std::to_string(ndev) + " ("
      + model + ", " + identity + "), which "
      + (known ? "had " + format_bytes(freeBytes) + " of " + format_bytes(totalBytes) + " free at that moment"
               : std::string("could not say how much it had free")) + ")";
}

// A block of device memory. 'handle' is what callers of the interface see
// and do arithmetic on; 'addr' is what the runtime and the function objects
// use. On a real device they are equal. The host runtime hands out handles
// that are not addresses, so that host code which dereferences a device
// pointer fails on a CPU as it would with a GPU.
struct DevBlock
{
  void* handle = nullptr;
  void* addr = nullptr;
};

enum class MemKind { vectors, matrices, work };

//----------
// Registry
//----------
// The live blocks of device memory of one back end. Every handle that
// enters an operation is looked up here, with the length the operation is
// going to use.
//
class Registry
{
  public:
    struct Entry
    {
      size_t bytes = 0;
      char* addr = nullptr;
      MemKind kind = MemKind::work;
      size_t unit = 0;  // vector blocks: bytes of one vector
    };

    void add(const DevBlock& block, const size_t bytes, const MemKind kind, const size_t unit)
    {
      Entry e;
      e.bytes = bytes;
      e.addr = static_cast<char*>(block.addr);
      e.kind = kind;
      e.unit = unit;
      blocks_[reinterpret_cast<std::uintptr_t>(block.handle)] = e;
    }

    // The block that holds [handle, handle + bytes) entirely, or null.
    const Entry* find(const void* handle, const size_t bytes, std::uintptr_t& start) const
    {
      const std::uintptr_t h = reinterpret_cast<std::uintptr_t>(handle);
      std::map<std::uintptr_t, Entry>::const_iterator it = blocks_.upper_bound(h);
      if (it == blocks_.begin()) {
        return nullptr;
      }
      --it;
      const std::uintptr_t offset = h - it->first;
      if (offset > it->second.bytes || bytes > it->second.bytes - offset) {
        return nullptr;
      }
      start = it->first;
      return &it->second;
    }

    // Take out the block that starts at 'handle'.
    bool remove(const void* handle, DevBlock& block, Entry& entry)
    {
      std::map<std::uintptr_t, Entry>::iterator it = blocks_.find(reinterpret_cast<std::uintptr_t>(handle));
      if (it == blocks_.end()) {
        return false;
      }
      block.handle = reinterpret_cast<void*>(it->first);
      block.addr = it->second.addr;
      entry = it->second;
      blocks_.erase(it);
      return true;
    }

    // Take out any block; false when none is left.
    bool pop(DevBlock& block)
    {
      if (blocks_.empty()) {
        return false;
      }
      Entry entry;
      return remove(reinterpret_cast<void*>(blocks_.begin()->first), block, entry);
    }

    MemoryUse use() const
    {
      MemoryUse m;
      for (std::map<std::uintptr_t, Entry>::const_iterator it = blocks_.begin(); it != blocks_.end(); ++it) {
        if (it->second.kind == MemKind::vectors) {
          m.vectors += it->second.bytes;
        } else if (it->second.kind == MemKind::matrices) {
          m.matrices += it->second.bytes;
        } else {
          m.work += it->second.bytes;
        }
      }
      return m;
    }

    size_t size() const
    {
      return blocks_.size();
    }

  private:
    std::map<std::uintptr_t, Entry> blocks_;
};

// A device array of the back end itself: handle and number of values.
template <class T>
struct DevArray
{
  T* p = nullptr;
  size_t cap = 0;
};

//--------
// Matrix
//--------
// Device copy of one FSILS matrix with its halo lists and coupled faces.
//
class Matrix
{
  public:
    int dof = 0;
    int nNo = 0;
    int mynNo = 0;
    int nnz = 0;
    size_t len = 0;    // values of a vector: dof*nNo
    size_t owned = 0;  // values of the nodes this process owns: dof*mynNo
    bool hasValues = false;
    DevArray<int> rowPtr, colPtr;
    DevArray<double> val;

    // halo, see matrix_set_halo
    size_t nPack = 0;
    size_t nHalo = 0;
    DevArray<int> packNode, haloNode, haloOff, haloPos;
    DevArray<double> haloBuf;

    // coupled faces, see matrix_set_faces
    size_t nFaces = 0;
    size_t ncomp = 0;
    size_t nGather = 0;       // gather entries of all faces
    size_t nScatter = 0;      // scatter entries of all faces
    size_t gatherSegLen = 0;  // gather entries of the longest face
    DevArray<int> gOff, gNode, sNode, sFace;
    DevArray<double> gVal, sVal;
    DevArray<double> fCS;     // coefficients, then sums, of the faces: staging of bc_scatter
};

//-----------------
// structure_error
//-----------------
// Why this is not a matrix structure the kernels can use, or "". The
// kernels index with these numbers without looking, on the device.
//
inline std::string structure_error(const int dof, const int nNo, const int mynNo, const int nnz, const int* rowPtr,
    const int* colPtr)
{
  if (dof != 3 && dof != 4) {
    return "only 3 or 4 unknowns per node are supported, not " + std::to_string(dof);
  }
  if (nNo < 0 || nnz < 0 || mynNo < 0 || mynNo > nNo) {
    return "invalid sizes nNo = " + std::to_string(nNo) + ", mynNo = " + std::to_string(mynNo) + ", nnz = "
        + std::to_string(nnz);
  }
  if ((nNo > 0 && rowPtr == nullptr) || (nnz > 0 && colPtr == nullptr)) {
    return "rowPtr or colPtr is null";
  }
  for (int i = 0; i < nNo; i++) {
    const int first = rowPtr[2 * static_cast<size_t>(i)];
    const int last = rowPtr[2 * static_cast<size_t>(i) + 1];
    // An empty row has last = first - 1.
    if (first < 0 || last >= nnz || last < first - 1) {
      return "row " + std::to_string(i) + " runs from block " + std::to_string(first) + " to " + std::to_string(last)
          + ", outside the " + std::to_string(nnz) + " blocks of the matrix";
    }
  }
  for (int j = 0; j < nnz; j++) {
    if (colPtr[j] < 0 || colPtr[j] >= nNo) {
      return "block " + std::to_string(j) + " has column " + std::to_string(colPtr[j]) + ", outside the "
          + std::to_string(nNo) + " nodes";
    }
  }
  return "";
}

//------------
// halo_error
//------------
// Why these are not halo lists the kernels can use, or "". HaloUnpackAdd
// has one thread per halo node: no node may be listed twice, and every
// position of the buffer must belong to the one node that reads it.
//
inline std::string halo_error(const int nNo, const int nPack, const int* packNode, const int nHalo, const int* haloNode,
    const int* haloOff, const int* haloPos)
{
  if (nPack < 0 || nHalo < 0 || nHalo > nPack || (nPack > 0 && nHalo == 0)) {
    return "invalid sizes nPack = " + std::to_string(nPack) + ", nHalo = " + std::to_string(nHalo);
  }
  if (nPack == 0) {
    return "";
  }
  if (packNode == nullptr || haloNode == nullptr || haloOff == nullptr || haloPos == nullptr) {
    return "a halo list is null";
  }
  for (int p = 0; p < nPack; p++) {
    if (packNode[p] < 0 || packNode[p] >= nNo) {
      return "buffer position " + std::to_string(p) + " is for node " + std::to_string(packNode[p]) + ", outside the "
          + std::to_string(nNo) + " nodes";
    }
  }
  if (haloOff[0] != 0 || haloOff[nHalo] != nPack) {
    return "the positions of the halo nodes run from " + std::to_string(haloOff[0]) + " to "
        + std::to_string(haloOff[nHalo]) + ", not from 0 to " + std::to_string(nPack);
  }
  std::vector<char> nodeSeen(static_cast<size_t>(nNo), 0);
  for (int h = 0; h < nHalo; h++) {
    const int k = haloNode[h];
    if (k < 0 || k >= nNo) {
      return "halo node " + std::to_string(k) + " is outside the " + std::to_string(nNo) + " nodes";
    }
    if (nodeSeen[k]) {
      return "halo node " + std::to_string(k) + " is listed twice";
    }
    nodeSeen[k] = 1;
    const int first = haloOff[h];
    const int last = haloOff[h+1];
    if (first < 0 || last > nPack || last <= first) {
      return "halo node " + std::to_string(k) + " has the positions " + std::to_string(first) + " to "
          + std::to_string(last) + " (exclusive) of " + std::to_string(nPack);
    }
    for (int q = first; q < last; q++) {
      const int p = haloPos[q];
      if (p < 0 || p >= nPack) {
        return "halo node " + std::to_string(k) + " reads buffer position " + std::to_string(p) + " of "
            + std::to_string(nPack);
      }
      if (packNode[p] != k) {
        return "halo node " + std::to_string(k) + " reads buffer position " + std::to_string(p)
            + ", which belongs to node " + std::to_string(packNode[p]);
      }
      if (q > first && haloPos[q-1] >= p) {
        return "the buffer positions of halo node " + std::to_string(k) + " are not ascending";
      }
    }
  }
  return "";
}

//-------------
// faces_error
//-------------
// Why these are not face lists the kernels can use, or "". BcScatter has
// one thread per scatter entry: no node may be updated by two of them.
//
inline std::string faces_error(const int dof, const int nNo, const int nFaces, const int ncomp, const int* gOff,
    const int* gNode, const double* gVal, const int* sOff, const int* sNode, const double* sVal)
{
  if (nFaces < 0) {
    return "invalid number of faces " + std::to_string(nFaces);
  }
  if (nFaces == 0) {
    return "";
  }
  if (ncomp < 1 || ncomp > dof) {
    return std::to_string(ncomp) + " components per face entry with " + std::to_string(dof) + " unknowns per node";
  }
  if (gOff == nullptr || sOff == nullptr) {
    return "a list of face offsets is null";
  }
  const int* offs[2] = {gOff, sOff};
  const int* nodes[2] = {gNode, sNode};
  const double* vals[2] = {gVal, sVal};
  const char* names[2] = {"gather", "scatter"};
  for (int l = 0; l < 2; l++) {
    if (offs[l][0] != 0) {
      return std::string("the ") + names[l] + " entries start at " + std::to_string(offs[l][0]) + ", not at 0";
    }
    for (int f = 0; f < nFaces; f++) {
      if (offs[l][f+1] < offs[l][f]) {
        return std::string("the ") + names[l] + " entries of face " + std::to_string(f) + " end before they start";
      }
    }
    const int nE = offs[l][nFaces];
    if (nE > 0 && (nodes[l] == nullptr || vals[l] == nullptr)) {
      return std::string("a list of ") + names[l] + " entries is null";
    }
    for (int e = 0; e < nE; e++) {
      if (nodes[l][e] < 0 || nodes[l][e] >= nNo) {
        return std::string(names[l]) + " entry " + std::to_string(e) + " is for node " + std::to_string(nodes[l][e])
            + ", outside the " + std::to_string(nNo) + " nodes";
      }
    }
  }
  std::vector<int> target(sNode, sNode + sOff[nFaces]);
  std::sort(target.begin(), target.end());
  const std::vector<int>::const_iterator twice = std::adjacent_find(target.begin(), target.end());
  if (twice != target.end()) {
    return "node " + std::to_string(*twice) + " is updated by two scatter entries";
  }
  return "";
}

//-------------
// BackendImpl
//-------------
//
template <class RT>
class BackendImpl : public Backend
{
  public:
    explicit BackendImpl(const Options& options) : opt_(options), rt_(options)
    {
    }

    ~BackendImpl() override
    {
      try {
        release_all_("the end of the back end");
      } catch (...) {
        // A destructor does not throw; shutdown() is there to see errors.
      }
    }

    const char* name() const override
    {
      return rt_.name();
    }

    std::string device() const override
    {
      return rt_.device();
    }

    std::string describe() const override
    {
      const MemoryUse m = reg_.use();
      return rt_.describe() + "; device memory in use: " + format_bytes(m.vectors) + " vectors, "
          + format_bytes(m.matrices) + " matrices, " + format_bytes(m.work) + " work";
    }

    MemoryUse memory_use() const override
    {
      return reg_.use();
    }

    Counters counters() const override
    {
      return cnt_;
    }

    void sync() override
    {
      const char* what = "sync";
      alive_(what);
      rt_.sync(what);
      cnt_.syncs++;
    }

    void shutdown() override
    {
      release_all_("shutdown");
    }

    //---------------
    // matrix_create
    //---------------
    //
    Matrix* matrix_create(const int dof, const int nNo, const int mynNo, const int nnz, const int* rowPtr,
        const int* colPtr) override
    {
      const char* what = "matrix_create";
      alive_(what);
      const std::string problem = structure_error(dof, nNo, mynNo, nnz, rowPtr, colPtr);
      if (!problem.empty()) {
        fail_(what, problem);
      }
      std::unique_ptr<Matrix> made(new Matrix);
      Matrix* A = made.get();
      A->dof = dof;
      A->nNo = nNo;
      A->mynNo = mynNo;
      A->nnz = nnz;
      A->len = mul_(static_cast<size_t>(dof), static_cast<size_t>(nNo), what);
      A->owned = static_cast<size_t>(dof) * static_cast<size_t>(mynNo);
      try {
        send_(A->rowPtr, rowPtr, 2 * static_cast<size_t>(nNo), what);
        send_(A->colPtr, colPtr, static_cast<size_t>(nnz), what);
        reserve_(A->val, mul_(static_cast<size_t>(dof) * static_cast<size_t>(dof), static_cast<size_t>(nnz), what),
            MemKind::matrices, what);
      } catch (...) {
        release_matrix_(A, what, false);
        throw;
      }
      matrices_.insert(A);
      return made.release();
    }

    //----------------
    // matrix_destroy
    //----------------
    //
    void matrix_destroy(Matrix* A) override
    {
      const char* what = "matrix_destroy";
      alive_(what);
      if (A == nullptr) {
        return;
      }
      mat_(A, what);
      matrices_.erase(A);
      const std::unique_ptr<Matrix> gone(A);
      release_matrix_(A, what, true);
    }

    //-----------------
    // matrix_set_halo
    //-----------------
    //
    void matrix_set_halo(Matrix* A, const int nPack, const int* packNode, const int nHalo, const int* haloNode,
        const int* haloOff, const int* haloPos) override
    {
      const char* what = "matrix_set_halo";
      alive_(what);
      mat_(A, what);
      const std::string problem = halo_error(A->nNo, nPack, packNode, nHalo, haloNode, haloOff, haloPos);
      if (!problem.empty()) {
        fail_(what, problem);
      }
      A->nPack = 0;
      A->nHalo = 0;
      if (nPack == 0) {
        return;
      }
      send_(A->packNode, packNode, static_cast<size_t>(nPack), what);
      send_(A->haloNode, haloNode, static_cast<size_t>(nHalo), what);
      send_(A->haloOff, haloOff, static_cast<size_t>(nHalo) + 1, what);
      send_(A->haloPos, haloPos, static_cast<size_t>(nPack), what);
      reserve_(A->haloBuf, mul_(static_cast<size_t>(A->dof), static_cast<size_t>(nPack), what), MemKind::work, what);
      A->nPack = static_cast<size_t>(nPack);
      A->nHalo = static_cast<size_t>(nHalo);
    }

    //-------------------
    // matrix_set_values
    //-------------------
    //
    void matrix_set_values(Matrix* A, const double* Val) override
    {
      const char* what = "matrix_set_values";
      alive_(what);
      mat_(A, what);
      if (A->nnz > 0 && Val == nullptr) {
        fail_(what, "Val is null");
      }
      // Values that have not arrived are not values, also when they were to
      // replace earlier ones: a copy that fails may have overwritten a part.
      A->hasValues = false;
      upload_(A->val.p, Val, static_cast<size_t>(A->dof) * static_cast<size_t>(A->dof) * static_cast<size_t>(A->nnz), what);
      A->hasValues = true;
    }

    //------------------
    // matrix_set_faces
    //------------------
    //
    void matrix_set_faces(Matrix* A, const int nFaces, const int ncomp, const int* gOff, const int* gNode,
        const double* gVal, const int* sOff, const int* sNode, const double* sVal) override
    {
      const char* what = "matrix_set_faces";
      alive_(what);
      mat_(A, what);
      const std::string problem = faces_error(A->dof, A->nNo, nFaces, ncomp, gOff, gNode, gVal, sOff, sNode, sVal);
      if (!problem.empty()) {
        fail_(what, problem);
      }
      A->nFaces = 0;
      A->ncomp = 0;
      A->nGather = 0;
      A->nScatter = 0;
      A->gatherSegLen = 0;
      if (nFaces == 0) {
        return;
      }
      const size_t nF = static_cast<size_t>(nFaces);
      const size_t nC = static_cast<size_t>(ncomp);
      const size_t nG = static_cast<size_t>(gOff[nFaces]);
      const size_t nS = static_cast<size_t>(sOff[nFaces]);

      // The face of every scatter entry, and the longest gather list.
      std::vector<int> face(nS);
      size_t longest = 0;
      for (int f = 0; f < nFaces; f++) {
        for (int e = sOff[f]; e < sOff[f+1]; e++) {
          face[e] = f;
        }
        longest = std::max(longest, static_cast<size_t>(gOff[f+1] - gOff[f]));
      }

      send_(A->gOff, gOff, nF + 1, what);
      send_(A->gNode, gNode, nG, what);
      send_(A->gVal, gVal, nC * nG, what);
      send_(A->sNode, sNode, nS, what);
      send_(A->sVal, sVal, nC * nS, what);
      send_(A->sFace, face.data(), nS, what);
      reserve_(A->fCS, 2 * nF, MemKind::work, what);
      A->nFaces = nF;
      A->ncomp = nC;
      A->nGather = nG;
      A->nScatter = nS;
      A->gatherSegLen = longest;
    }

    //---------
    // vectors
    //---------
    //
    size_t vec_len(const Matrix* A) const override
    {
      const char* what = "vec_len";
      alive_(what);
      return mat_(A, what)->len;
    }

    double* vec_create(const Matrix* A, const size_t count) override
    {
      const char* what = "vec_create";
      alive_(what);
      mat_(A, what);
      if (count == 0) {
        fail_(what, "no vectors were asked for");
      }
      const size_t values = mul_(count, A->len, what);
      // A process without nodes has vectors without values: its block holds
      // one value that no operation touches.
      return alloc_<double>(values > 0 ? values : 1, MemKind::vectors, A->len * sizeof(double), what);
    }

    void vec_destroy(double* d) override
    {
      const char* what = "vec_destroy";
      alive_(what);
      if (d == nullptr) {
        return;
      }
      std::uintptr_t start = 0;
      const Registry::Entry* e = reg_.find(d, 0, start);
      if (e == nullptr || e->kind != MemKind::vectors || start != reinterpret_cast<std::uintptr_t>(d)) {
        fail_(what, "the handle is not what vec_create returned, or its vectors were destroyed before");
      }
      DevBlock block;
      Registry::Entry entry;
      reg_.remove(d, block, entry);
      rt_.free(block, what);
    }

    void vec_zero(const Matrix* A, double* d) override
    {
      const char* what = "vec_zero";
      alive_(what);
      mat_(A, what);
      double* x = vec_(A, d, 1, what, "d");
      if (A->len == 0) {
        return;
      }
      rt_.zero(x, A->len * sizeof(double), what);
      launched_(what);
    }

    void vec_upload(const Matrix* A, double* d, const double* h) override
    {
      const char* what = "vec_upload";
      alive_(what);
      mat_(A, what);
      double* x = vec_(A, d, 1, what, "d");
      if (A->len == 0) {
        return;
      }
      if (h == nullptr) {
        fail_(what, "the host array is null");
      }
      rt_.upload(x, h, A->len * sizeof(double), what);
      cnt_.uploads++;
    }

    void vec_download(const Matrix* A, double* h, const double* d) override
    {
      const char* what = "vec_download";
      alive_(what);
      mat_(A, what);
      const double* x = vec_(A, d, 1, what, "d");
      if (A->len == 0) {
        return;
      }
      if (h == nullptr) {
        fail_(what, "the host array is null");
      }
      rt_.download(h, x, A->len * sizeof(double), what);
      cnt_.downloads++;
    }

    //------
    // spmv
    //------
    //
    void spmv(const Matrix* A, const double* x, double* y) override
    {
      const char* what = "spmv";
      alive_(what);
      mat_(A, what);
      if (!A->hasValues) {
        fail_(what, "the matrix has no values yet (matrix_set_values)");
      }
      const double* dx = vec_(A, x, 1, what, "x");
      double* dy = vec_(A, y, 1, what, "y");
      disjoint_(x, A->len, y, A->len, what);
      const size_t nNo = static_cast<size_t>(A->nNo);
      const size_t nnz = static_cast<size_t>(A->nnz);
      const size_t dof = static_cast<size_t>(A->dof);
      const int* rp = const_ptr_(A->rowPtr.p, 2 * nNo, what);
      const int* cp = const_ptr_(A->colPtr.p, nnz, what);
      const double* K = const_ptr_(A->val.p, dof * dof * nnz, what);
      if (A->dof == 4) {
        launch_(what, nNo, SpmvBsr4{rp, cp, K, dx, dy});
      } else {
        launch_(what, nNo, SpmvBsr3{rp, cp, K, dx, dy});
      }
    }

    //-----------
    // halo_pack
    //-----------
    //
    void halo_pack(const Matrix* A, const double* x, double* buf_host) override
    {
      const char* what = "halo_pack";
      alive_(what);
      mat_(A, what);
      const double* dx = vec_(A, x, 1, what, "x");
      if (A->nPack == 0) {
        return;
      }
      if (buf_host == nullptr) {
        fail_(what, "the host buffer is null");
      }
      const size_t dof = static_cast<size_t>(A->dof);
      const int* idx = const_ptr_(A->packNode.p, A->nPack, what);
      double* buf = ptr_(A->haloBuf.p, dof * A->nPack, what);
      launch_(what, A->nPack, HaloPack{idx, dx, buf, dof});
      download_(buf_host, const_ptr_(A->haloBuf.p, dof * A->nPack, what), dof * A->nPack, what);
    }

    //-----------------
    // halo_unpack_add
    //-----------------
    //
    void halo_unpack_add(const Matrix* A, const double* buf_host, double* x) override
    {
      const char* what = "halo_unpack_add";
      alive_(what);
      mat_(A, what);
      double* dx = vec_(A, x, 1, what, "x");
      if (A->nPack == 0) {
        return;
      }
      if (buf_host == nullptr) {
        fail_(what, "the host buffer is null");
      }
      const size_t dof = static_cast<size_t>(A->dof);
      upload_(A->haloBuf.p, buf_host, dof * A->nPack, what);
      const int* node = const_ptr_(A->haloNode.p, A->nHalo, what);
      const int* off = const_ptr_(A->haloOff.p, A->nHalo + 1, what);
      const int* pos = const_ptr_(A->haloPos.p, A->nPack, what);
      const double* buf = const_ptr_(A->haloBuf.p, dof * A->nPack, what);
      launch_(what, A->nHalo, HaloUnpackAdd{node, off, pos, buf, dx, dof});
    }

    //-----------
    // bc_gather
    //-----------
    //
    void bc_gather(const Matrix* A, const double* x, double* S_host) override
    {
      const char* what = "bc_gather";
      alive_(what);
      mat_(A, what);
      const double* dx = vec_(A, x, 1, what, "x");
      if (A->nFaces == 0) {
        return;
      }
      if (S_host == nullptr) {
        fail_(what, "the host array of the sums is null");
      }
      const int* off = const_ptr_(A->gOff.p, A->nFaces + 1, what);
      const int* node = const_ptr_(A->gNode.p, A->nGather, what);
      const double* val = const_ptr_(A->gVal.p, A->ncomp * A->nGather, what);
      reduce_(what, A->nFaces, A->gatherSegLen, BcGather{off, node, val, dx, A->ncomp, static_cast<size_t>(A->dof)}, S_host);
    }

    //------------
    // bc_scatter
    //------------
    //
    void bc_scatter(const Matrix* A, const double* coef_host, const double* S_host, double* y) override
    {
      const char* what = "bc_scatter";
      alive_(what);
      mat_(A, what);
      double* dy = vec_(A, y, 1, what, "y");
      if (A->nFaces == 0 || A->nScatter == 0) {
        return;
      }
      if (coef_host == nullptr || S_host == nullptr) {
        fail_(what, "the host array of the coefficients or of the sums is null");
      }
      // Coefficients and sums travel in one copy.
      host_.resize(2 * A->nFaces);
      for (size_t f = 0; f < A->nFaces; f++) {
        host_[f] = coef_host[f];
        host_[A->nFaces + f] = S_host[f];
      }
      upload_(A->fCS.p, host_.data(), 2 * A->nFaces, what);
      const int* face = const_ptr_(A->sFace.p, A->nScatter, what);
      const int* node = const_ptr_(A->sNode.p, A->nScatter, what);
      const double* val = const_ptr_(A->sVal.p, A->ncomp * A->nScatter, what);
      const double* coef = const_ptr_(A->fCS.p, 2 * A->nFaces, what);
      const double* S = coef + A->nFaces;
      launch_(what, A->nScatter, BcScatter{face, node, val, coef, S, dy, A->ncomp, static_cast<size_t>(A->dof)});
    }

    //------------
    // reductions
    //------------
    //
    double dot(const Matrix* A, const double* u, const double* v) override
    {
      const char* what = "dot";
      alive_(what);
      mat_(A, what);
      const double* du = vec_(A, u, 1, what, "u");
      const double* dv = vec_(A, v, 1, what, "v");
      double result = 0.0;
      reduce_(what, 1, A->owned, Dot{du, dv, A->owned}, &result);
      return result;
    }

    void mdot(const Matrix* A, const double* U, const int count, const double* w, double* out_host) override
    {
      const char* what = "mdot";
      alive_(what);
      mat_(A, what);
      if (count < 0) {
        fail_(what, "invalid number of vectors " + std::to_string(count));
      }
      const size_t n = static_cast<size_t>(count);
      const double* dU = vec_(A, U, n, what, "U");
      const double* dw = vec_(A, w, 1, what, "w");
      if (n == 0) {
        return;
      }
      if (out_host == nullptr) {
        fail_(what, "the host array of the results is null");
      }
      reduce_(what, n, A->owned, Mdot{dU, dw, A->len, A->owned}, out_host);
    }

    //--------------
    // element-wise
    //--------------
    //
    void axpy(const Matrix* A, const double a, const double* x, double* y) override
    {
      const char* what = "axpy";
      alive_(what);
      mat_(A, what);
      const double* dx = vec_(A, x, 1, what, "x");
      double* dy = vec_(A, y, 1, what, "y");
      disjoint_(x, A->len, y, A->len, what);
      launch_(what, A->len, Axpy{a, dx, dy});
    }

    void scal(const Matrix* A, const double a, double* x) override
    {
      const char* what = "scal";
      alive_(what);
      mat_(A, what);
      double* dx = vec_(A, x, 1, what, "x");
      launch_(what, A->len, Scal{a, dx});
    }

    void div(const Matrix* A, const double a, double* x) override
    {
      const char* what = "div";
      alive_(what);
      mat_(A, what);
      double* dx = vec_(A, x, 1, what, "x");
      launch_(what, A->len, Div{a, dx});
    }

    void copy(const Matrix* A, const double* x, double* y) override
    {
      const char* what = "copy";
      alive_(what);
      mat_(A, what);
      const double* dx = vec_(A, x, 1, what, "x");
      double* dy = vec_(A, y, 1, what, "y");
      disjoint_(x, A->len, y, A->len, what);
      launch_(what, A->len, Copy{dx, dy});
    }

    void sub_rev(const Matrix* A, const double* r, double* u) override
    {
      const char* what = "sub_rev";
      alive_(what);
      mat_(A, what);
      const double* dr = vec_(A, r, 1, what, "r");
      double* du = vec_(A, u, 1, what, "u");
      disjoint_(r, A->len, u, A->len, what);
      launch_(what, A->len, SubRev{dr, du});
    }

    void maxpy(const Matrix* A, const double* U, const int count, const double* coef_host, double* w) override
    {
      const char* what = "maxpy";
      alive_(what);
      mat_(A, what);
      if (count < 0) {
        fail_(what, "invalid number of vectors " + std::to_string(count));
      }
      const size_t n = static_cast<size_t>(count);
      const double* dU = vec_(A, U, n, what, "U");
      double* dw = vec_(A, w, 1, what, "w");
      disjoint_(U, n * A->len, w, A->len, what);
      if (n == 0 || A->len == 0) {
        return;
      }
      if (coef_host == nullptr) {
        fail_(what, "the host array of the coefficients is null");
      }
      reserve_(coef_, n, MemKind::work, what);
      upload_(coef_.p, coef_host, n, what);
      const double* coef = const_ptr_(coef_.p, n, what);
      launch_(what, A->len, Maxpy{dU, coef, dw, A->len, n});
    }

  private:
    [[noreturn]] void fail_(const char* what, const std::string& text) const
    {
      throw std::runtime_error(refusal_head(rt_.name(), what) + text);
    }

    // a*b in size_t; a refusal names this back end.
    size_t mul_(const size_t a, const size_t b, const char* what) const
    {
      return checked_mul(a, b, what, rt_.name());
    }

    void alive_(const char* what) const
    {
      if (dead_) {
        fail_(what, "the back end has been shut down");
      }
    }

    // A matrix this back end made and has not destroyed.
    const Matrix* mat_(const Matrix* A, const char* what) const
    {
      if (A == nullptr || matrices_.find(const_cast<Matrix*>(A)) == matrices_.end()) {
        fail_(what, "the matrix is null, was destroyed, or belongs to another back end");
      }
      return A;
    }

    // The address behind 'count' values at a handle of the back end's own
    // arrays. Nothing is behind no values.
    template <class T>
    T* ptr_(T* p, const size_t count, const char* what) const
    {
      if (count == 0) {
        return nullptr;
      }
      std::uintptr_t start = 0;
      const Registry::Entry* e = reg_.find(p, mul_(count, sizeof(T), what), start);
      if (p == nullptr || e == nullptr) {
        fail_(what, "internal error: " + std::to_string(count) + " values are read or written outside a device array");
      }
      return reinterpret_cast<T*>(e->addr + (reinterpret_cast<std::uintptr_t>(p) - start));
    }

    template <class T>
    const T* const_ptr_(T* p, const size_t count, const char* what) const
    {
      return ptr_(p, count, what);
    }

    // The address of 'count' vectors of matrix A that start at handle d.
    double* vec_(const Matrix* A, const double* d, const size_t count, const char* what, const char* arg) const
    {
      if (d == nullptr) {
        fail_(what, std::string("vector ") + arg + " is null");
      }
      const size_t bytes = mul_(mul_(count, A->len, what), sizeof(double), what);
      std::uintptr_t start = 0;
      const Registry::Entry* e = reg_.find(d, bytes, start);
      if (e == nullptr) {
        fail_(what, std::string("vector ") + arg + " is not a device vector of this back end, or fewer than "
            + std::to_string(count) + " vector(s) follow the handle");
      }
      if (e->kind != MemKind::vectors || e->unit != A->len * sizeof(double)) {
        fail_(what, std::string("vector ") + arg + " was not made for a matrix with vectors of this length");
      }
      // Vectors without values (a matrix without nodes) have one handle
      // only, that of their block.
      const size_t offset = reinterpret_cast<std::uintptr_t>(d) - start;
      if (e->unit == 0 ? offset != 0 : offset % e->unit != 0) {
        fail_(what, std::string("vector ") + arg + " is not offset by whole vectors");
      }
      return reinterpret_cast<double*>(e->addr + offset);
    }

    // An output vector must not overlap an input vector. Handles of one
    // block are compared; handles of two blocks never overlap.
    void disjoint_(const double* x, const size_t nx, const double* y, const size_t ny, const char* what) const
    {
      const std::uintptr_t x0 = reinterpret_cast<std::uintptr_t>(x);
      const std::uintptr_t y0 = reinterpret_cast<std::uintptr_t>(y);
      const std::uintptr_t x1 = x0 + nx * sizeof(double);
      const std::uintptr_t y1 = y0 + ny * sizeof(double);
      if (x0 < y1 && y0 < x1) {
        fail_(what, "the output vector overlaps an input vector");
      }
    }

    // 'count' values of device memory, registered.
    template <class T>
    T* alloc_(const size_t count, const MemKind kind, const size_t unit, const char* what)
    {
      const size_t bytes = mul_(count, sizeof(T), what);
      const DevBlock block = rt_.alloc(bytes, what);
      reg_.add(block, bytes, kind, unit);
      return static_cast<T*>(block.handle);
    }

    template <class T>
    void free_(const DevArray<T>& a, const char* what)
    {
      if (a.p == nullptr) {
        return;
      }
      DevBlock block;
      Registry::Entry entry;
      if (!reg_.remove(a.p, block, entry)) {
        fail_(what, "internal error: a device array is released twice");
      }
      rt_.free(block, what);
    }

    // Room for n values. A buffer that has to grow is released first; work
    // buffers grow to twice their size at least, so that a Krylov space
    // that widens step by step does not allocate at every step.
    template <class T>
    void reserve_(DevArray<T>& a, const size_t n, const MemKind kind, const char* what)
    {
      if (n <= a.cap) {
        return;
      }
      size_t cap = n;
      if (kind == MemKind::work && a.cap <= SIZE_MAX / 2 && 2 * a.cap > cap) {
        cap = 2 * a.cap;
      }
      if (a.p != nullptr) {
        const DevArray<T> old = a;
        a = DevArray<T>();
        free_(old, what);
      }
      a.p = alloc_<T>(cap, kind, 0, what);
      a.cap = cap;
    }

    // n host values to the device array at handle p.
    template <class T>
    void upload_(T* p, const T* host, const size_t n, const char* what)
    {
      if (n == 0) {
        return;
      }
      rt_.upload(ptr_(p, n, what), host, mul_(n, sizeof(T), what), what);
      cnt_.uploads++;
    }

    // n values from the device address 'dev' to the host.
    template <class T>
    void download_(T* host, const T* dev, const size_t n, const char* what)
    {
      if (n == 0) {
        return;
      }
      rt_.download(host, dev, mul_(n, sizeof(T), what), what);
      cnt_.downloads++;
    }

    // Device copy of n host values that belong to a matrix.
    template <class T>
    void send_(DevArray<T>& a, const T* host, const size_t n, const char* what)
    {
      reserve_(a, n, MemKind::matrices, what);
      upload_(a.p, host, n, what);
    }

    // After every launch: count it and, in the debugging mode, wait for it.
    void launched_(const char* what)
    {
      cnt_.launches++;
      if (opt_.sync) {
        rt_.sync(what);
        cnt_.syncs++;
      }
    }

    // f(t) for every t < n.
    template <class F>
    void launch_(const char* what, const size_t n, const F& f)
    {
      if (n == 0) {
        return;
      }
      const size_t blocks = launch_blocks(n, what, rt_.name());
      rt_.parallel_for(blocks, n, f, what);
      launched_(what);
    }

    // out[s] = sum of the terms of segment s, for nSeg segments of at most
    // segLen terms each. Segments without terms cost no launch.
    template <class F>
    void reduce_(const char* what, const size_t nSeg, const size_t segLen, const F& f, double* out)
    {
      if (segLen == 0) {
        for (size_t s = 0; s < nSeg; s++) {
          out[s] = 0.0;
        }
        return;
      }
      const ReduceGrid grid = rt_.reduce_grid(segLen);
      const size_t blocks = reduce_blocks(nSeg, grid, what, rt_.name());
      reserve_(partial_, blocks, MemKind::work, what);
      double* partial = ptr_(partial_.p, blocks, what);
      rt_.reduce(blocks, grid, f, partial, what);
      launched_(what);
      host_.resize(blocks);
      download_(host_.data(), partial, blocks, what);
      combine_partials(host_.data(), nSeg, grid.segBlocks, out);
    }

    // The device arrays of a matrix. With 'strict' the first failure is
    // thrown after everything was tried.
    void release_matrix_(Matrix* A, const char* what, const bool strict)
    {
      std::string first;
      DevArray<int>* ints[] = {&A->rowPtr, &A->colPtr, &A->packNode, &A->haloNode, &A->haloOff, &A->haloPos, &A->gOff,
          &A->gNode, &A->sNode, &A->sFace};
      DevArray<double>* doubles[] = {&A->val, &A->haloBuf, &A->gVal, &A->sVal, &A->fCS};
      for (DevArray<int>* a : ints) {
        try {
          const DevArray<int> old = *a;
          *a = DevArray<int>();
          free_(old, what);
        } catch (const std::exception& e) {
          if (first.empty()) {
            first = e.what();
          }
        }
      }
      for (DevArray<double>* a : doubles) {
        try {
          const DevArray<double> old = *a;
          *a = DevArray<double>();
          free_(old, what);
        } catch (const std::exception& e) {
          if (first.empty()) {
            first = e.what();
          }
        }
      }
      if (strict && !first.empty()) {
        throw std::runtime_error(first);
      }
    }

    // Everything this back end holds on the device. The back end is dead
    // afterwards, whatever fails; the first failure is thrown at the end.
    void release_all_(const char* what)
    {
      if (dead_) {
        return;
      }
      dead_ = true;
      for (Matrix* A : matrices_) {
        delete A;
      }
      matrices_.clear();
      partial_ = DevArray<double>();
      coef_ = DevArray<double>();
      std::string first;
      DevBlock block;
      while (reg_.pop(block)) {
        try {
          rt_.free(block, what);
        } catch (const std::exception& e) {
          if (first.empty()) {
            first = e.what();
          }
        }
      }
      if (!first.empty()) {
        throw std::runtime_error(first);
      }
    }

    Options opt_;
    RT rt_;
    Registry reg_;
    Counters cnt_;
    std::set<Matrix*> matrices_;
    DevArray<double> partial_;   // partial sums of a reduction, one per block
    DevArray<double> coef_;      // coefficients of maxpy
    std::vector<double> host_;   // host side of small transfers
    bool dead_ = false;
};

};

#endif
