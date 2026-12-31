// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Part 2 of the test program of the FSILS device solver, see fsils_dev_test.h.
//
// The solver layer (fsils_dev_solver.h) against the FSILS routines it
// replaces. Small meshes of hexahedra are split among the processes in
// several ways; the matrices, vectors and coupled faces are made through
// the FSILS API with values that depend on global node numbers only, so
// that every process works on the same global problem whatever the split.
//
// run_solver_tests() is a collective routine: every process makes the same
// MPI calls in the same order. Where an error is expected on all processes
// it is caught on each of them; an exception that is not expected ends the
// run in main().
//
// The device solver is meant to make the MPI calls of the routines it
// replaces. To see them, this file defines the MPI functions that FSILS and
// the device solver use and passes every call on to the library by its
// PMPI_ name (the profiling interface of MPI); see 'MPI calls' at the end.

#include "fsils_dev_test.h"

#include "fsils_dev_solver.h"

#include "add_bc_mul.h"
#include "cgrad.h"
#include "commu.h"
#include "dot.h"
#include "fsils_api.hpp"
#include "gmres.h"
#include "lhs.h"
#include "norm.h"
#include "omp_la.h"
#include "precond.h"
#include "spar_mul.h"

#include "mpi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// dup, dup2, close: stdout and stderr of a process are read back;
// socketpair, recv, fcntl, poll: the write calls on stderr are counted
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace fsils_dev_test {

namespace {

using namespace fsi_linear_solver;

//---------
// MpiCall
//---------
// One MPI call of this process, as far as two calls can be compared: what
// was called, with how many values of which type, the operation of a
// reduction, the other process and the tag of a message, the communicator.
//
// What a record holds for the communicator this process made with its last
// MPI_Comm_split_type (in the solver layer: the processes of its node),
// whose handle cannot be known beforehand.
const MPI_Comm node_comm = MPI_COMM_SELF;
MPI_Comm last_split = MPI_COMM_NULL;

struct MpiCall
{
  const char* name = "";
  int count = 0;
  MPI_Datatype type = MPI_DATATYPE_NULL;
  MPI_Op op = MPI_OP_NULL;
  int peer = -1;
  int tag = -1;
  MPI_Comm comm = MPI_COMM_NULL;

  bool operator==(const MpiCall& other) const
  {
    return std::strcmp(name, other.name) == 0 && count == other.count && type == other.type && op == other.op && peer == other.peer
        && tag == other.tag && comm == other.comm;
  }

  std::string text() const
  {
    std::string what;
    const auto add = [&](const std::string& part) { what += (what.empty() ? "" : ", ") + part; };
    if (type != MPI_DATATYPE_NULL) {
      add(std::to_string(count) + ((type == MPI_DOUBLE_PRECISION) ? " MPI_DOUBLE_PRECISION" : (type == MPI_DOUBLE) ? " MPI_DOUBLE"
          : (type == MPI_INTEGER) ? " MPI_INTEGER" : (type == MPI_INT) ? " MPI_INT" : (type == MPI_CHAR) ? " MPI_CHAR" : " of another type"));
    }
    if (op != MPI_OP_NULL) {
      add((op == MPI_SUM) ? "sum" : (op == MPI_MAX) ? "max" : (op == MPI_MIN) ? "min" : "another operation");
    }
    if (peer >= 0) {
      add("process " + std::to_string(peer));
    }
    if (tag >= 0) {
      add("tag " + std::to_string(tag));
    }
    if (comm == node_comm) {
      add("on the communicator of the last MPI_Comm_split_type");
    } else if (comm != MPI_COMM_WORLD && comm != MPI_COMM_NULL) {
      add("not on MPI_COMM_WORLD");
    }
    return std::string(name) + "(" + what + ")";
  }
};

// A call as the test expects it: a reduction of 'count' values, and a call
// that has a communicator at most. (FSILS passes its doubles to MPI as
// MPI_DOUBLE_PRECISION, cm_mod::mpreal.)
MpiCall reduction(const int count, const MPI_Datatype type, const MPI_Op op, const MPI_Comm comm)
{
  MpiCall call;
  call.name = "MPI_Allreduce";
  call.count = count;
  call.type = type;
  call.op = op;
  call.comm = comm;
  return call;
}

MpiCall plain_call(const char* name, const MPI_Comm comm)
{
  MpiCall call;
  call.name = name;
  call.comm = comm;
  return call;
}

// A call that collects 'count' values of every process: on all of them
// (root -1), or on one.
MpiCall gathering(const char* name, const size_t count, const MPI_Datatype type, const int root, const MPI_Comm comm)
{
  MpiCall call;
  call.name = name;
  call.count = static_cast<int>(count);
  call.type = type;
  call.peer = root;
  call.comm = comm;
  return call;
}

typedef std::vector<MpiCall> MpiCalls;

// Where the MPI functions at the end of this file note their calls, if
// anywhere.
MpiCalls* mpi_calls = nullptr;

// What a test wants done when this process makes an MPI call, before the
// call is passed on to the library, if anything.
std::function<void(const MpiCall&)> at_mpi_call;

void note_mpi_call(const char* name, const int count, const MPI_Datatype type, const MPI_Op op, const int peer, const int tag,
    const MPI_Comm comm)
{
  if (mpi_calls != nullptr || at_mpi_call) {
    MpiCall call;
    call.name = name;
    call.count = count;
    call.type = type;
    call.op = op;
    call.peer = peer;
    call.tag = tag;
    call.comm = (comm != MPI_COMM_NULL && comm == last_split) ? node_comm : comm;
    if (at_mpi_call) {
      at_mpi_call(call);
    }
    if (mpi_calls != nullptr) {
      mpi_calls->push_back(call);
    }
  }
}

// The communicator the records name node_comm: from the MPI_Comm_split_type
// that made it until it is freed (a later communicator may get its handle).
void note_split(const MPI_Comm made)
{
  last_split = made;
}

void note_free(const MPI_Comm freed)
{
  if (freed == last_split) {
    last_split = MPI_COMM_NULL;
  }
}

// Notes the MPI calls of this process while it lives.
class MpiRecord
{
  public:
    explicit MpiRecord(MpiCalls& calls) : before_(mpi_calls)
    {
      calls.clear();
      mpi_calls = &calls;
    }

    ~MpiRecord()
    {
      mpi_calls = before_;
    }

    MpiRecord(const MpiRecord&) = delete;
    MpiRecord& operator=(const MpiRecord&) = delete;

  private:
    MpiCalls* before_;
};

// The first place where two lists of calls differ, in words; "" if none.
std::string first_difference(const MpiCalls& expected, const MpiCalls& found)
{
  for (size_t k = 0; k < std::max(expected.size(), found.size()); k++) {
    if (k >= expected.size() || k >= found.size() || !(expected[k] == found[k])) {
      return "call " + std::to_string(k) + " of " + std::to_string(found.size()) + " (expected: " + std::to_string(expected.size()) + "): "
          + ((k < found.size()) ? found[k].text() : "none") + ", expected: " + ((k < expected.size()) ? expected[k].text() : "none");
    }
  }
  return "";
}

// The MPI calls of a device routine against those of the FSILS routine it
// stands for.
bool check_calls(const MpiCalls& expected, const MpiCalls& found, const std::string& name)
{
  const std::string difference = first_difference(expected, found);
  return check(difference.empty(), name, difference);
}

//----------
// scramble
//----------
// The finalizer of splitmix64: turns numbers that are close into numbers
// that have nothing in common.
//
std::uint64_t scramble(std::uint64_t z)
{
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// One more number into a key.
std::uint64_t key(const std::uint64_t k, const std::uint64_t v)
{
  return scramble(k + 0x9E3779B97F4A7C15ull * (v + 1));
}

std::uint64_t key(const std::uint64_t k, const std::uint64_t a, const std::uint64_t b)
{
  return key(key(k, a), b);
}

std::uint64_t key(const std::uint64_t k, const std::uint64_t a, const std::uint64_t b, const std::uint64_t c)
{
  return key(key(key(k, a), b), c);
}

//--------
// dyadic
//--------
// A multiple of 1/1024 in [-1, 1) that depends on the key only. Sums of a
// few of them are exact, so a matrix assembled from such values does not
// depend on how its cells are spread over the processes.
//
double dyadic(const std::uint64_t k)
{
  std::uint64_t state = k;
  return std::floor(random_value(state) * 1024.0) / 1024.0;
}

//------
// Mesh
//------
// A box of nx x ny x nz hexahedral cells, of which some may be missing, and
// the process that holds each cell. A grid node that belongs to a cell is a
// node of the mesh; its global number is not its place in the grid.
//
struct Mesh
{
  std::string name;
  int nx = 0, ny = 0, nz = 0;
  std::vector<int> owner;   // process of every cell, -1: there is no such cell
  int gnNo = 0;             // nodes of the mesh
  std::vector<int> global;  // global number of every grid node, -1: not a node of the mesh

  int cell(const int i, const int j, const int k) const
  {
    return i + nx * (j + ny * k);
  }

  int grid_nodes() const
  {
    return (nx + 1) * (ny + 1) * (nz + 1);
  }

  int grid_node(const int i, const int j, const int k) const
  {
    return i + (nx + 1) * (j + (ny + 1) * k);
  }

  // Place of a grid node in the grid.
  std::array<int, 3> place(const int g) const
  {
    return {g % (nx + 1), (g / (nx + 1)) % (ny + 1), g / ((nx + 1) * (ny + 1))};
  }

  // The grid nodes of a cell.
  std::array<int, 8> cell_nodes(const int c) const
  {
    const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
    return {grid_node(i, j, k), grid_node(i + 1, j, k), grid_node(i, j + 1, k), grid_node(i + 1, j + 1, k),
        grid_node(i, j, k + 1), grid_node(i + 1, j, k + 1), grid_node(i, j + 1, k + 1), grid_node(i + 1, j + 1, k + 1)};
  }

  // Number of processes that hold a grid node.
  int holders(const int g) const
  {
    const std::array<int, 3> at = place(g);
    std::vector<int> found;
    for (int dk = -1; dk <= 0; dk++) {
      for (int dj = -1; dj <= 0; dj++) {
        for (int di = -1; di <= 0; di++) {
          const int i = at[0] + di, j = at[1] + dj, k = at[2] + dk;
          if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz || owner[cell(i, j, k)] < 0) {
            continue;
          }
          if (std::find(found.begin(), found.end(), owner[cell(i, j, k)]) == found.end()) {
            found.push_back(owner[cell(i, j, k)]);
          }
        }
      }
    }
    return static_cast<int>(found.size());
  }
};

//-----------
// make_mesh
//-----------
// owner(i, j, k) is the process of the cell at that place, or -1.
//
template <class F>
Mesh make_mesh(const std::string& name, const int nx, const int ny, const int nz, const F& owner)
{
  Mesh mesh;
  mesh.name = name;
  mesh.nx = nx;
  mesh.ny = ny;
  mesh.nz = nz;
  mesh.owner.resize(static_cast<size_t>(nx * ny * nz));
  std::vector<char> used(static_cast<size_t>(mesh.grid_nodes()), 0);
  for (int k = 0; k < nz; k++) {
    for (int j = 0; j < ny; j++) {
      for (int i = 0; i < nx; i++) {
        const int c = mesh.cell(i, j, k);
        mesh.owner[c] = owner(i, j, k);
        if (mesh.owner[c] >= 0) {
          for (const int g : mesh.cell_nodes(c)) {
            used[g] = 1;
          }
        }
      }
    }
  }
  mesh.gnNo = static_cast<int>(std::count(used.begin(), used.end(), 1));

  // Global numbers that jump through the grid: a step that has no factor
  // in common with the number of nodes visits every number once.
  int step = 7;
  while (std::gcd(step, mesh.gnNo) != 1) {
    step++;
  }
  mesh.global.assign(used.size(), -1);
  int count = 0;
  for (size_t g = 0; g < used.size(); g++) {
    if (used[g]) {
      mesh.global[g] = static_cast<int>((static_cast<long>(count) * step) % mesh.gnNo);
      count++;
    }
  }
  return mesh;
}

//------
// Part
//------
// What this process holds of a mesh, as the caller of FSILS has it: its
// nodes in an order of its own, and the structure of its matrix.
//
struct Part
{
  std::vector<int> grid;                      // grid node of every local node
  std::vector<int> gnode;                     // its global number
  std::vector<int> holders;                   // number of processes that hold it
  std::vector<int> cells;                     // cells of this process
  std::vector<std::array<int, 8>> cellNodes;  // their local nodes
  std::vector<int> rowPtr, colPtr;            // rows one after the other, columns ascending

  int nNo() const
  {
    return static_cast<int>(gnode.size());
  }

  int nnz() const
  {
    return static_cast<int>(colPtr.size());
  }
};

//-----------
// make_part
//-----------
// 'order' changes the order of the local nodes.
//
Part make_part(const Mesh& mesh, const std::uint64_t order = 0)
{
  Part part;
  std::vector<int> local(static_cast<size_t>(mesh.grid_nodes()), -1);
  for (size_t c = 0; c < mesh.owner.size(); c++) {
    if (mesh.owner[c] == rank) {
      part.cells.push_back(static_cast<int>(c));
      for (const int g : mesh.cell_nodes(static_cast<int>(c))) {
        if (local[g] < 0) {
          local[g] = 0;
          part.grid.push_back(g);
        }
      }
    }
  }

  // The local order follows neither the grid nor the global numbers.
  const std::uint64_t k0 = key(0x5EED, static_cast<std::uint64_t>(rank), order);
  std::sort(part.grid.begin(), part.grid.end(), [&](const int a, const int b) {
    const std::uint64_t ka = key(k0, static_cast<std::uint64_t>(a)), kb = key(k0, static_cast<std::uint64_t>(b));
    return ka != kb ? ka < kb : a < b;
  });
  for (size_t a = 0; a < part.grid.size(); a++) {
    local[part.grid[a]] = static_cast<int>(a);
    part.gnode.push_back(mesh.global[part.grid[a]]);
    part.holders.push_back(mesh.holders(part.grid[a]));
  }

  std::vector<std::vector<int>> columns(part.grid.size());
  for (const int c : part.cells) {
    std::array<int, 8> nodes = mesh.cell_nodes(c);
    for (int& n : nodes) {
      n = local[n];
    }
    part.cellNodes.push_back(nodes);
    for (const int a : nodes) {
      columns[a].insert(columns[a].end(), nodes.begin(), nodes.end());
    }
  }
  part.rowPtr.push_back(0);
  for (std::vector<int>& row : columns) {
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
    part.colPtr.insert(part.colPtr.end(), row.begin(), row.end());
    part.rowPtr.push_back(static_cast<int>(part.colPtr.size()));
  }
  return part;
}

// Copies v to 'out', in the memory 'out' has if the size stays.
void fill(Vector<int>& out, const std::vector<int>& v)
{
  if (out.size() != static_cast<int>(v.size())) {
    out.resize(static_cast<int>(v.size()));
  }
  for (size_t i = 0; i < v.size(); i++) {
    out(static_cast<int>(i)) = v[i];
  }
}

Vector<int> to_vector(const std::vector<int>& v)
{
  Vector<int> out;
  fill(out, v);
  return out;
}

//--------
// places
//--------
// The addresses of the lists of an lhs: all that tells an lhs from one
// that was made again with the same sizes, short of reading the lists.
//
std::vector<const int*> places(const FSILS_lhsType& lhs)
{
  std::vector<const int*> where = {lhs.rowPtr.data(), lhs.colPtr.data()};
  for (size_t i = 0; i < lhs.cS.size(); i++) {
    where.push_back(lhs.cS[i].ptr.data());
  }
  return where;
}

//---------
// Problem
//---------
// A mesh, the part of this process, and the FSILS lhs made from it. The lhs
// stays where it is as long as the problem lives: the device solver knows
// an lhs by its address.
//
struct Problem
{
  Mesh mesh;
  Part part;
  FSILS_commuType commu;
  FSILS_lhsType lhs;
  std::vector<int> gOf;  // global number of every node, in the numbering of the lhs

  // What fsils_lhs_create is given. Kept, and filled in place while the
  // sizes stay, so that the memory FSILS takes for an lhs that is made again
  // does not depend on what this test frees in between.
  Vector<int> gNodes, rowPtr, colPtr;

  Problem(const Mesh& m, const int nFaces, const std::uint64_t order = 0) : mesh(m), part(make_part(m, order))
  {
    fsils_commu_create(commu, MPI_COMM_WORLD);
    create(nFaces);
  }

  ~Problem()
  {
    fsils_lhs_free(lhs);
  }

  Problem(const Problem&) = delete;
  Problem& operator=(const Problem&) = delete;

  // Makes the lhs (again, without freeing it first, if it exists).
  void create(const int nFaces)
  {
    fill(gNodes, part.gnode);
    fill(rowPtr, part.rowPtr);
    fill(colPtr, part.colPtr);
    fsils_lhs_create(lhs, commu, mesh.gnNo, part.nNo(), part.nnz(), gNodes, rowPtr, colPtr, nFaces);
    gOf.assign(static_cast<size_t>(part.nNo()), 0);
    for (int a = 0; a < part.nNo(); a++) {
      gOf[lhs.map(a)] = part.gnode[a];
    }
  }

  // Another mesh, or another order of the nodes, in the same lhs.
  void recreate(const Mesh& m, const int nFaces, const std::uint64_t order, const bool freeFirst = true)
  {
    if (freeFirst) {
      fsils_lhs_free(lhs);
    }
    mesh = m;
    part = make_part(m, order);
    create(nFaces);
  }

  // Gives the lhs the structure of 'other', a problem without faces that
  // has the same sizes and another order of its nodes, in the memory the
  // lists of the lhs have. This is what fsils_lhs_create makes of an lhs
  // when the allocator hands the same memory out again, without leaving it
  // to the allocator: neither the address of the lhs, its sizes nor the
  // addresses of its lists show that it is another one. Nobody is told.
  // False, and nothing done, if the sizes differ; false if a list moved.
  bool take_structure(const Problem& other)
  {
    const FSILS_lhsType& from = other.lhs;
    bool same = (lhs.nFaces == 0 && from.nFaces == 0 && lhs.nNo == from.nNo && lhs.mynNo == from.mynNo && lhs.nnz == from.nnz
        && lhs.nReq == from.nReq && lhs.cS.size() == from.cS.size());
    for (size_t i = 0; same && i < lhs.cS.size(); i++) {
      same = (lhs.cS[i].iP == from.cS[i].iP && lhs.cS[i].n == from.cS[i].n && lhs.cS[i].ptr.size() == from.cS[i].ptr.size());
    }
    if (!same) {
      return false;
    }
    const std::vector<const int*> before = places(lhs);
    lhs = from;
    mesh = other.mesh;
    part = other.part;
    gOf = other.gOf;
    return places(lhs) == before;
  }
};

enum class Family { general, spd };

//------------
// cell_value
//------------
// Entry of the matrix of one cell for the unknowns i of node ga and j of
// node gb (global numbers). The matrix of a cell is the Laplacian of its
// eight nodes for every unknown (7 on the diagonal, -1 elsewhere) plus 4
// on the diagonal, plus numbers of size 1/8 that couple all unknowns of
// the cell. Every row is strictly diagonally dominant, by a small margin:
// the solvers converge, but not at once. In the family 'spd' the coupling
// is symmetric, which makes the matrix symmetric positive definite.
//
double cell_value(const Family family, const std::uint64_t seed, const int cell, const int ga, const int gb, const int i,
    const int j, const int dof)
{
  const std::uint64_t u = static_cast<std::uint64_t>(ga) * dof + i, v = static_cast<std::uint64_t>(gb) * dof + j;
  if (u == v) {
    return 11.0;
  }
  const std::uint64_t s = seeded(seed);
  const std::uint64_t k = (family == Family::spd) ? key(s, static_cast<std::uint64_t>(cell), std::min(u, v), std::max(u, v))
      : key(s, static_cast<std::uint64_t>(cell), u, v);
  return ((i == j) ? -1.0 : 0.0) + 0.125 * dyadic(k);
}

//---------------
// matrix_values
//---------------
// The values FSILS gets from this process: the sum over its cells. FSILS
// keeps the place of every block when it renumbers the nodes, so the place
// in the structure of the part is the place in the lhs.
//
Array<double> matrix_values(const Problem& p, const int dof, const Family family, const std::uint64_t seed)
{
  const Part& part = p.part;
  Array<double> Val(dof * dof, part.nnz());
  for (size_t e = 0; e < part.cells.size(); e++) {
    for (const int a : part.cellNodes[e]) {
      for (const int b : part.cellNodes[e]) {
        const int k = static_cast<int>(std::lower_bound(part.colPtr.begin() + part.rowPtr[a],
            part.colPtr.begin() + part.rowPtr[a + 1], b) - part.colPtr.begin());
        for (int i = 0; i < dof; i++) {
          for (int j = 0; j < dof; j++) {
            Val(i * dof + j, k) += cell_value(family, seed, part.cells[e], part.gnode[a], part.gnode[b], i, j, dof);
          }
        }
      }
    }
  }
  return Val;
}

//---------------
// global_vector
//---------------
// A vector in the numbering of the lhs whose values depend on the global
// node number: every process that holds a node has the same values for it.
//
Array<double> global_vector(const Problem& p, const int dof, const std::uint64_t seed, const double scale = 1.0)
{
  Array<double> v(dof, p.lhs.nNo);
  for (int Ac = 0; Ac < p.lhs.nNo; Ac++) {
    for (int i = 0; i < dof; i++) {
      v(i, Ac) = scale * dyadic(key(seeded(seed), static_cast<std::uint64_t>(p.gOf[Ac]), static_cast<std::uint64_t>(i)));
    }
  }
  return v;
}

//--------------
// local_vector
//--------------
// A vector that every process fills with numbers of its own.
//
Array<double> local_vector(const Problem& p, const int dof, const std::uint64_t seed)
{
  Array<double> v(dof, p.lhs.nNo);
  std::uint64_t state = key(seeded(seed), static_cast<std::uint64_t>(rank));
  for (int n = 0; n < v.size(); n++) {
    v.data()[n] = random_value(state);
  }
  return v;
}

//-------------
// make_meshes
//-------------
// The ways the cells are split among the processes of this run.
//
enum { mesh_one = 0, mesh_slabs = 1, mesh_quadrants = 2, mesh_layer_last = 3, mesh_layer_first = 4, mesh_lumps = 5 };

std::vector<Mesh> make_meshes()
{
  const int P = size;
  std::vector<Mesh> meshes;

  // Everything on one process; the others have no nodes at all.
  meshes.push_back(make_mesh("all on one process", 6, 4, 3, [&](int, int, int) { return P > 1 ? 1 : 0; }));

  // Slabs: two halves on two processes, a chain on more.
  meshes.push_back(make_mesh("slabs", 6, 4, 3, [&](const int i, int, int) { return i * std::min(P, 6) / 6; }));

  // Four pieces that meet in one line: its nodes are shared by more than
  // two processes (by two, crosswise, when there are only two).
  meshes.push_back(make_mesh("quadrants", 6, 4, 3, [&](const int i, const int j, int) {
    const int q = (i >= 3 ? 1 : 0) + (j >= 2 ? 2 : 0);
    const int two[4] = {0, 1, 1, 0}, three[4] = {0, 1, 2, 0};
    return P == 1 ? 0 : P == 2 ? two[q] : P == 3 ? three[q] : q;
  }));

  // A layer of the last process inside the others.
  meshes.push_back(make_mesh("layer of the last process", 6, 4, 3, [&](const int i, const int j, int) {
    return (i == 2 || i == 3) ? P - 1 : P == 1 ? 0 : j * (P - 1) / 4;
  }));

  // A layer of process 0 inside the others.
  meshes.push_back(make_mesh("layer of process 0", 6, 4, 3, [&](const int i, const int j, int) {
    return (i == 2 || i == 3 || P == 1) ? 0 : 1 + j * (P - 1) / 4;
  }));

  // Two lumps without a common node.
  meshes.push_back(make_mesh("two lumps", 6, 4, 3, [&](const int i, const int j, int) {
    if (i == 2) {
      return -1;
    }
    const int lump = (i < 2) ? 0 : 1, half = (j < 2) ? 0 : 1;
    return P == 1 ? 0 : P == 2 ? lump : P == 3 ? (lump == 0 ? 0 : 1 + half) : 2 * lump + half;
  }));
  return meshes;
}

//--------
// on_all
//--------
// Is it true on every process? Collective.
//
bool on_all(const bool mine)
{
  int in = mine ? 1 : 0, out = 0;
  MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return out == 1;
}

// Is it true on any process? Collective.
bool on_any(const bool mine)
{
  int in = mine ? 1 : 0, out = 0;
  MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return out == 1;
}

//-------------
// nodes_where
//-------------
// The nodes of this process, in its own numbering, at the places of the
// grid that 'inside' accepts.
//
template <class F>
std::vector<int> nodes_where(const Problem& p, const F& inside)
{
  std::vector<int> nodes;
  for (int a = 0; a < p.part.nNo(); a++) {
    const std::array<int, 3> at = p.mesh.place(p.part.grid[a]);
    if (inside(at[0], at[1], at[2])) {
      nodes.push_back(a);
    }
  }
  return nodes;
}

// Values at those nodes that depend on the global node number.
Array<double> nodal_values(const Problem& p, const std::vector<int>& nodes, const int rows, const std::uint64_t seed)
{
  Array<double> v(rows, static_cast<int>(nodes.size()));
  for (size_t a = 0; a < nodes.size(); a++) {
    for (int i = 0; i < rows; i++) {
      v(i, static_cast<int>(a))
          = dyadic(key(seeded(seed), static_cast<std::uint64_t>(p.part.gnode[nodes[a]]), static_cast<std::uint64_t>(i)));
    }
  }
  return v;
}

//------------
// make_faces
//------------
// The four faces of a problem, made through the FSILS API as a solver
// makes them:
//
//   0  Neumann, the plane i = 0, 'dof0' components
//   1  Neumann, the plane j = 0 between the planes of faces 0 and 2,
//      'dof1' components. Its flow rate derivative is not its pressure load
//      (fsils_bc_update), and entries are appended to it for nodes of the
//      face, for nodes off the face, and for each of them twice
//      (fsils_bc_append_flowrate_derivative).
//   2  Dirichlet, the plane i = nx, first component fixed
//   3  Neumann, the top k = nz, away from the three others
//
// Which process holds how much of a face depends on the mesh: one process
// all of it, several with common nodes, or some none. With 'overlap' face 1
// also takes the corner node (0, 0, 0) of face 0, which exactly one process
// holds.
//
void make_faces(Problem& p, const int dof0, const int dof1, const bool overlap)
{
  const int nx = p.mesh.nx, nz = p.mesh.nz;

  const std::vector<int> f0 = nodes_where(p, [&](const int i, int, int) { return i == 0; });
  fsils_bc_create(p.lhs, 0, BcType::BC_TYPE_Neu, to_vector(f0), nodal_values(p, f0, dof0, 31));

  const std::vector<int> f1 = nodes_where(p, [&](const int i, const int j, const int k) {
    return (j == 0 && i >= 1 && i < nx) || (overlap && i == 0 && j == 0 && k == 0);
  });
  fsils_bc_create(p.lhs, 1, BcType::BC_TYPE_Neu, to_vector(f1), nodal_values(p, f1, dof1, 32));
  fsils_bc_update(p.lhs, 1, nodal_values(p, f1, dof1, 32), nodal_values(p, f1, dof1, 33));
  std::vector<int> extra = nodes_where(p, [&](const int i, const int j, int) { return i == 1 && j <= 1; });
  extra.insert(extra.end(), extra.begin(), extra.end());
  fsils_bc_append_flowrate_derivative(p.lhs, p.lhs.face[1], to_vector(extra), nodal_values(p, extra, dof1, 34));

  // FSILS adds up what the processes that hold a node pass for it: each
  // passes its share of the 1 that leaves a component free.
  const std::vector<int> f2 = nodes_where(p, [&](const int i, int, int) { return i == nx; });
  Array<double> mask(3, static_cast<int>(f2.size()));
  for (size_t a = 0; a < f2.size(); a++) {
    mask(0, static_cast<int>(a)) = 0.0;
    mask(1, static_cast<int>(a)) = 1.0 / p.part.holders[f2[a]];
    mask(2, static_cast<int>(a)) = 1.0 / p.part.holders[f2[a]];
  }
  fsils_bc_create(p.lhs, 2, BcType::BC_TYPE_Dir, to_vector(f2), mask);

  const std::vector<int> f3 = nodes_where(p, [&](const int i, const int j, const int k) {
    return k == nz && i >= 1 && i < nx && j >= 1;
  });
  fsils_bc_create(p.lhs, 3, BcType::BC_TYPE_Neu, to_vector(f3), nodal_values(p, f3, dof0, 35));
}

//-------------
// scale_faces
//-------------
// Fills the scaled vectors of the Neumann faces as the preconditioner of
// FSILS does it, with a scaling of this test in place of the diagonal: the
// tests of the solver layer call the solvers without fsils_solve.
//
void scale_faces(Problem& p, const int dof)
{
  const auto weight = [&](const int Ac, const int i) {
    return 0.75 + 0.25 * dyadic(key(77, static_cast<std::uint64_t>(p.gOf[Ac]), static_cast<std::uint64_t>(i)));
  };
  for (auto& face : p.lhs.face) {
    if (face.bGrp != BcType::BC_TYPE_Neu) {
      continue;
    }
    const int n = std::min(face.dof, dof);
    for (int a = 0; a < face.nNo; a++) {
      for (int i = 0; i < n; i++) {
        face.scaled_unit_pressure_load(i, a) = face.unit_pressure_load(i, a) * weight(face.glob(a), i);
      }
    }
    for (int a = 0; a < face.flowrate_derivative.ncols(); a++) {
      for (int i = 0; i < n; i++) {
        face.scaled_flowrate_derivative(i, a) = face.flowrate_derivative(i, a) * weight(face.flowrate_derivative_node_indices(a), i);
      }
    }
  }
}

typedef std::array<double, 4> Resistances;

// The resistances of the faces that the tests couple. Small enough to leave
// the matrices of this test well conditioned, large enough to change every
// digit of a solution.
const Resistances res_none = {0.0, 0.0, 0.0, 0.0};
const Resistances res_all = {0.03, -0.02, 0.0, 0.025};
const Resistances res_two = {0.03, -0.02, 0.0, 0.0};

//--------
// couple
//--------
// What fsils_solve does with its arguments incL and res: a Neumann face
// with a resistance is coupled.
//
void couple(Problem& p, const Resistances& res)
{
  for (int faIn = 0; faIn < p.lhs.nFaces; faIn++) {
    auto& face = p.lhs.face[faIn];
    face.incFlag = true;
    face.coupledFlag = (face.bGrp == BcType::BC_TYPE_Neu && res[faIn] != 0.0);
    if (face.coupledFlag) {
      face.res = res[faIn];
    }
  }
}

// face.nS is written by the solvers; a value they do not produce shows
// which faces they wrote.
const double nS_mark = -7.0;

void mark_nS(Problem& p)
{
  for (auto& face : p.lhs.face) {
    face.nS = nS_mark;
  }
}

std::vector<double> read_nS(const Problem& p)
{
  std::vector<double> nS;
  for (const auto& face : p.lhs.face) {
    nS.push_back(face.nS);
  }
  return nS;
}

//------------------
// BackendUnderTest
//------------------
// A back end with the options of one run of the tests.
//
struct BackendUnderTest
{
  std::string label;
  bool serialOrder = false;  // reductions add up in the order of FSILS
  std::unique_ptr<fsils_dev::Backend> be;
};

// A CUDA back end is told the place of this process among those of its
// node, as the solver layer tells the one it makes: a process then uses one
// device in the whole program.
//
std::unique_ptr<fsils_dev::Backend> make_backend(const bool grid, const bool reverse)
{
  fsils_dev::Options options;
  options.grid_reduce = grid;
  options.reverse = reverse;
  if (args.backend == "cuda") {
    options.local_rank = local_rank;
    options.local_size = local_size;
    options.node_size = node_size;
    return std::unique_ptr<fsils_dev::Backend>(fsils_dev::make_cuda_backend(options));
  }
  return std::unique_ptr<fsils_dev::Backend>(fsils_dev::make_host_backend(options));
}

// Does FSILS itself, as it was compiled, fuse a*b+c? See fsils_uses_fma().
bool fsils_fused = false;

// The largest relative difference between a device solve and FSILS that a
// check accepted where the bits of FSILS are not expected.
double worst_difference = 0.0;

// How much is solved. What a solve does depends on the number of processes
// through the operations it is made of (the product with its exchange, the
// reductions, the sums of the coupled faces); what it does with their
// results does not. On 1 and 2 processes every solve of the test runs. On
// more, every operation is compared on every mesh, and of the solves a
// short list with few steps: there, a blocking MPI call takes milliseconds
// as soon as the processes share their cores with other programs (9 ms a
// reduction, measured with 4 processes on 4 cores beside 3 busy programs),
// and the complete list makes 50 000 of them.
bool deep = true;

//----------------
// fsils_uses_fma
//----------------
// (1 + 2^-30)^2 = 1 + 2^-29 + 2^-60. The product rounds to 1 + 2^-29, and
// with -(1 + 2^-29) added the result is 0; a fused multiply-add keeps the
// last term. Asked of two FSILS routines, because the device code is
// compiled without fusion and has the bits of FSILS only if FSILS is too.
//
bool fsils_uses_fma()
{
  const double a = 1.0 + std::ldexp(1.0, -30), b = -(1.0 + std::ldexp(1.0, -29));
  Array<double> U(3, 1), V(3, 1);
  U = b;
  V = a;
  omp_la::omp_sum_v(3, 1, a, U, V);
  const bool sum = (U(0, 0) != 0.0);

  FSILS_commuType alone;
  alone.nTasks = 1;
  alone.comm = MPI_COMM_SELF;
  U(0, 0) = b;
  U(1, 0) = a;
  U(2, 0) = 0.0;
  V(0, 0) = 1.0;
  V(1, 0) = a;
  V(2, 0) = 0.0;
  const bool dot = (dot::fsils_dot_v(3, 1, alone, U, V) != 0.0);
  return sum || dot;
}

// Checks of values that an operation computes element by element: the same
// bits as FSILS, unless FSILS fuses.
bool check_elementwise(const Array<double>& got, const Array<double>& expected, const std::string& name)
{
  if (got.nrows() != expected.nrows() || got.ncols() != expected.ncols()) {
    return check(false, name, "the arrays have different shapes");
  }
  if (fsils_fused) {
    return check_close(expected.data(), got.data(), static_cast<size_t>(got.size()), 1.0e-13, name);
  }
  return check_same_bits(expected.data(), got.data(), static_cast<size_t>(got.size()), name);
}

// Checks of a sum of products: the bits of FSILS if the back end adds up in
// its order, else the difference that another order of the terms can make,
// which is a few units of rounding of the sum of their sizes ('scale').
bool check_sum(const double got, const double expected, const double scale, const bool exact, const std::string& name)
{
  if (exact) {
    return check_same_bits(&expected, &got, 1, name);
  }
  const double a[2] = {scale, expected}, d[2] = {scale, got};
  return check_close(a, d, 2, 1.0e-13, name);
}

// Host copy of a device vector.
Array<double> fetch(fsils_dev::System& sys, const int dof, const int nNo, const double* d)
{
  Array<double> h(dof, nNo);
  sys.download(h, d);
  return h;
}

std::string text_of(const double v)
{
  char text[40];
  std::snprintf(text, sizeof(text), "%.17g", v);
  return text;
}

//-----------------
// test_face_lists
//-----------------
// flatten_faces() against the faces of the lhs: the lists of the two loops
// of add_bc_mul, face after face.
//
void test_face_lists(const Problem& p, const int dof, const fsils_dev::FaceLists& faces, const std::string& where)
{
  const FSILS_lhsType& lhs = p.lhs;
  std::string wrong;
  bool anyCoupled = false;
  int ncomp = 0;
  if (faces.count() != lhs.nFaces || faces.gOff.size() != static_cast<size_t>(lhs.nFaces) + 1
      || faces.sOff.size() != static_cast<size_t>(lhs.nFaces) + 1) {
    wrong = "the number of faces";
  }
  for (int faIn = 0; faIn < lhs.nFaces && wrong.empty(); faIn++) {
    const auto& face = lhs.face[faIn];
    const std::string f = "face " + std::to_string(faIn) + ": ";
    const int nG = faces.gOff[faIn + 1] - faces.gOff[faIn], nS = faces.sOff[faIn + 1] - faces.sOff[faIn];
    if (!face.coupledFlag) {
      if (nG != 0 || nS != 0 || faces.coef[faIn] != 0.0) {
        wrong = f + "a face that is not coupled has entries or a coefficient";
      }
      continue;
    }
    anyCoupled = true;
    ncomp = std::min(face.dof, dof);
    if (faces.coef[faIn] != face.res) {
      wrong = f + "the coefficient is not face.res";
    } else if (nG != face.flowrate_derivative_node_indices.size() || nS != face.nNo) {
      wrong = f + "the numbers of entries are " + std::to_string(nG) + " and " + std::to_string(nS);
    } else if (faces.ncomp != ncomp) {
      wrong = f + "ncomp is " + std::to_string(faces.ncomp);
    }
    for (int a = 0; a < nG && wrong.empty(); a++) {
      const int e = faces.gOff[faIn] + a;
      if (faces.gNode[e] != face.flowrate_derivative_node_indices(a)) {
        wrong = f + "a node of the gather list";
      }
      for (int i = 0; i < ncomp && wrong.empty(); i++) {
        if (faces.gVal[static_cast<size_t>(ncomp) * e + i] != face.scaled_flowrate_derivative(i, a)) {
          wrong = f + "a value of the gather list";
        }
      }
    }
    for (int a = 0; a < nS && wrong.empty(); a++) {
      const int e = faces.sOff[faIn] + a;
      if (faces.sNode[e] != face.glob(a)) {
        wrong = f + "a node of the scatter list";
      }
      for (int i = 0; i < ncomp && wrong.empty(); i++) {
        if (faces.sVal[static_cast<size_t>(ncomp) * e + i] != face.scaled_unit_pressure_load(i, a)) {
          wrong = f + "a value of the scatter list";
        }
      }
    }
  }
  if (wrong.empty() && faces.coupled != anyCoupled) {
    wrong = "FaceLists::coupled";
  }
  check(wrong.empty(), where + "flatten_faces gives the lists of the two loops of add_bc_mul, face after face", wrong);
}

// The vector with every value divided by 3. The values of global_vector
// and local_vector are multiples of 1/1024, whose sums and products are
// exact in any order; thirds of them round, so that the order in which a
// sum is made shows in its bits.
Array<double> uneven(Array<double> v)
{
  for (int a = 0; a < v.ncols(); a++) {
    for (int i = 0; i < v.nrows(); i++) {
      v(i, a) = v(i, a) / 3.0;
    }
  }
  return v;
}

//-----------------
// test_operations
//-----------------
// Every operation of a System against the FSILS routine it stands for.
//
void test_operations(Problem& p, const int dof, BackendUnderTest& b)
{
  const std::string where = "[" + p.mesh.name + ", dof " + std::to_string(dof) + ", " + b.label + "] ";
  FSILS_lhsType& lhs = p.lhs;
  const int nNo = lhs.nNo, mynNo = lhs.mynNo;
  const bool exact = b.serialOrder && !fsils_fused;
  const bool exchanges = (lhs.commu.nTasks != 1 && lhs.cS.size() != 0 && lhs.nReq > 0);

  fsils_dev::Profile profile;
  fsils_dev::System sys(*b.be, lhs, dof, profile);
  check(sys.len() == static_cast<size_t>(dof) * static_cast<size_t>(nNo), where + "System::len is dof times the nodes of the lhs");
  check(sys.matches(lhs), where + "System::matches the lhs it was made from");
  {
    const FSILS_lhsType copy = lhs;
    check(lhs.nnz == 0 || !sys.matches(copy), where + "System::matches no other lhs, even one with the same contents");
  }

  // A number that is no longer that of the copy, one at a time. (The lhs
  // is put back at once: nothing else reads it in between.)
  {
    std::string missed;
    const auto changed = [&](const std::string& what) {
      if (sys.matches(lhs)) {
        missed += what + " ";
      }
    };
    lhs.nnz++;
    changed("nnz");
    lhs.nnz--;
    lhs.nNo++;
    changed("nNo");
    lhs.nNo--;
    lhs.mynNo++;
    changed("mynNo");
    lhs.mynNo--;
    lhs.commu.nTasks++;
    changed("commu.nTasks");
    lhs.commu.nTasks--;
    const MPI_Comm comm = lhs.commu.comm;
    lhs.commu.comm = (comm == MPI_COMM_SELF) ? MPI_COMM_WORLD : MPI_COMM_SELF;
    changed("commu.comm");
    lhs.commu.comm = comm;
    if (exchanges) {
      lhs.cS[0].n++;
      changed("cS[0].n");
      lhs.cS[0].n--;
      lhs.cS[0].iP++;
      changed("cS[0].iP");
      lhs.cS[0].iP--;
      lhs.nReq--;
      changed("nReq");
      lhs.nReq++;
    }
    check(missed.empty() && sys.matches(lhs), where + "System::matches is false while a size of the lhs, its communicator or the size or "
        "neighbour of an exchange list is another one, and true again afterwards", "not noticed: " + missed);
  }

  // The lists at other addresses with the contents they had, everything
  // else as it was. A copy of the lhs has all its lists elsewhere, and a
  // std::vector hands its elements over without copying them: the
  // exchange lists of the copy change places with those of the lhs.
  if (exchanges) {
    FSILS_lhsType other = lhs;
    other.cS.swap(lhs.cS);
    const bool listsElsewhere = !sys.matches(lhs);
    const bool pointersElsewhere = !sys.matches(other);
    other.cS.swap(lhs.cS);
    check(listsElsewhere, where + "System::matches is false when the exchange lists of the lhs are at other addresses and nothing else changed");
    check(pointersElsewhere, where + "System::matches is false when rowPtr and colPtr are at other addresses and the exchange lists where they were");
    check(sys.matches(lhs), where + "System::matches the lhs again when its exchange lists are back");
  }

  const Array<double> Val = matrix_values(p, dof, Family::general, 11);
  sys.set_values(Val);
  const size_t len = sys.len();
  double* w = sys.work(8);
  check(sys.work(8) == w && sys.work(3) == w, where + "System::work keeps its vectors while no more are asked for");
  long expected[fsils_dev::Profile::nClasses] = {0, 0, 0, 0, 0, 0};
  expected[fsils_dev::Profile::transfers]++;

  // mul. Here and below the MPI calls of an operation are noted as well:
  // those of the FSILS routine are the ones it has to make.
  const Array<double> X = uneven(global_vector(p, dof, 21));
  Array<double> KX(dof, nNo);
  MpiCalls callsRef, callsDev;
  {
    const MpiRecord record(callsRef);
    spar_mul::fsils_spar_mul_vv(lhs, lhs.rowPtr, lhs.colPtr, dof, Val, X, KX);
  }
  sys.upload(w, X);
  {
    const MpiRecord record(callsDev);
    sys.mul(w, w + len);
  }
  const Array<double> devKX = fetch(sys, dof, nNo, w + len);
  check_elementwise(devKX, KX, where + "System::mul gives what fsils_spar_mul_vv gives");
  check_calls(callsRef, callsDev, where + "System::mul makes the MPI calls of fsils_spar_mul_vv");

  // Control: the calls are noted at all. An exchange is a receive, a send
  // and two waits for every neighbour.
  check(callsRef.size() == (exchanges ? 4 * static_cast<size_t>(lhs.nReq) : 0), where + "control: the MPI calls of fsils_spar_mul_vv are "
      "noted, four for every exchange list of the lhs", std::to_string(callsRef.size()) + " calls, " + std::to_string(lhs.nReq) + " lists");
  expected[fsils_dev::Profile::transfers] += 2;
  expected[fsils_dev::Profile::product]++;
  expected[fsils_dev::Profile::halo] += exchanges ? 1 : 0;

  // commu
  Array<double> C = uneven(local_vector(p, dof, 22));
  sys.upload(w, C);
  {
    const MpiRecord record(callsDev);
    sys.commu(w);
  }
  {
    const MpiRecord record(callsRef);
    fsils_commuv(lhs, dof, C);
  }
  check_elementwise(fetch(sys, dof, nNo, w), C, where + "System::commu gives what fsils_commuv gives");
  check_calls(callsRef, callsDev, where + "System::commu makes the MPI calls of fsils_commuv");
  expected[fsils_dev::Profile::transfers] += 2;
  expected[fsils_dev::Profile::halo] += exchanges ? 1 : 0;

  // dot and norm. The sizes of the terms of a sum are bounded by the norms.
  const Array<double> U = uneven(local_vector(p, dof, 23)), V = uneven(local_vector(p, dof, 24));
  sys.upload(w, U);
  sys.upload(w + len, V);
  double dotDev = 0.0, dotRef = 0.0, normDev = 0.0, normRef = 0.0;
  {
    const MpiRecord record(callsDev);
    dotDev = sys.dot(w, w + len);
    normDev = sys.norm(w);
  }
  {
    const MpiRecord record(callsRef);
    dotRef = dot::fsils_dot_v(dof, mynNo, lhs.commu, U, V);
    normRef = norm::fsi_ls_normv(dof, mynNo, lhs.commu, U);
  }
  const double normV = norm::fsi_ls_normv(dof, mynNo, lhs.commu, V);
  check_sum(dotDev, dotRef, normRef * normV, exact, where + "System::dot gives what fsils_dot_v gives");
  check_sum(normDev, normRef, normRef, exact, where + "System::norm gives what fsi_ls_normv gives");
  check_calls(callsRef, callsDev, where + "System::dot and System::norm make the MPI calls of fsils_dot_v and fsi_ls_normv");
  expected[fsils_dev::Profile::transfers] += 2;
  expected[fsils_dev::Profile::reductions] += 2;

  // mdot: the dot products of four vectors with a fifth
  std::vector<Array<double>> Uj;
  for (int j = 0; j < 4; j++) {
    Uj.push_back(uneven(local_vector(p, dof, 30 + static_cast<std::uint64_t>(j))));
    sys.upload(w + (2 + j) * len, Uj[j]);
  }
  double mdotDev[4] = {0.0, 0.0, 0.0, 0.0};
  {
    const MpiRecord record(callsDev);
    sys.mdot(w + 2 * len, 4, w + len, mdotDev);
  }
  callsRef.clear();
  if (lhs.commu.nTasks > 1) {
    callsRef.push_back(reduction(4, MPI_DOUBLE_PRECISION, MPI_SUM, lhs.commu.comm));
  }
  check_calls(callsRef, callsDev, where + "System::mdot adds up its 4 products over the processes in one MPI_Allreduce, as its comment says");
  for (int j = 0; j < 4; j++) {
    const double ref = dot::fsils_dot_v(dof, mynNo, lhs.commu, Uj[j], V);
    const double scale = norm::fsi_ls_normv(dof, mynNo, lhs.commu, Uj[j]) * normV;
    check_sum(mdotDev[j], ref, scale, exact, where + "System::mdot, vector " + std::to_string(j) + ", gives what fsils_dot_v gives");
  }
  expected[fsils_dev::Profile::transfers] += 4;
  expected[fsils_dev::Profile::reductions]++;

  // The element-wise operations, one after the other on the same vector.
  // They and the transfers are the business of one process.
  Array<double> Y = V;
  const double a = 0.6180339887498949;
  MpiCalls callsLocal;
  std::unique_ptr<MpiRecord> local(new MpiRecord(callsLocal));
  sys.axpy(a, w, w + len);
  omp_la::omp_sum_v(dof, nNo, a, Y, U);
  check_elementwise(fetch(sys, dof, nNo, w + len), Y, where + "System::axpy is y = y + a x of omp_sum_v");
  sys.scal(-1.0 / 3.0, w + len);
  omp_la::omp_mul_v(dof, nNo, -1.0 / 3.0, Y);
  check_elementwise(fetch(sys, dof, nNo, w + len), Y, where + "System::scal is x = a x of omp_mul_v");
  sys.div(1.7, w + len);
  Y = Y / 1.7;
  check_elementwise(fetch(sys, dof, nNo, w + len), Y, where + "System::div is x = x / a");
  sys.sub_rev(w, w + len);
  Y = U - Y;
  check_elementwise(fetch(sys, dof, nNo, w + len), Y, where + "System::sub_rev is u = r - u");
  const double coef[4] = {0.5, -1.25, 1.0 / 7.0, 3.0};
  sys.maxpy(w + 2 * len, 4, coef, w + len);
  for (int j = 0; j < 4; j++) {
    omp_la::omp_sum_v(dof, nNo, coef[j], Y, Uj[j]);
  }
  check_elementwise(fetch(sys, dof, nNo, w + len), Y, where + "System::maxpy is the sequence of updates y = y + c_j U_j of omp_sum_v");
  sys.copy(w + len, w + 7 * len);
  check_elementwise(fetch(sys, dof, nNo, w + 7 * len), Y, where + "System::copy copies");
  sys.zero(w + 7 * len);
  check_elementwise(fetch(sys, dof, nNo, w + 7 * len), Array<double>(dof, nNo), where + "System::zero sets a vector to 0");
  check_elementwise(fetch(sys, dof, nNo, w), U, where + "System::download gives back what System::upload sent");
  local.reset();
  check_calls(MpiCalls(), callsLocal, where + "the element-wise operations and the transfers of a System make no MPI call");
  expected[fsils_dev::Profile::updates] += 7;
  expected[fsils_dev::Profile::transfers] += 8;

  // Coupled faces. Faces 0, 1 and 3 are coupled; then none is.
  couple(p, res_all);
  scale_faces(p, dof);
  fsils_dev::FaceLists faces;
  const int problem = fsils_dev::flatten_faces(lhs, dof, faces);
  check(problem == 0, where + "flatten_faces accepts faces without a common node", fsils_dev::face_problem_text(problem));
  test_face_lists(p, dof, faces, where);
  size_t withoutFaces = 0;
  if (on_all(problem == 0)) {
    sys.set_faces(faces);
    const Array<double> Y0 = uneven(global_vector(p, dof, 25));
    Array<double> YB = Y0;
    {
      const MpiRecord record(callsRef);
      add_bc_mul::add_bc_mul(lhs, BcopType::BCOP_TYPE_ADD, X, YB);
    }
    sys.upload(w, X);
    sys.upload(w + len, Y0);
    {
      const MpiRecord record(callsDev);
      sys.add_bc(w, w + len);
    }
    const Array<double> devYB = fetch(sys, dof, nNo, w + len);
    check_calls(callsRef, callsDev, where + "System::add_bc makes the MPI calls of add_bc_mul");
    if (exact) {
      check_same_bits(YB.data(), devYB.data(), static_cast<size_t>(YB.size()), where + "System::add_bc gives what add_bc_mul gives");
    } else {
      check_close(YB.data(), devYB.data(), static_cast<size_t>(YB.size()), 1.0e-12, where + "System::add_bc gives what add_bc_mul gives up to rounding");
    }
    withoutFaces = bit_differences(YB.data(), Y0.data(), static_cast<size_t>(YB.size()));
    expected[fsils_dev::Profile::transfers] += 4;
    expected[fsils_dev::Profile::faces]++;
  }

  // Control: the faces must matter in the comparison above. (They change
  // the vector on the processes that hold nodes of a coupled face.)
  check(on_any(withoutFaces > 0), where + "control: a comparison with add_bc_mul that leaves the coupled faces out differs");

  // With no face coupled the lists are empty and add_bc() leaves the
  // vector as it is, as add_bc_mul does.
  couple(p, res_none);
  const int problemNone = fsils_dev::flatten_faces(lhs, dof, faces);
  check(problemNone == 0 && !faces.coupled && faces.count() == lhs.nFaces && faces.gNode.empty() && faces.sNode.empty(),
      where + "flatten_faces of faces none of which is coupled: no entries, every face in its place");
  sys.set_faces(faces);
  const Array<double> before = fetch(sys, dof, nNo, w + len);
  {
    const MpiRecord record(callsDev);
    sys.add_bc(w, w + len);
  }
  {
    Array<double> unchanged = before;
    const MpiRecord record(callsRef);
    add_bc_mul::add_bc_mul(lhs, BcopType::BCOP_TYPE_ADD, X, unchanged);
  }
  const Array<double> after = fetch(sys, dof, nNo, w + len);
  check_same_bits(before.data(), after.data(), static_cast<size_t>(after.size()),
      where + "System::add_bc leaves the vector as it is when no face is coupled, as add_bc_mul");
  check_calls(callsRef, callsDev, where + "System::add_bc makes the MPI calls of add_bc_mul when no face is coupled (none)");
  expected[fsils_dev::Profile::transfers] += 3;

  bool counted = true;
  std::string counts;
  for (int c = 0; c < fsils_dev::Profile::nClasses; c++) {
    counted = counted && (profile.calls[c] == expected[c]) && (profile.seconds[c] == 0.0);
    counts += std::to_string(profile.calls[c]) + "/" + std::to_string(expected[c]) + " ";
  }
  check(counted, where + "the profile counts every operation in its class (found/expected: products, halo exchanges, faces, "
      "reductions, updates, transfers) and measures no time unless asked", counts);

  // More work vectors than the System has: it replaces them, and the last
  // of the new ones is there.
  {
    std::string problem;
    try {
      w = sys.work(11);
      sys.upload(w + 10 * len, X);
      const Array<double> back = fetch(sys, dof, nNo, w + 10 * len);
      if (bit_differences(back.data(), X.data(), static_cast<size_t>(X.size())) != 0) {
        problem = "the last vector does not hold what was put there";
      }
    } catch (const std::exception& e) {
      problem = e.what();
    }
    check(problem.empty(), where + "System::work gives more vectors when more are asked for: the last of 11 can be written and read", problem);
    w = sys.work(11);
  }

  // What the System refuses.
  if (lhs.nnz > 0) {
    check_throws([&] { sys.set_values(Array<double>(dof * dof, lhs.nnz + 1)); }, "[fsils_dev] the matrix values are|expected",
        where + "System::set_values refuses values of another shape");
    check_throws([&] { sys.upload(w, Array<double>(dof + 1, nNo)); }, "[fsils_dev] a vector of|was passed for a system of",
        where + "System::upload refuses a vector of another shape");
  }
  if (exchanges && lhs.cS[0].n > 0) {
    FSILS_lhsType broken = lhs;
    broken.cS[0].ptr(0) = lhs.nNo;
    fsils_dev::Profile unused;
    check_throws([&] { fsils_dev::System bad(*b.be, broken, dof, unused); },
        "[fsils_dev] the communication lists of the lhs name node " + std::to_string(lhs.nNo),
        where + "System refuses communication lists that name a node the lhs does not have");
  }

  // Control: lists of fsils_commuv that are as long as the right ones and
  // name nodes of the lhs, but in another order than the neighbour has
  // them, must show in the comparison of the product.
  bool swapped = false;
  FSILS_lhsType wrong = lhs;
  if (lhs.commu.nTasks != 1 && lhs.cS.size() != 0) {
    for (int i = 0; i < lhs.nReq; i++) {
      if (wrong.cS[i].iP > rank && wrong.cS[i].n >= 2) {
        std::swap(wrong.cS[i].ptr(0), wrong.cS[i].ptr(1));
        swapped = true;
      }
    }
  }
  if (on_any(swapped)) {
    fsils_dev::Profile unused;
    fsils_dev::System other(*b.be, wrong, dof, unused);
    other.set_values(Val);
    double* v = other.work(2);
    other.upload(v, X);
    other.mul(v, v + len);
    Array<double> wrongKX(dof, nNo);
    other.download(wrongKX, v + len);
    const size_t differ = bit_differences(KX.data(), wrongKX.data(), static_cast<size_t>(KX.size()));
    check(on_any(differ > 0), where + "control: a product with exchange lists in another order than the neighbour's differs from fsils_spar_mul_vv");
  }
}


//------
// Case
//------
// One solve: the solver, its limits and what it solves.
//
struct Case
{
  std::string name;
  bool gmres = true;       // else CG
  double relTol = 1.0e-8;
  double absTol = 1.0e-14;
  int mItr = 20;
  int sD = 30;
  double rhsScale = 1.0;   // the right-hand side is this times numbers of size 1
  Resistances res = res_none;
  std::uint64_t seed = 1;

  // What the CPU solver of FSILS is expected to do with the case, so that
  // the case tests what its name says.
  bool success = true;
  int minItr = 0;

  // The limits end the solve, not the tolerances: the number of steps does
  // not depend on rounding.
  bool sameSteps = false;
};

// What make_ls puts where a solver leaves its results: values no solver
// leaves there, so that a result that was not written shows. (gmres_v reads
// ls.dB when its iteration limit is 0: a positive number.)
const int itr_unset = 77;
const double iNorm_unset = -1.0, fNorm_unset = -2.0, dB_unset = 3.0, callD_unset = -4.0;

FSILS_subLsType make_ls(const double relTol, const double absTol, const int mItr, const int sD)
{
  FSILS_subLsType ls;
  ls.success = true;
  ls.mItr = mItr;
  ls.sD = sD;
  ls.itr = itr_unset;
  ls.cM = 0;
  ls.cN = 0;
  ls.cD = 0;
  ls.reserve = 0;
  ls.absTol = absTol;
  ls.relTol = relTol;
  ls.iNorm = iNorm_unset;
  ls.fNorm = fNorm_unset;
  ls.dB = dB_unset;
  ls.callD = callD_unset;
  return ls;
}

// Has a solver left the results of make_ls alone?
bool untouched(const FSILS_subLsType& ls)
{
  return ls.success && ls.itr == itr_unset && ls.iNorm == iNorm_unset && ls.fNorm == fNorm_unset && ls.dB == dB_unset
      && ls.callD == callD_unset;
}

bool has_exchanges(const FSILS_lhsType& lhs)
{
  return lhs.commu.nTasks != 1 && lhs.cS.size() != 0 && lhs.nReq > 0;
}

bool any_coupled(const FSILS_lhsType& lhs)
{
  bool any = false;
  for (const auto& face : lhs.face) {
    any = any || face.coupledFlag;
  }
  return any;
}

//---------
// Outcome
//---------
// What a solve left behind.
//
struct Outcome
{
  bool taken = true;  // false: the device solver left the solve to the CPU
  bool direct = false;  // a Solver of the device layer was called, not fsils_solve
  std::string whyNot;
  Array<double> X;
  int itr = 0;
  bool success = false;
  double iNorm = 0.0, fNorm = 0.0, dB = 0.0, callD = 0.0;
  std::vector<double> nS;
  std::string error;         // text of the exception that ended the solve, if one did
  bool solverError = false;  // it was a fsils_dev::SolverError
  MpiCalls calls;            // the MPI calls of this process during the solve
  size_t solverAt = 0;       // where those of the Krylov solver begin, if something came before it
  bool coupled = false;      // a face was coupled in this solve

  void take(const FSILS_subLsType& ls, const Array<double>& R, const Problem& p)
  {
    X = R;
    itr = ls.itr;
    success = ls.success;
    iNorm = ls.iNorm;
    fNorm = ls.fNorm;
    dB = ls.dB;
    callD = ls.callD;
    nS = read_nS(p);
    coupled = any_coupled(p.lhs);
  }

  std::string summary() const
  {
    return "itr " + std::to_string(itr) + ", success " + std::to_string(success) + ", iNorm " + text_of(iNorm) + ", fNorm "
        + text_of(fNorm) + ", dB " + text_of(dB);
  }
};

Outcome cpu_solve(Problem& p, const int dof, const Case& c, const Array<double>& Val, const Array<double>& R0)
{
  Outcome out;
  mark_nS(p);
  FSILS_subLsType ls = make_ls(c.relTol, c.absTol, c.mItr, c.sD);
  Array<double> R = R0;
  {
    const MpiRecord record(out.calls);
    if (c.gmres) {
      gmres::gmres_v(p.lhs, ls, dof, Val, R);
    } else {
      cgrad::cgrad_v(p.lhs, ls, dof, Val, R);
    }
  }
  out.take(ls, R, p);
  return out;
}

Outcome device_solve(fsils_dev::Solver& solver, Problem& p, const int dof, const Case& c, const Array<double>& Val,
    const Array<double>& R0, fsils_dev::ArnoldiTrace* trace = nullptr)
{
  Outcome out;
  out.direct = true;
  mark_nS(p);
  FSILS_subLsType ls = make_ls(c.relTol, c.absTol, c.mItr, c.sD);
  Array<double> R = R0;
  solver.trace = trace;
  {
    const MpiRecord record(out.calls);
    if (c.gmres) {
      out.taken = solver.gmres_v(p.lhs, ls, dof, Val, R);
      out.whyNot = solver.why_not();
    } else {
      solver.cgrad_v(p.lhs, ls, dof, Val, R);
    }
  }
  solver.trace = nullptr;
  out.take(ls, R, p);
  return out;
}

// Tolerances for a device solve that is not expected to have the bits of
// FSILS (classical Gram-Schmidt, sums in the order of a GPU, or an FSILS
// compiled with fused multiply-add).
//
// tol_same_steps: both solvers made the same steps. In exact arithmetic
// they then hold the same iterate; they differ by the rounding of their
// sums (some 600 terms: below 1e-13 relative to the sizes of the terms)
// and of the orthogonalisation, carried through at most 100 steps and
// amplified by the condition of the system, which is below 100 for the
// matrices of this test. 1e-9 leaves two orders of magnitude.
//
// tol_other_steps, times relTol: the solvers stopped at different steps,
// each with a residual below relTol |b|. Two such solutions differ by at
// most 2 relTol times the condition of the system, relative to the
// solution.
const double tol_same_steps = 1.0e-9;
const double tol_other_steps = 200.0;

// The numbers of steps may differ by a step that rounding moves across the
// tolerance, and by the restart that step may cause.
const int itr_margin = 2;

//---------
// compare
//---------
// A device solve against the CPU solve of FSILS for the same system.
//
void compare(const std::string& name, const Outcome& cpu, const Outcome& dev, const bool exact, const Case& c)
{
  if (!check(dev.taken, name + ": the device solver takes the solve", dev.whyNot)) {
    return;
  }
  const size_t n = static_cast<size_t>(cpu.X.size());
  const std::string both = "FSILS: " + cpu.summary() + "; device: " + dev.summary();
  check(dev.X.nrows() == cpu.X.nrows() && dev.X.ncols() == cpu.X.ncols(), name + ": the solution has the shape of the right-hand side");

  // The norm of the right-hand side is taken on the host by the routine of
  // FSILS, and face.nS by compute_coupled_face_norms: the same bits always.
  check_same_bits(&cpu.iNorm, &dev.iNorm, 1, name + ": ls.iNorm has the bits FSILS gives it");
  check(cpu.nS.size() == dev.nS.size() && bit_differences(cpu.nS.data(), dev.nS.data(), cpu.nS.size()) == 0,
      name + ": face.nS of every face is left as FSILS leaves it");
  check(dev.success == cpu.success, name + ": ls.success as FSILS", both);
  if (dev.direct) {
    // The CPU solver leaves the seconds it took, or epsilon when it ended
    // at once; the time of its start is some 1e9 seconds.
    check(dev.callD >= 0.0 && dev.callD < 1000.0, name + ": ls.callD is the time the solve took", text_of(dev.callD));
    check(dev.whyNot.empty(), name + ": why_not() is empty after a solve the device took", dev.whyNot);
  }

  if (exact) {
    check_same_bits(cpu.X.data(), dev.X.data(), n, name + ": the solution has the bits of FSILS");
    check(dev.itr == cpu.itr, name + ": ls.itr as FSILS", both);
    const double a[2] = {cpu.fNorm, cpu.dB}, d[2] = {dev.fNorm, dev.dB};
    check(bit_differences(a, d, 2) == 0, name + ": ls.fNorm and ls.dB have the bits of FSILS", both);
    return;
  }

  const int margin = c.sameSteps ? 0 : itr_margin;
  check(std::abs(dev.itr - cpu.itr) <= margin, name + ": ls.itr within " + std::to_string(margin) + " of FSILS", both);
  if (dev.itr == cpu.itr) {
    check_close(cpu.X.data(), dev.X.data(), n, tol_same_steps, name + ": the solution is that of FSILS up to rounding (same steps)");
    worst_difference = std::max(worst_difference, relative_difference(cpu.X.data(), dev.X.data(), n));

    // The residual norm the solver reports is small against the numbers it
    // is computed from: their rounding shows in its leading digits earlier.
    check_close(&cpu.fNorm, &dev.fNorm, 1, 1.0e-4, name + ": ls.fNorm is that of FSILS up to rounding");
    check(std::fabs(cpu.dB - dev.dB) <= 1.0e-3 * (1.0 + std::fabs(cpu.dB)), name + ": ls.dB is that of FSILS up to rounding", both);
  } else {
    check_close(cpu.X.data(), dev.X.data(), n, tol_other_steps * c.relTol, name + ": the solution is that of FSILS within the tolerance of the solve (other steps)");
  }
}

//-------------------
// reference_arnoldi
//-------------------
// The columns h(0..i+1, i) of the Hessenberg matrix of the first cycle of
// gmres_v, before the rotations, made here with the routines of FSILS: in
// the sequence of gmres_v and its orthogonalize_v, or, with 'cgs2', in the
// sequence the header gives for classical Gram-Schmidt applied twice (all
// dot products of a pass with the vector as it is, then all updates in the
// order of the vectors; the column is the sum of the two passes).
//
std::vector<std::vector<double>> reference_arnoldi(Problem& p, const int dof, const Array<double>& Val, const Array<double>& R,
    const int steps, const bool cgs2)
{
  FSILS_lhsType& lhs = p.lhs;
  const int nNo = lhs.nNo, mynNo = lhs.mynNo;
  std::vector<std::vector<double>> columns;
  std::vector<Array<double>> u;

  const Array<double> X(dof, nNo);
  Array<double> first(dof, nNo);
  spar_mul::fsils_spar_mul_vv(lhs, lhs.rowPtr, lhs.colPtr, dof, Val, X, first);
  add_bc_mul::add_bc_mul(lhs, BcopType::BCOP_TYPE_ADD, X, first);
  first = R - first;
  const double err = norm::fsi_ls_normv(dof, mynNo, lhs.commu, first);
  u.push_back(first / err);

  for (int i = 0; i < steps; i++) {
    Array<double> w(dof, nNo);
    spar_mul::fsils_spar_mul_vv(lhs, lhs.rowPtr, lhs.colPtr, dof, Val, u[i], w);
    add_bc_mul::add_bc_mul(lhs, BcopType::BCOP_TYPE_ADD, u[i], w);
    std::vector<double> h(static_cast<size_t>(i) + 2);
    if (!cgs2) {
      for (int j = 0; j <= i; j++) {
        h[j] = dot::fsils_dot_v(dof, mynNo, lhs.commu, u[j], w);
        omp_la::omp_sum_v(dof, nNo, -h[j], w, u[j]);
      }
    } else {
      for (int pass = 0; pass < 2; pass++) {
        std::vector<double> g(static_cast<size_t>(i) + 1);
        for (int j = 0; j <= i; j++) {
          g[j] = dot::fsils_dot_v(dof, mynNo, lhs.commu, u[j], w);
        }
        for (int j = 0; j <= i; j++) {
          omp_la::omp_sum_v(dof, nNo, -g[j], w, u[j]);
          h[j] += g[j];
        }
      }
    }
    h[i + 1] = norm::fsi_ls_normv(dof, mynNo, lhs.commu, w);
    omp_la::omp_mul_v(dof, nNo, 1.0 / h[i + 1], w);
    columns.push_back(h);
    u.push_back(w);
  }
  return columns;
}

// The columns one after the other, the first 'count' of them.
std::vector<double> flat(const std::vector<std::vector<double>>& columns, const size_t count)
{
  std::vector<double> all;
  for (size_t i = 0; i < columns.size() && i < count; i++) {
    all.insert(all.end(), columns[i].begin(), columns[i].end());
  }
  return all;
}

//---------
// Variant
//---------
// A solver of the device layer for the lhs of one problem, on one of the
// back ends under test.
//
struct Variant
{
  std::string label;
  fsils_dev::Backend* be = nullptr;
  bool serialOrder = false;
  fsils_dev::Orthogonalisation orth = fsils_dev::Orthogonalisation::mgs;
  std::unique_ptr<fsils_dev::Solver> solver;

  bool mgs() const
  {
    return orth == fsils_dev::Orthogonalisation::mgs;
  }

  // Is this solver expected to have the bits of the CPU solver?
  bool exact() const
  {
    return serialOrder && mgs() && !fsils_fused;
  }
};

// Solvers on the back ends: both orthogonalisations on each of them, or,
// if not 'all', what the comparisons with FSILS need at least. That is, on
// the first back end (in the order of FSILS where there is one) both, and
// on the second (the order of a GPU) cgs2. The first variant is the one
// closest to FSILS.
std::vector<Variant> make_variants(std::vector<BackendUnderTest>& backends, const bool all)
{
  std::vector<Variant> variants;
  for (size_t k = 0; k < backends.size(); k++) {
    BackendUnderTest& b = backends[k];
    for (const bool mgs : {true, false}) {
      if (!all && (k > 1 || (k == 1 && mgs))) {
        continue;
      }
      Variant v;
      v.label = b.label + (mgs ? ", mgs" : ", cgs2");
      v.be = b.be.get();
      v.serialOrder = b.serialOrder;
      v.orth = mgs ? fsils_dev::Orthogonalisation::mgs : fsils_dev::Orthogonalisation::cgs2;
      fsils_dev::SolverOptions options;
      options.orth = v.orth;
      v.solver.reset(new fsils_dev::Solver(*v.be, options));
      variants.push_back(std::move(v));
    }
  }
  return variants;
}

// The reduction in which the processes agree, before a GMRES solve with a
// coupled face, on whether the faces can go to a device: the one MPI call
// the device solver adds to those of gmres_v. None where there is nothing
// to agree on.
MpiCalls agreement_on_faces(const FSILS_lhsType& lhs)
{
  MpiCalls calls;
  if (any_coupled(lhs) && lhs.commu.nTasks > 1) {
    calls.push_back(reduction(1, MPI_INT, MPI_MAX, lhs.commu.comm));
  }
  return calls;
}

void append(MpiCalls& all, const MpiCalls& more)
{
  all.insert(all.end(), more.begin(), more.end());
}

//----------------
// calls_of_cgs2
//----------------
// The MPI calls of a GMRES solve with classical Gram-Schmidt that its
// limits end (every cycle makes all its steps): those of the CPU solver,
// but for step i two reductions of i + 1 values in place of i + 1
// reductions of one. The calls of a norm, of a product, of the coupled
// faces and of their norms are noted from the routines of FSILS.
//
MpiCalls calls_of_cgs2(Problem& p, const int dof, const Case& c, const Array<double>& Val, const Array<double>& R0)
{
  FSILS_lhsType& lhs = p.lhs;
  MpiCalls norm, product, faces, faceNorms;
  const Array<double> X(dof, lhs.nNo);
  Array<double> Y(dof, lhs.nNo);
  {
    const MpiRecord record(norm);
    norm::fsi_ls_normv(dof, lhs.mynNo, lhs.commu, R0);
  }
  {
    const MpiRecord record(product);
    spar_mul::fsils_spar_mul_vv(lhs, lhs.rowPtr, lhs.colPtr, dof, Val, X, Y);
  }
  {
    const MpiRecord record(faces);
    add_bc_mul::add_bc_mul(lhs, BcopType::BCOP_TYPE_ADD, X, Y);
  }
  {
    const MpiRecord record(faceNorms);
    add_bc_mul::compute_coupled_face_norms(lhs, dof - 1);
  }

  MpiCalls all = agreement_on_faces(lhs);
  append(all, norm);
  append(all, faceNorms);
  for (int l = 0; l < c.mItr; l++) {
    append(all, product);
    append(all, faces);
    append(all, norm);
    for (int i = 0; i < c.sD; i++) {
      append(all, product);
      append(all, faces);
      if (lhs.commu.nTasks > 1) {
        all.push_back(reduction(i + 1, MPI_DOUBLE_PRECISION, MPI_SUM, lhs.commu.comm));
        all.push_back(reduction(i + 1, MPI_DOUBLE_PRECISION, MPI_SUM, lhs.commu.comm));
      }
      append(all, norm);
    }
  }
  return all;
}

//--------------
// check_counts
//--------------
// The operations of a solve whose number of steps is known, as the profile
// counted them: those of the CPU solver for mgs, and for cgs2 two
// reductions, two updates, a norm and a scaling for every Krylov vector
// whatever the number of earlier vectors.
//
void check_counts(const std::string& name, const fsils_dev::Profile& before, const fsils_dev::Profile& after, const Case& c,
    const Variant& v, const Problem& p)
{
  using fsils_dev::Profile;
  long expected[Profile::nClasses] = {0, 0, 0, 0, 0, 0};
  if (c.gmres) {
    const long cycles = c.mItr, steps = c.sD;
    expected[Profile::product] = cycles * (1 + steps);
    expected[Profile::faces] = any_coupled(p.lhs) ? expected[Profile::product] : 0;
    if (v.mgs()) {
      // per cycle: one norm, and for step i (from 0) i+1 dot products and a
      // norm; the residual and its scaling, i+1 updates and a scaling per
      // step, and one update of the solution per step
      expected[Profile::reductions] = cycles * (1 + steps * (steps + 3) / 2);
      expected[Profile::updates] = 1 + cycles * (2 + steps * (steps + 3) / 2 + steps);
    } else {
      expected[Profile::reductions] = cycles * (1 + 3 * steps);
      expected[Profile::updates] = 1 + cycles * (2 + 3 * steps + 1);
    }
    expected[Profile::transfers] = 4;
  } else {
    expected[Profile::product] = c.mItr;
    expected[Profile::reductions] = 2L * c.mItr;
    expected[Profile::updates] = 2 + 4L * c.mItr;
    expected[Profile::transfers] = 3;
  }
  expected[Profile::halo] = has_exchanges(p.lhs) ? expected[Profile::product] : 0;

  bool same = true;
  std::string counts;
  for (int k = 0; k < Profile::nClasses; k++) {
    const long found = after.calls[k] - before.calls[k];
    same = same && (found == expected[k]);
    counts += std::to_string(found) + "/" + std::to_string(expected[k]) + " ";
  }
  check(same, name + ": the profile counts the operations of " + (c.gmres ? (v.mgs() ? "GMRES with mgs" : "GMRES with cgs2") : "CG")
      + " (found/expected: products, halo exchanges, faces, reductions, updates, transfers)", counts);
}

//-----------
// run_cases
//-----------
// Every case with the CPU solver of FSILS and with every variant of the
// device solver, on copies of the same values and right-hand side.
//
void run_cases(Problem& p, const int dof, const std::vector<Case>& cases, std::vector<Variant>& variants, const std::string& faces)
{
  for (const Case& c : cases) {
    const std::string what = "[" + p.mesh.name + ", dof " + std::to_string(dof) + ", " + faces + "] " + c.name;
    couple(p, c.res);
    scale_faces(p, dof);
    const Array<double> Val = matrix_values(p, dof, c.gmres ? Family::general : Family::spd, c.seed);
    const Array<double> R0 = global_vector(p, dof, 40 + c.seed, c.rhsScale);

    const Outcome cpu = cpu_solve(p, dof, c, Val, R0);
    check(cpu.success == c.success && cpu.itr >= c.minItr, what + ": FSILS itself does what the case is meant to test (success "
        + std::to_string(c.success) + ", at least " + std::to_string(c.minItr) + " iterations)", cpu.summary());
    if (rank == 0 && args.verbose) {
      std::printf("%s: FSILS %s\n", what.c_str(), cpu.summary().c_str());
    }

    // The Hessenberg columns of a solve are compared with those of the
    // other variants, and where the test is deep with those the routines
    // of FSILS give (that costs as many reductions as two solves).
    const bool traced = c.gmres && c.sameSteps && c.mItr > 0;
    const bool referenced = traced && deep;
    std::vector<std::vector<double>> referenceMgs, referenceCgs2;
    if (referenced) {
      referenceMgs = reference_arnoldi(p, dof, Val, R0, c.sD, false);
      referenceCgs2 = reference_arnoldi(p, dof, Val, R0, c.sD, true);
    }
    std::vector<std::vector<double>> firstColumns;

    // The steps of the solve do not depend on rounding: its limits end it,
    // or it ends before its first step.
    const bool fixedSteps = c.sameSteps || c.rhsScale != 1.0 || c.mItr == 0;
    const bool atOnce = (c.rhsScale != 1.0 || c.mItr == 0);
    MpiCalls cgs2Calls;
    bool cgs2Known = false;

    for (size_t iv = 0; iv < variants.size(); iv++) {
      Variant& v = variants[iv];

      // CG has no orthogonalisation: one solver for every back end.
      bool repeated = false;
      for (size_t earlier = 0; earlier < iv; earlier++) {
        repeated = repeated || (variants[earlier].be == v.be);
      }
      if (!c.gmres && repeated) {
        continue;
      }
      const std::string name = what + " (" + v.label + ")";
      fsils_dev::ArnoldiTrace trace;
      const fsils_dev::Profile before = v.solver->profile();
      const Outcome dev = device_solve(*v.solver, p, dof, c, Val, R0, &trace);
      compare(name, cpu, dev, v.exact(), c);
      if (!dev.taken) {
        continue;
      }
      if (c.sameSteps) {
        check_counts(name, before, v.solver->profile(), c, v, p);
      }

      // The MPI calls of this process, where the steps are those of the
      // CPU solver. With mgs, in CG and in a solve that ends before its
      // first step they are the calls of the CPU solver, after the one in
      // which the processes agree on the faces; with cgs2 the dot products
      // of a pass go into one reduction.
      if (!c.gmres) {
        if (v.exact() || fixedSteps) {
          check_calls(cpu.calls, dev.calls, name + ": the device solver makes the MPI calls of cgrad_v");
        }
      } else if (v.mgs() || atOnce) {
        if (v.exact() || fixedSteps) {
          MpiCalls expected = agreement_on_faces(p.lhs);
          append(expected, cpu.calls);
          check_calls(expected, dev.calls, name + ": the device solver makes the MPI calls of gmres_v, after one MPI_Allreduce of an int "
              "if a face is coupled (the processes agree on whether the faces can go to a device)");
        }
      } else if (c.sameSteps) {
        if (!cgs2Known) {
          cgs2Calls = calls_of_cgs2(p, dof, c, Val, R0);
          cgs2Known = true;
        }
        check_calls(cgs2Calls, dev.calls, name + ": the device solver makes the MPI calls of gmres_v with, for step i, two reductions of "
            "i + 1 values in place of i + 1 reductions of one");
      }
      if (!traced) {
        continue;
      }

      // One column for every Arnoldi step, with i + 2 entries in step i of
      // its cycle.
      bool shaped = (trace.columns.size() == static_cast<size_t>(c.mItr) * static_cast<size_t>(c.sD));
      for (size_t k = 0; k < trace.columns.size() && shaped; k++) {
        shaped = (trace.columns[k].size() == k % static_cast<size_t>(c.sD) + 2);
      }
      if (!check(shaped, name + ": Solver::trace holds one column of i + 2 entries for every Arnoldi step",
          std::to_string(trace.columns.size()) + " columns")) {
        continue;
      }

      // The first cycle against the sequence of its orthogonalisation made
      // in this test with the routines of FSILS: the same bits where the
      // back end adds up in the order of FSILS. Then against mgs, and all
      // cycles against those of the first variant: for cgs2 this is the
      // comparison of its Hessenberg matrix with that of mgs. They differ
      // by rounding; 1e-10 of the largest entry of a column leaves room
      // for the orthogonality mgs loses.
      if (referenced) {
        const std::vector<std::vector<double>>& own = v.mgs() ? referenceMgs : referenceCgs2;
        const std::vector<double> ref = flat(own, own.size()), mgs = flat(referenceMgs, referenceMgs.size()),
            got = flat(trace.columns, own.size());
        const std::string sequence = v.mgs() ? "the sequence of FSILS" : "classical Gram-Schmidt applied twice with the routines of FSILS";
        if (v.serialOrder && !fsils_fused) {
          check_same_bits(ref.data(), got.data(), ref.size(), name + ": the Hessenberg columns of the first cycle have the bits of " + sequence);
        } else {
          check_close(ref.data(), got.data(), ref.size(), 1.0e-10, name + ": the Hessenberg columns of the first cycle are those of " + sequence
              + " up to rounding");
        }
        if (!v.mgs()) {
          check_close(mgs.data(), got.data(), mgs.size(), 1.0e-10, name + ": the Hessenberg columns of the first cycle are those of mgs in FSILS up to rounding");
        }
      }
      if (iv == 0) {
        firstColumns = trace.columns;
      } else if (firstColumns.size() == trace.columns.size()) {
        const std::vector<double> a = flat(firstColumns, firstColumns.size()), d = flat(trace.columns, trace.columns.size());
        if (v.exact() && variants[0].exact()) {
          check_same_bits(a.data(), d.data(), a.size(), name + ": the Hessenberg columns of all cycles have the bits of those of " + variants[0].label);
        } else {
          check_close(a.data(), d.data(), a.size(), 1.0e-10, name + ": the Hessenberg columns of all cycles are those of " + variants[0].label + " up to rounding");
        }
      }
    }
  }
}

Case make_case(const std::string& name, const bool gmres, const double relTol, const double absTol, const int mItr, const int sD,
    const Resistances& res, const std::uint64_t seed, const bool success)
{
  Case c;
  c.name = name;
  c.gmres = gmres;
  c.relTol = relTol;
  c.absTol = absTol;
  c.mItr = mItr;
  c.sD = sD;
  c.res = res;
  c.seed = seed;
  c.success = success;
  return c;
}

//----------------
// standard_cases
//----------------
//
std::vector<Case> standard_cases()
{
  std::vector<Case> cases;
  Case c;

  c = make_case("GMRES that converges in its first cycle, no face coupled", true, 1.0e-5, 1.0e-14, 3, 60, res_none, 1, true);
  c.minItr = 12;
  cases.push_back(c);

  c = make_case("GMRES with restarts and three coupled faces", true, 1.0e-5, 1.0e-14, 80, 5, res_all, 2, true);
  c.minItr = 14;
  cases.push_back(c);

  c = make_case("GMRES, 3 cycles of 6 steps without a tolerance, two coupled faces", true, 0.0, 0.0, 3, 6, res_two, 3, false);
  c.minItr = 21;
  c.sameSteps = true;
  cases.push_back(c);

  c = make_case("GMRES stopped by its iteration limit, no face coupled", true, 1.0e-13, 1.0e-14, 2, 4, res_none, 4, false);
  c.minItr = 10;
  c.sameSteps = true;
  cases.push_back(c);

  c = make_case("GMRES with a right-hand side below absTol, three coupled faces", true, 1.0e-8, 1.0e-6, 20, 10, res_all, 5, true);
  c.rhsScale = 1.0e-9;
  cases.push_back(c);

  c = make_case("GMRES with a zero right-hand side and absTol 0", true, 1.0e-8, 0.0, 20, 10, res_two, 6, true);
  c.rhsScale = 0.0;
  cases.push_back(c);

  c = make_case("GMRES with an iteration limit of 0", true, 1.0e-8, 1.0e-14, 0, 10, res_all, 7, false);
  cases.push_back(c);

  c = make_case("CG that converges", false, 1.0e-5, 1.0e-14, 300, 0, res_none, 8, true);
  c.minItr = 8;
  cases.push_back(c);

  c = make_case("CG, 9 iterations without a tolerance, faces coupled (CG does not apply them)", false, 0.0, 0.0, 9, 0, res_all, 9, false);
  c.minItr = 8;
  c.sameSteps = true;
  cases.push_back(c);

  c = make_case("CG with a zero right-hand side", false, 1.0e-8, 1.0e-14, 50, 0, res_none, 10, true);
  c.rhsScale = 0.0;
  cases.push_back(c);

  c = make_case("CG with a right-hand side below absTol", false, 1.0e-8, 1.0e-6, 50, 0, res_none, 11, true);
  c.rhsScale = 1.0e-9;
  cases.push_back(c);

  c = make_case("CG with an iteration limit of 0", false, 1.0e-8, 1.0e-14, 0, 0, res_none, 12, false);
  cases.push_back(c);
  return cases;
}

// For faces of other shapes: one solve of each solver, and one more of
// GMRES.
std::vector<Case> short_cases()
{
  std::vector<Case> cases;
  Case c = make_case("GMRES with restarts and three coupled faces, relTol 1e-4", true, 1.0e-4, 1.0e-14, 80, 5, res_all, 13, true);
  c.minItr = 8;
  cases.push_back(c);
  c = make_case("GMRES, 2 cycles of 5 steps without a tolerance, three coupled faces", true, 0.0, 0.0, 2, 5, res_all, 14, false);
  c.sameSteps = true;
  cases.push_back(c);
  c = make_case("CG, 6 iterations without a tolerance, faces coupled (CG does not apply them)", false, 0.0, 0.0, 6, 0, res_all, 15, false);
  c.sameSteps = true;
  cases.push_back(c);
  return cases;
}

// Where the test is not deep: one solve of GMRES with coupled faces that
// its limits end after a restart and a few steps.
Case brief_gmres()
{
  Case c = make_case("GMRES, 2 cycles of 3 steps without a tolerance, three coupled faces", true, 0.0, 0.0, 2, 3, res_all, 14, false);
  c.sameSteps = true;
  return c;
}

// Where the test is not deep: that solve, one of CG, and the solves of the
// standard cases that end at once.
std::vector<Case> brief_cases()
{
  std::vector<Case> cases;
  cases.push_back(brief_gmres());
  Case cg = make_case("CG, 4 iterations without a tolerance, faces coupled (CG does not apply them)", false, 0.0, 0.0, 4, 0, res_all, 15, false);
  cg.sameSteps = true;
  cases.push_back(cg);
  for (const Case& c : standard_cases()) {
    if (c.rhsScale != 1.0 || c.mItr == 0) {
      cases.push_back(c);
    }
  }
  return cases;
}

//---------------
// test_refusals
//---------------
// Coupled faces the device path does not take: gmres_v returns false on
// every process, also on those whose own faces are fine, says why, and has
// changed nothing.
//
void test_refusals(Problem& p, const int dof, std::vector<Variant>& variants, const std::string& faces, const std::string& reason,
    const std::function<void()>& spoil = nullptr)
{
  couple(p, res_all);
  scale_faces(p, dof);
  if (spoil) {
    spoil();
  }
  const Array<double> Val = matrix_values(p, dof, Family::general, 16);
  const Array<double> R0 = global_vector(p, dof, 56);
  for (Variant& v : variants) {
    const std::string name = "[" + p.mesh.name + ", dof " + std::to_string(dof) + ", " + faces + "] GMRES (" + v.label + ")";
    mark_nS(p);
    FSILS_subLsType ls = make_ls(1.0e-8, 1.0e-14, 10, 10);
    Array<double> R = R0;
    const fsils_dev::Counters before = v.be->counters();
    const long copies = v.solver->structure_copies();
    const bool taken = v.solver->gmres_v(p.lhs, ls, dof, Val, R);
    const fsils_dev::Counters after = v.be->counters();
    check(!taken, name + ": gmres_v returns false, the solve is left to the CPU solver");
    check(v.solver->why_not() == reason, name + ": why_not() is '" + reason + "'", "'" + v.solver->why_not() + "'");
    bool marked = true;
    for (const double nS : read_nS(p)) {
      marked = marked && (nS == nS_mark);
    }
    check(bit_differences(R.data(), R0.data(), static_cast<size_t>(R.size())) == 0 && untouched(ls) && marked
        && after.launches == before.launches && after.uploads == before.uploads
        && after.downloads == before.downloads && v.solver->structure_copies() == copies,
        name + ": a refused solve has changed nothing (right-hand side, ls, face.nS) and has sent nothing to the device");
  }
}

// A matrix that is d times the identity: the owner of a node holds all of
// its diagonal.
Array<double> diagonal_values(const Problem& p, const int dof, const double d)
{
  Array<double> Val(dof * dof, p.lhs.nnz);
  for (int Ac = 0; Ac < p.lhs.mynNo; Ac++) {
    for (int i = 0; i < dof; i++) {
      Val(i * dof + i, p.lhs.diagPtr(Ac)) = d;
    }
  }
  return Val;
}

// The size of the device memory of the matrices and vectors of a back end.
size_t device_bytes(const fsils_dev::Backend& be)
{
  const fsils_dev::MemoryUse m = be.memory_use();
  return m.matrices + m.vectors;
}

//------------------
// test_bookkeeping
//------------------
// What a Solver keeps between solves and when it gives it up: the device
// copies of the systems it has solved, the callback of the first solve, the
// reason of a refusal. Every solve is compared with the CPU solver as well.
//
void test_bookkeeping(const std::vector<Mesh>& meshes)
{
  const std::string where = "[solver bookkeeping, " + args.backend + "] ";
  std::unique_ptr<fsils_dev::Backend> be = make_backend(false, false);
  Variant v;
  v.label = args.backend + ", mgs";
  v.be = be.get();
  v.serialOrder = (args.backend == "host");
  fsils_dev::SolverOptions options;
  options.orth = fsils_dev::Orthogonalisation::mgs;
  v.solver.reset(new fsils_dev::Solver(*be, options));
  fsils_dev::Solver& solver = *v.solver;

  Problem p(meshes[mesh_slabs], 4);
  make_faces(p, 3, 3, false);

  int setups = 0;
  long copiesAtSetup = -1;
  solver.after_setup = [&] {
    setups++;
    copiesAtSetup = solver.structure_copies();
  };

  const auto solve = [&](Problem& q, const int dof, const Case& c, const std::string& name) {
    couple(q, c.res);
    scale_faces(q, dof);
    const Array<double> Val = matrix_values(q, dof, c.gmres ? Family::general : Family::spd, c.seed);
    const Array<double> R0 = global_vector(q, dof, 40 + c.seed, c.rhsScale);
    const Outcome cpu = cpu_solve(q, dof, c, Val, R0);
    const Outcome dev = device_solve(solver, q, dof, c, Val, R0);
    compare(where + name, cpu, dev, v.exact(), c);
    return dev;
  };

  // The solves are about what the solver keeps, not about their steps:
  // where the test is not deep, limits end them after a few.
  Case tiny = make_case("", true, 1.0e-8, 1.0e-6, 20, 10, res_all, 5, true);
  tiny.rhsScale = 1.0e-9;
  Case real = deep ? make_case("", true, 1.0e-5, 1.0e-14, 80, 5, res_all, 2, true) : make_case("", true, 0.0, 0.0, 2, 3, res_all, 2, false);
  real.sameSteps = !deep;
  Case cg = deep ? make_case("", false, 1.0e-5, 1.0e-14, 300, 0, res_none, 8, true) : make_case("", false, 0.0, 0.0, 4, 0, res_none, 8, false);
  cg.sameSteps = !deep;

  // A solve that ends before it starts.
  {
    const fsils_dev::Counters c0 = be->counters();
    const size_t bytes = device_bytes(*be);
    const Outcome dev = solve(p, 3, tiny, "the first solve of a solver, right-hand side below absTol");
    const fsils_dev::Counters c1 = be->counters();
    check(c1.launches == c0.launches && c1.uploads == c0.uploads && c1.downloads == c0.downloads && c1.syncs == c0.syncs
        && device_bytes(*be) == bytes && solver.structure_copies() == 0,
        where + "a GMRES solve that ends at once because its right-hand side is below absTol sends nothing to the device, "
        "launches nothing and makes no device copy of the system",
        std::to_string(c1.launches - c0.launches) + " launches, " + std::to_string(c1.uploads - c0.uploads) + " uploads, "
        + std::to_string(c1.downloads - c0.downloads) + " downloads, " + std::to_string(solver.structure_copies()) + " copies");
    check(setups == 0, where + "after_setup is not called by a solve that ends before it uses the device");
    check(dev.callD == std::numeric_limits<double>::epsilon(), where + "ls.callD of a solve that ends at once is epsilon, as in gmres_v");
  }

  // The first solve that uses the device, and more solves of the same lhs.
  solve(p, 3, real, "the first solve that uses the device");
  check(setups == 1 && copiesAtSetup == 1 && !solver.after_setup,
      where + "after_setup is called once, when the system of the first solve that uses the device is there, and is cleared",
      std::to_string(setups) + " calls, " + std::to_string(copiesAtSetup) + " copies at the call");
  check(solver.why_not().empty(), where + "why_not() is empty after a solve that was taken", "'" + solver.why_not() + "'");
  real.seed = 21;
  solve(p, 3, real, "a second solve of the same lhs with other values");
  real.seed = 22;
  real.res = res_two;
  solve(p, 3, real, "a third solve of the same lhs with other values and other coupled faces");
  solve(p, 3, cg, "a CG solve of the same lhs");
  check(solver.structure_copies() == 1 && setups == 1, where + "four solves of one lhs with 3 unknowns per node send its structure once "
      "and call after_setup once", std::to_string(solver.structure_copies()) + " copies, " + std::to_string(setups) + " calls");
  solve(p, 4, real, "a solve of the same lhs with 4 unknowns per node");
  check(solver.structure_copies() == 2, where + "the same lhs with 4 unknowns per node is a second device copy",
      std::to_string(solver.structure_copies()) + " copies");
  {
    fsils_dev::System& first = solver.system(p.lhs, 3);
    check(&first == &solver.system(p.lhs, 3) && solver.structure_copies() == 2 && first.matches(p.lhs),
        where + "Solver::system gives the copy it has while the lhs is what it was");
  }

  // A Krylov space of dimension 0 is left to the CPU solver.
  {
    couple(p, res_all);
    scale_faces(p, 3);
    const Array<double> Val = matrix_values(p, 3, Family::general, 23);
    const Array<double> R0 = global_vector(p, 3, 63);
    mark_nS(p);
    FSILS_subLsType ls = make_ls(1.0e-8, 1.0e-14, 5, 0);
    Array<double> R = R0;
    const fsils_dev::Counters c0 = be->counters();
    const bool taken = solver.gmres_v(p.lhs, ls, 3, Val, R);
    const fsils_dev::Counters c1 = be->counters();
    check(!taken && solver.why_not() == "GMRES with a Krylov space of dimension 0",
        where + "gmres_v leaves a Krylov space of dimension 0 to the CPU solver and says so", "'" + solver.why_not() + "'");
    bool marked = true;
    for (const double nS : read_nS(p)) {
      marked = marked && (nS == nS_mark);
    }
    check(bit_differences(R.data(), R0.data(), static_cast<size_t>(R.size())) == 0 && untouched(ls) && marked
        && c1.launches == c0.launches && c1.uploads == c0.uploads && solver.structure_copies() == 2,
        where + "a solve refused for its Krylov dimension has changed nothing and has sent nothing to the device");
    real.seed = 24;
    solve(p, 3, real, "a solve after a refused one");
    check(solver.why_not().empty(), where + "why_not() is empty again after the next solve that was taken", "'" + solver.why_not() + "'");
  }

  // A second lhs; invalidate() forgets the copies of one lhs only.
  {
    Problem q(meshes[mesh_quadrants], 0);
    Case plain = real;
    plain.res = res_none;
    solve(q, 3, plain, "a solve of a second lhs");
    check(solver.structure_copies() == 3, where + "a second lhs is a third device copy", std::to_string(solver.structure_copies()) + " copies");
    fsils_dev::System* const kept = &solver.system(q.lhs, 3);
    const size_t before = device_bytes(*be);
    solver.invalidate(p.lhs);
    check(device_bytes(*be) < before || p.lhs.nnz == 0, where + "Solver::invalidate gives the device memory of the copies of that lhs back",
        std::to_string(before) + " bytes before, " + std::to_string(device_bytes(*be)) + " after");
    check(&solver.system(q.lhs, 3) == kept && solver.structure_copies() == 3, where + "Solver::invalidate keeps the copies of other lhs");
    solve(p, 3, real, "a solve after Solver::invalidate of its lhs");
    check(solver.structure_copies() == 4, where + "after Solver::invalidate the next solve of that lhs sends its structure again",
        std::to_string(solver.structure_copies()) + " copies");
    solver.invalidate(q.lhs);
  }

  // The lhs made again, in the same object, with a structure of other
  // sizes: the copy no longer matches and is replaced without being told.
  // (Every process with nodes has other sizes: the box is one cell taller.)
  const Mesh taller = make_mesh("slabs of a taller box", 6, 5, 3, [&](const int i, int, int) { return i * std::min(size, 6) / 6; });
  {
    fsils_dev::System& old = solver.system(p.lhs, 3);
    const int oldNo = p.lhs.nNo;
    const long copies = solver.structure_copies();
    p.recreate(taller, 4, 0);
    make_faces(p, 3, 3, false);
    if (p.lhs.nNo != oldNo) {
      check(!old.matches(p.lhs), where + "System::matches is false once the lhs was made again with other sizes");
    }
    real.seed = 25;
    solve(p, 3, real, "a solve after the lhs was made again with other sizes, the solver not told");
    if (p.lhs.nNo != oldNo) {
      check(solver.structure_copies() == copies + 1, where + "a solve after the lhs was made again with other sizes sends the new structure",
          std::to_string(solver.structure_copies() - copies) + " new copies");
    }
  }

  // The lhs made again with the same sizes and another order of its nodes,
  // possibly in the same memory: sizes and addresses need not show that,
  // which is why fsils_lhs_create() tells the solver of FSILS. Here the
  // test tells its solver.
  {
    solver.release();
    check(device_bytes(*be) == 0, where + "Solver::release gives all device memory of matrices and vectors back",
        std::to_string(device_bytes(*be)) + " bytes left");
    solve(p, 3, real, "a solve after Solver::release");
    const long copies = solver.structure_copies();
    const size_t before = device_bytes(*be);
    p.recreate(taller, 4, 1);
    make_faces(p, 3, 3, false);
    solver.invalidate(p.lhs);
    check(device_bytes(*be) == 0, where + "Solver::invalidate of the only lhs of a solver leaves no device memory of matrices and vectors",
        std::to_string(before) + " bytes before, " + std::to_string(device_bytes(*be)) + " after");
    real.seed = 26;
    solve(p, 3, real, "a solve after the lhs was made again with the same sizes and another node order, the solver told by invalidate");
    check(solver.structure_copies() == copies + 1, where + "after the lhs was made again and Solver::invalidate, the next solve sends the structure",
        std::to_string(solver.structure_copies() - copies) + " new copies");
  }

  // The same without leaving it to an allocator: the structure of another
  // order of the nodes is copied into the memory the lists of an lhs have.
  // The solver that is not told keeps multiplying with the structure it
  // has (the control: the test would see a solver that ignores
  // invalidate); the solver that is told sends the structure again.
  {
    Problem a(meshes[mesh_quadrants], 0, 0);
    const Problem b(meshes[mesh_quadrants], 0, 7);
    Case plain = real;
    plain.res = res_none;
    plain.seed = 27;
    solve(a, 3, plain, "the first solve of an lhs without faces");
    const long copies = solver.structure_copies();
    const bool inPlace = a.take_structure(b);
    check(inPlace, where + "the test gives an lhs another structure in the memory its lists have");
    if (on_all(inPlace)) {
      const Array<double> Val = matrix_values(a, 3, Family::general, plain.seed);
      const Array<double> R0 = global_vector(a, 3, 40 + plain.seed, plain.rhsScale);
      const Outcome cpu = cpu_solve(a, 3, plain, Val, R0);
      Outcome stale;
      bool differs = false;
      try {
        stale = device_solve(solver, a, 3, plain, Val, R0);
        differs = (bit_differences(cpu.X.data(), stale.X.data(), static_cast<size_t>(cpu.X.size())) > 0);
      } catch (const std::exception&) {
        solver.trace = nullptr;
        differs = true;
      }
      check(on_any(differs) && solver.structure_copies() == copies, where + "control: a solver that is not told that an lhs has another structure "
          "in the same memory uses the copy it has, and the solution is another one");
      solver.invalidate(a.lhs);
      solve(a, 3, plain, "a solve after the lhs got another structure in the same memory, the solver told by invalidate");
      check(solver.structure_copies() == copies + 1, where + "after an lhs got another structure in the same memory and Solver::invalidate, "
          "the next solve sends the structure", std::to_string(solver.structure_copies() - copies) + " new copies");
    }
    solver.invalidate(a.lhs);
  }

  // gmres_v stops with an error when the residual of a restart is exactly
  // 0: the matrix is 4 I and the right-hand side has one entry 1, so that
  // one step solves the system without rounding, and no tolerance stops
  // the solver. The device solver has to throw the same on every process.
  {
    couple(p, res_none);
    const Array<double> Val = diagonal_values(p, 3, 4.0);
    Array<double> R0(3, p.lhs.nNo);
    for (int Ac = 0; Ac < p.lhs.nNo; Ac++) {
      if (p.gOf[Ac] == 0) {
        R0(0, Ac) = 1.0;
      }
    }
    std::string cpuText, devText;
    bool solverError = false;
    {
      FSILS_subLsType ls = make_ls(0.0, 0.0, 3, 1);
      Array<double> R = R0;
      try {
        gmres::gmres_v(p.lhs, ls, 3, Val, R);
      } catch (const std::runtime_error& e) {
        cpuText = e.what();
      }
    }
    {
      FSILS_subLsType ls = make_ls(0.0, 0.0, 3, 1);
      Array<double> R = R0;
      try {
        solver.gmres_v(p.lhs, ls, 3, Val, R);
      } catch (const fsils_dev::SolverError& e) {
        solverError = true;
        devText = e.what();
      } catch (const std::exception& e) {
        devText = e.what();
      }
    }
    check(cpuText.find("A zero matrix norm has been computed") != std::string::npos,
        where + "FSILS itself: gmres_v stops with 'A zero matrix norm has been computed' when the residual of a restart is exactly 0", cpuText);
    check(solverError && devText == cpuText && !devText.empty(),
        where + "the device solver throws a SolverError with the text of gmres_v when the residual of a restart is exactly 0", devText);
    real.seed = 27;
    real.res = res_all;
    solve(p, 3, real, "a solve after one that ended with a SolverError");
  }

  // Seconds are measured only when asked for.
  {
    bool none = !solver.profile().timed;
    for (int c = 0; c < fsils_dev::Profile::nClasses; c++) {
      none = none && (solver.profile().seconds[c] == 0.0);
    }
    check(none, where + "a solver that was not asked to measure time has no seconds in its profile");

    fsils_dev::SolverOptions timedOptions;
    timedOptions.timed = true;
    fsils_dev::Solver timed(*be, timedOptions);
    Variant t;
    t.be = be.get();
    t.serialOrder = v.serialOrder;
    t.orth = fsils_dev::Orthogonalisation::cgs2;
    couple(p, real.res);
    scale_faces(p, 3);
    const Array<double> Val = matrix_values(p, 3, Family::general, real.seed);
    const Array<double> R0 = global_vector(p, 3, 40 + real.seed);
    const Outcome cpu = cpu_solve(p, 3, real, Val, R0);
    const Outcome dev = device_solve(timed, p, 3, real, Val, R0);
    compare(where + "a solve of a solver with the default options, cgs2, that measures time", cpu, dev, t.exact(), real);
    const fsils_dev::Profile& profile = timed.profile();
    bool sane = profile.timed;
    double total = 0.0;
    for (int c = 0; c < fsils_dev::Profile::nClasses; c++) {
      sane = sane && (profile.seconds[c] >= 0.0);
      total += profile.seconds[c];
    }
    check(sane && total > 0.0, where + "a solver asked to measure time has seconds in its profile", text_of(total) + " s");
  }

  // The solver is destroyed before the lhs it has copies of.
  v.solver.reset();
  check(device_bytes(*be) == 0, where + "a Solver that is destroyed gives all device memory of matrices and vectors back",
      std::to_string(device_bytes(*be)) + " bytes left");
  std::string error;
  try {
    be->shutdown();
  } catch (const std::exception& e) {
    error = e.what();
  }
  check(error.empty(), where + "the back end shuts down without an error after all solves", error);
}

//---------
// Capture
//---------
// Sends what this process writes to stdout or stderr into a temporary file
// until stop(), which returns it. Nothing of the test program itself may be
// printed meanwhile: a check that fails would not be seen.
//
class Capture
{
  public:
    explicit Capture(FILE* stream) : stream_(stream), fd_(fileno(stream))
    {
      std::fflush(stream_);
      file_ = std::tmpfile();
      if (file_ == nullptr) {
        return;
      }
      saved_ = dup(fd_);
      if (saved_ < 0 || dup2(fileno(file_), fd_) < 0) {
        if (saved_ >= 0) {
          close(saved_);
          saved_ = -1;
        }
        std::fclose(file_);
        file_ = nullptr;
      }
    }

    ~Capture()
    {
      stop();
    }

    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;

    std::string stop()
    {
      std::string text;
      if (file_ == nullptr) {
        return text;
      }
      std::fflush(stream_);
      dup2(saved_, fd_);
      close(saved_);
      saved_ = -1;
      std::rewind(file_);
      char part[4096];
      size_t n = 0;
      while ((n = std::fread(part, 1, sizeof(part), file_)) > 0) {
        text.append(part, n);
      }
      std::fclose(file_);
      file_ = nullptr;
      return text;
    }

  private:
    FILE* stream_;
    int fd_;
    int saved_ = -1;
    FILE* file_ = nullptr;
};

struct Text
{
  std::string out, err;
};

//------------
// WriteWatch
//------------
// Sends what this process writes to stderr into a datagram socket until
// stop(): every write call is a message of its own there, so that stop()
// can say how many calls brought the text, and how many bytes each. A line
// that reaches stderr in several calls can be mixed with the lines of
// other processes.
//
class WriteWatch
{
  public:
    WriteWatch()
    {
      std::fflush(stderr);
      int pair[2];
      if (socketpair(AF_UNIX, SOCK_DGRAM, 0, pair) != 0) {
        return;
      }
      // A write that finds the socket full fails instead of waiting for a
      // reader that does not come before stop().
      fcntl(pair[1], F_SETFL, fcntl(pair[1], F_GETFL) | O_NONBLOCK);
      saved_ = dup(2);
      if (saved_ < 0 || dup2(pair[1], 2) < 0) {
        if (saved_ >= 0) {
          close(saved_);
          saved_ = -1;
        }
        close(pair[0]);
        close(pair[1]);
        return;
      }
      close(pair[1]);
      read_ = pair[0];
    }

    ~WriteWatch()
    {
      std::string text, bytes;
      stop(text, bytes);
    }

    WriteWatch(const WriteWatch&) = delete;
    WriteWatch& operator=(const WriteWatch&) = delete;

    bool watching() const
    {
      return read_ >= 0;
    }

    // Whether anything has reached stderr since the watch began. What a
    // program has left in a buffer of the stream has not: nothing is
    // flushed here.
    bool written() const
    {
      if (read_ < 0) {
        return false;
      }
      struct pollfd waiting = {read_, POLLIN, 0};
      return poll(&waiting, 1, 0) == 1 && (waiting.revents & POLLIN) != 0;
    }

    // Ends the watch; returns the number of write calls, their text and
    // the bytes of each call, as "128 + 20".
    int stop(std::string& text, std::string& bytes)
    {
      if (read_ < 0) {
        return -1;
      }
      std::fflush(stderr);
      dup2(saved_, 2);
      close(saved_);
      saved_ = -1;
      int writes = 0;
      std::vector<char> part(1 << 16);
      for (;;) {
        const ssize_t n = recv(read_, part.data(), part.size(), MSG_DONTWAIT);
        if (n < 0) {
          break;
        }
        text.append(part.data(), static_cast<size_t>(n));
        bytes += (writes > 0 ? " + " : "") + std::to_string(n);
        writes++;
      }
      close(read_);
      read_ = -1;
      return writes;
    }

  private:
    int saved_ = -1;
    int read_ = -1;
};

// The watch of captured_writes() while its fn() runs, for a test that has
// to know in the middle of fn() whether stderr was written to.
const WriteWatch* running_watch = nullptr;

// How a text reached stderr: the number of write calls (-1 if stderr could
// not be watched) and the bytes of each call. Pieces of 128 bytes are what
// glibc makes of a formatted print to a stream without a buffer; pieces of
// another fixed size point at a buffer that somebody gave stderr.
struct Writes
{
  int calls = -1;
  std::string bytes;

  std::string text() const
  {
    return calls == 0 ? std::string("no write call") : std::to_string(calls) + " write call(s) of " + bytes + " bytes";
  }
};

// What fn() writes to stdout and stderr of this process, and in 'writes'
// how the text of stderr arrived (calls is -1 if stderr cannot be watched
// that way; its text is then read back from a file).
template <class F>
Text captured_writes(const F& fn, Writes& writes)
{
  Text text;
  writes = Writes();
  Capture out(stdout);
  {
    WriteWatch watch;
    if (watch.watching()) {
      running_watch = &watch;
      try {
        fn();
      } catch (...) {
        running_watch = nullptr;
        throw;
      }
      running_watch = nullptr;
      writes.calls = watch.stop(text.err, writes.bytes);
      text.out = out.stop();
      return text;
    }
  }
  Capture err(stderr);
  fn();
  text.err = err.stop();
  text.out = out.stop();
  return text;
}

// What fn() writes to stdout and stderr of this process.
template <class F>
Text captured(const F& fn)
{
  Text text;
  Capture out(stdout), err(stderr);
  fn();
  text.err = err.stop();
  text.out = out.stop();
  return text;
}

int count_lines(const std::string& text, const std::string& part);

// The lines in which process 0 says which process has which device; there
// are none with the host back end, which has no device.
const char* const device_line = "[fsils_dev] On ";

// Number of lines of 'text' other than those.
int count_other_lines(const std::string& text)
{
  return count_lines(text, "") - count_lines(text, device_line);
}

// Number of lines of 'text' that contain 'part'.
int count_lines(const std::string& text, const std::string& part)
{
  int count = 0;
  size_t begin = 0;
  while (begin < text.size()) {
    size_t end = text.find('\n', begin);
    if (end == std::string::npos) {
      end = text.size();
    }
    if (text.substr(begin, end - begin).find(part) != std::string::npos) {
      count++;
    }
    begin = end + 1;
  }
  return count;
}

// The text in one line, for the detail of a check.
std::string one_line(std::string text)
{
  std::replace(text.begin(), text.end(), '\n', '|');
  return text;
}

//------------
// FailingNew
//------------
// Makes allocations of C++ fail on this process while it lives: the one
// with the given number, counted from 0, or that one and every one after
// it. The allocation function of the whole test program is defined at the
// end of this file and asks new_has_to_fail().
//
long new_countdown = -1;    // allocations before the one that fails; < 0: none fails
bool new_fails_on = false;  // those after it fail too
int new_failures = 0;       // allocations that failed since the last FailingNew began

bool new_has_to_fail()
{
  if (new_countdown < 0) {
    return false;
  }
  if (new_countdown > 0) {
    new_countdown--;
    return false;
  }
  if (!new_fails_on) {
    new_countdown = -1;
  }
  new_failures++;
  return true;
}

class FailingNew
{
  public:
    FailingNew(const long at, const bool on)
    {
      new_failures = 0;
      new_fails_on = on;
      new_countdown = at;
    }

    ~FailingNew()
    {
      new_countdown = -1;
      new_fails_on = false;
    }

    FailingNew(const FailingNew&) = delete;
    FailingNew& operator=(const FailingNew&) = delete;
};

//----------------------
// test_release_failure
//----------------------
// A device copy that cannot be released when it is destroyed: the back end
// was shut down first. A destructor does not throw; it writes one line to
// stderr, which names the process as every error of the device solver does.
// Neither does it throw when memory runs out while it does so.
//
void test_release_failure(const std::vector<Mesh>& meshes)
{
  const std::string where = "[a device copy that cannot be released, " + args.backend + "] ";
  const Text probe = captured([] { std::fprintf(stderr, "probe\n"); });
  if (probe.err != "probe\n") {
    not_run(where + "the line a System writes when it is destroyed and cannot release its copy",
        "stderr of this process cannot be sent to a temporary file");
    return;
  }

  std::unique_ptr<fsils_dev::Backend> be = make_backend(false, false);
  fsils_dev::SolverOptions options;
  options.orth = fsils_dev::Orthogonalisation::mgs;
  std::unique_ptr<fsils_dev::Solver> solver(new fsils_dev::Solver(*be, options));

  Problem p(meshes[mesh_slabs], 4);
  make_faces(p, 3, 3, false);
  const Case c = make_case("", true, 0.0, 0.0, 2, 3, res_all, 2, false);
  couple(p, c.res);
  scale_faces(p, 3);
  const Array<double> Val = matrix_values(p, 3, Family::general, c.seed);
  const Array<double> R0 = global_vector(p, 3, 40 + c.seed);
  const Outcome dev = device_solve(*solver, p, 3, c, Val, R0);
  check(dev.taken && solver->structure_copies() == 1, where + "a solve was taken and left one device copy of its system",
      std::to_string(solver->structure_copies()) + " copies");

  std::string error;
  try {
    be->shutdown();
  } catch (const std::exception& e) {
    error = e.what();
  }
  check(error.empty(), where + "the back end shuts down while a Solver still has a copy on it", error);

  Writes writes;
  const Text text = captured_writes([&] { solver.reset(); }, writes);
  const std::string who = "[fsils_dev] rank " + std::to_string(rank) + " of " + std::to_string(size) + " on ";
  const std::string from = ": [fsils_dev " + args.backend + "] ";
  const std::string tail = "(while a device copy of an FSILS matrix was destroyed)";
  const size_t lines = static_cast<size_t>(std::count(text.err.begin(), text.err.end(), '\n'));
  check(lines == 1 && count_lines(text.err, tail) == 1 && text.err.compare(0, who.size(), who) == 0
      && text.err.find(from) != std::string::npos && text.err.find("shut down") != std::string::npos && text.out.empty(),
      where + "a Solver that is destroyed after its back end was shut down writes one line to stderr: the process, the error "
      "of the back end, and that a device copy was being destroyed", one_line(text.err) + " / stdout: " + one_line(text.out));
  if (writes.calls < 0) {
    not_run(where + "the line reaches stderr with one write call", "stderr of this process cannot be sent to a datagram socket");
  } else {
    // The line is longer than the 128 bytes in which glibc 2.39 hands a
    // formatted line to an unbuffered stream.
    check(writes.calls == 1 && text.err.size() > 128, where + "the line, of more than 128 bytes, reaches stderr with one write call: "
        "the lines of several processes cannot be mixed", writes.text());
  }

  // The same while memory runs out: one allocation of C++ fails during the
  // destruction, or that one and all after it, for every allocation the
  // destruction makes. An exception that left the destructor would end the
  // program here. The line is said whole or, where there was no memory to
  // put it together, a line that needs none is written in its place, with
  // one write call; when only the last allocation fails, the one that
  // joins the line and its end, the two are written one after the other.
  // Every process makes the same number of tries: each one begins with a
  // solve.
  //
  // An allocation that fails inside the release itself (the back end needs
  // memory for the text of its error) is an error of the release like any
  // other: when it is the only one that fails, the line is written and
  // names std::bad_alloc.
  const std::string without_memory = "[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no "
      "text, to say which)\n";
  const int tries = 64;
  for (int mode = 0; mode < 2; mode++) {
    const bool on = (mode == 1);
    const std::string how = where + (on ? "an allocation and all after it fail" : "one allocation fails")
        + " while the copy is destroyed: ";
    std::string wrong, lastText, pattern;
    Writes lastWrites;
    int failing = 0, beyond = 0, saidNoMemory = 0, saidFixed = 0;
    for (int k = 0; k < tries; k++) {
      std::unique_ptr<fsils_dev::Backend> doomedBe = make_backend(false, false);
      std::unique_ptr<fsils_dev::Solver> doomed(new fsils_dev::Solver(*doomedBe, options));
      device_solve(*doomed, p, 3, c, Val, R0);
      doomedBe->shutdown();
      Writes w;
      int failures = 0;
      // An exception that leaves the destructor ends the program: say first where it is.
      doing(how + "allocation " + std::to_string(k) + " of the destruction fails");
      const Text t = captured_writes([&] {
        const FailingNew memory(k, on);
        doomed.reset();
        failures = new_failures;
      }, w);
      doing("");
      const bool whole = std::count(t.err.begin(), t.err.end(), '\n') == 1 && t.err.compare(0, who.size(), who) == 0
          && t.err.size() > tail.size() && t.err.compare(t.err.size() - tail.size() - 1, std::string::npos, tail + "\n") == 0;
      bool good = t.out.empty();
      if (failures == 0) {
        // Beyond the last allocation: the line of the test above.
        beyond++;
        good = good && whole && t.err.find("shut down") != std::string::npos && (w.calls < 0 || w.calls == 1);
      } else {
        failing++;
        const bool fixed = (t.err == without_memory);
        good = good && beyond == 0 && (whole || fixed) && (w.calls < 0 || w.calls <= (fixed ? 1 : 2));
        if (whole && t.err.find(": std::bad_alloc " + tail) != std::string::npos) {
          saidNoMemory++;
        }
        saidFixed += fixed ? 1 : 0;
        pattern += fixed ? 'f' : t.err.empty() ? '-' : (t.err.find("std::bad_alloc") != std::string::npos ? 'm' : 's');
        lastText = t.err;
        lastWrites = w;
      }
      if (!good && wrong.empty()) {
        wrong = "allocation " + std::to_string(k) + " (" + std::to_string(failures) + " failed): " + one_line(t.err) + " / stdout: "
            + one_line(t.out) + " / " + w.text();
      }
    }
    check(wrong.empty(), how + "the destructor does not throw, and stderr gets the whole line or, with one write call, the line "
        "that needs no memory", wrong);
    check(saidFixed > 0, how + "where the line cannot be put together, the line that needs no memory is written in its place",
        "per allocation that failed (f: the line that needs no memory, m: a line with std::bad_alloc, s: another line, -: nothing): " + pattern);
    check(failing > 0 && beyond > 0, how + "the tries reach every allocation of the destruction, and go beyond the last",
        std::to_string(failing) + " tries with a failure, " + std::to_string(beyond) + " without, of " + std::to_string(tries));
    if (!on) {
      check(saidNoMemory > 0, how + "when it is one of the release itself, the line is written and names std::bad_alloc as the error "
          "of the release", "per allocation that failed (f: the line that needs no memory, m: a line with std::bad_alloc, s: another "
          "line, -: nothing): " + pattern);
    }
    const bool lastWhole = !lastText.empty() && lastText.back() == '\n' && lastText.compare(0, who.size(), who) == 0
        && lastText.find("shut down") != std::string::npos;
    if (lastWrites.calls < 0) {
      check(lastWhole, how + "when it is the last allocation, the one for the line with its end, the line is still written", one_line(lastText));
    } else {
      check(lastWhole && lastWrites.calls == 2 && lastWrites.bytes == std::to_string(lastText.size() - 1) + " + 1",
          how + "when it is the last allocation, the one for the line with its end, the line is still written: the text and "
          "the end of the line one after the other", one_line(lastText) + " / " + lastWrites.text());
    }
  }
}

//----------
// switches
//----------
// The environment switches of the device solver.
//
const char* const switch_names[] = {"SV_FSILS_DEVICE", "SV_FSILS_DEVICE_ORTH", "SV_FSILS_DEVICE_REDUCE", "SV_FSILS_DEVICE_SYNC",
    "SV_FSILS_DEVICE_ID", "SV_FSILS_DEVICE_PROFILE"};

// All switches unset, then those given as "NAME=value" set.
void set_switches(const std::vector<std::string>& assignments)
{
  for (const char* name : switch_names) {
    unsetenv(name);
  }
  for (const std::string& a : assignments) {
    const size_t eq = a.find('=');
    setenv(a.substr(0, eq).c_str(), a.substr(eq + 1).c_str(), 1);
  }
}

std::string join(const std::vector<std::string>& assignments)
{
  std::string text;
  for (const std::string& a : assignments) {
    text += (text.empty() ? "" : " ") + a;
  }
  return text.empty() ? "no switch set" : text;
}

// The switches as the test program found them; put back at the end.
class SavedSwitches
{
  public:
    SavedSwitches()
    {
      for (const char* name : switch_names) {
        const char* value = std::getenv(name);
        if (value != nullptr) {
          saved_.push_back(std::string(name) + "=" + value);
        }
      }
    }

    ~SavedSwitches()
    {
      set_switches(saved_);
    }

  private:
    std::vector<std::string> saved_;
};

//---------
// Request
//---------
// One call of fsils_solve.
//
struct Request
{
  LinearSolverType type = LinearSolverType::LS_TYPE_GMRES;
  int dof = 3;
  Case c;                   // limits, faces and seed; the matrix is symmetric for CG
  bool unitSystem = false;  // the matrix 4 I and a right-hand side with one entry 1
};

Request make_request(const std::string& name, const LinearSolverType type, const int dof, const int mItr, const int sD,
    const Resistances& res, const std::uint64_t seed)
{
  Request q;
  q.type = type;
  q.dof = dof;
  q.c = make_case(name, type != LinearSolverType::LS_TYPE_CG, 1.0e-5, 1.0e-14, mItr, sD, res, seed, true);
  return q;
}

// The request as it is where the test is deep; elsewhere with limits that
// end the solve after a few steps, whatever its residual is by then.
Request at_depth(Request q, const int mItr, const int sD)
{
  if (!deep) {
    q.c.relTol = 0.0;
    q.c.absTol = 0.0;
    q.c.mItr = mItr;
    q.c.sD = sD;
    q.c.success = false;
    q.c.sameSteps = true;
  }
  return q;
}

// What the caller of fsils_solve passes: values in its own numbering.
void request_data(const Problem& p, const Request& q, Array<double>& Val, Array<double>& Ri)
{
  Ri.resize(q.dof, p.part.nNo());
  if (q.unitSystem) {
    Val = diagonal_values(p, q.dof, 4.0);
    for (int a = 0; a < p.part.nNo(); a++) {
      if (p.part.gnode[a] == 0) {
        Ri(0, a) = 1.0;
      }
    }
    return;
  }
  Val = matrix_values(p, q.dof, q.c.gmres ? Family::general : Family::spd, q.c.seed);
  for (int a = 0; a < p.part.nNo(); a++) {
    for (int i = 0; i < q.dof; i++) {
      Ri(i, a) = q.c.rhsScale
          * dyadic(key(seeded(60 + q.c.seed), static_cast<std::uint64_t>(p.part.gnode[a]), static_cast<std::uint64_t>(i)));
    }
  }
}

//------------------
// call_fsils_solve
//------------------
// fsils_solve as a solver calls it, with the diagonal preconditioner. The
// device solver takes the solve or not, as its switches say.
//
Outcome call_fsils_solve(Problem& p, const Request& q)
{
  Outcome out;
  FSILS_lsType ls;
  fsils_ls_create(ls, q.type, q.c.relTol, q.c.absTol, q.c.mItr, q.c.sD);

  // fsils_ls_create reads a limit of 0 as 'not given', and leaves what the
  // solvers write unset: as in make_ls, values no solver leaves there.
  ls.RI.mItr = q.c.mItr;
  ls.RI.sD = q.c.sD;
  ls.RI.itr = itr_unset;
  ls.RI.success = true;
  ls.RI.iNorm = iNorm_unset;
  ls.RI.fNorm = fNorm_unset;
  ls.RI.dB = dB_unset;
  ls.RI.callD = callD_unset;

  Array<double> Val, Ri;
  request_data(p, q, Val, Ri);
  Vector<int> incL(p.lhs.nFaces);
  Vector<double> res(p.lhs.nFaces);
  for (int faIn = 0; faIn < p.lhs.nFaces; faIn++) {
    incL(faIn) = 1;
    res(faIn) = q.c.res[faIn];
  }
  mark_nS(p);
  try {
    const MpiRecord record(out.calls);
    fsils_solve(p.lhs, ls, q.dof, Ri, Val, consts::PreconditionerType::PREC_FSILS, incL, res);
  } catch (const fsils_dev::SolverError& e) {
    out.error = e.what();
    out.solverError = true;
  } catch (const std::runtime_error& e) {
    out.error = e.what();
  }
  out.take(ls.RI, Ri, p);
  return out;
}

//-----------------
// reference_solve
//-----------------
// What fsils_solve does for GMRES and CG with 3 or 4 unknowns per node,
// written out with the CPU solver called directly: the result fsils_solve
// has to give whether or not the device layer is there.
//
Outcome reference_solve(Problem& p, const Request& q)
{
  Outcome out;
  Array<double> Val, Ri;
  request_data(p, q, Val, Ri);
  couple(p, q.c.res);

  const int nNo = p.lhs.nNo;
  Array<double> R(q.dof, nNo), Wc(q.dof, nNo);
  for (int a = 0; a < nNo; a++) {
    for (int i = 0; i < q.dof; i++) {
      R(i, p.lhs.map(a)) = Ri(i, a);
    }
  }
  std::unique_ptr<MpiRecord> record(new MpiRecord(out.calls));
  precond::precond_diag(p.lhs, p.lhs.rowPtr, p.lhs.colPtr, p.lhs.diagPtr, q.dof, Val, R, Wc);
  out.solverAt = out.calls.size();

  FSILS_subLsType ls = make_ls(q.c.relTol, q.c.absTol, q.c.mItr, q.c.sD);
  mark_nS(p);
  try {
    if (q.type == LinearSolverType::LS_TYPE_GMRES) {
      gmres::gmres_v(p.lhs, ls, q.dof, Val, R);
    } else {
      cgrad::cgrad_v(p.lhs, ls, q.dof, Val, R);
    }
  } catch (const std::runtime_error& e) {
    out.error = e.what();
  }
  record.reset();
  for (int a = 0; a < nNo; a++) {
    for (int i = 0; i < q.dof; i++) {
      Ri(i, a) = Wc(i, p.lhs.map(a)) * R(i, p.lhs.map(a));
    }
  }
  out.take(ls, Ri, p);
  return out;
}

// The calls and seconds of one line of the profile that finalize() prints;
// false if the line is not there.
bool profile_line(const std::string& text, const std::string& name, long& calls, double& own, double& most)
{
  const std::string start = "[fsils_dev]   " + name + " ";
  const size_t at = text.find(start);
  if (at == std::string::npos) {
    return false;
  }
  return std::sscanf(text.c_str() + at + start.size(), "%ld calls %lf s [%lf s]", &calls, &own, &most) == 3;
}

//---------------
// test_dispatch
//---------------
// The way FSILS reaches the device solver: fsils_solve with the environment
// switches, and fsils_lhs_create/fsils_lhs_free with their calls of
// invalidate. finalize() ends every group of solves, so that the next group
// reads the switches again; what the device solver prints is taken from
// stdout and stderr of every process.
//
void test_dispatch(const std::vector<Mesh>& meshes)
{
  const std::string device = args.backend;
  const bool host = (device == "host");
  const bool exactMgs = host && !fsils_fused;
  const std::string on = "SV_FSILS_DEVICE=" + device;
  const std::vector<std::string> good = {on, "SV_FSILS_DEVICE_ORTH=mgs"};
  const std::string who = "[fsils_dev] rank " + std::to_string(rank) + " of " + std::to_string(size);

  const SavedSwitches saved;
  fsils_dev::finalize();

  // Can the output of this process be read back?
  const Text probe = captured([] {
    std::printf("probe\n");
    std::fprintf(stderr, "probe\n");
  });
  const bool reads = (probe.out == "probe\n" && probe.err == "probe\n");
  if (!reads) {
    not_run("[switches] the lines the device solver prints", "stdout and stderr of this process cannot be sent to a temporary file");
  }

  Problem p(meshes[mesh_quadrants], 4);
  make_faces(p, 3, 3, false);

  // What this process gives the others of its node as the list of the
  // devices it can see, and what process 0 has to say about the devices of
  // all processes: both from the pieces the solver layer uses. And the two
  // parts of the line of a CUDA back end that do not change between two back
  // ends of one process: its device, and the place of the process on its
  // node (the test program found its place as the solver layer does).
  std::string visible, devicesText, ownDevice, ownPlace;
  {
    std::string device, problem;
    try {
      if (!host) {
        visible = fsils_dev::cuda_visible_devices();
      }
      const std::unique_ptr<fsils_dev::Backend> own = make_backend(false, false);
      device = own->device();
      if (!host) {
        const std::string line = own->describe();
        const size_t bracket = line.find("), ");
        const size_t place = line.find(", local rank ");
        const size_t end = line.find(" on the node)");
        if (bracket != std::string::npos && place != std::string::npos && end != std::string::npos && bracket < place && place < end) {
          ownDevice = line.substr(0, bracket + 3);
          ownPlace = line.substr(place, end + 13 - place);
        } else {
          problem = "the line of the CUDA back end has not the form 'CUDA device I of N (...), ..., local rank R of M ... (K on the node)': " + line;
        }
      }
    } catch (const std::exception& e) {
      problem = e.what();
    }
    check(problem.empty(), "[switches] the devices this process can see and the device of its back end can be asked for", problem);
    char node[MPI_MAX_PROCESSOR_NAME + 1];
    int length = 0;
    MPI_Get_processor_name(node, &length);
    node[length] = '\0';
    devicesText = fsils_dev::devices_of_processes(p.lhs.commu.comm, node, device);
  }

  const Request gmres3 = at_depth(make_request("GMRES, 3 unknowns per node, three coupled faces", LinearSolverType::LS_TYPE_GMRES, 3, 100, 10, res_all, 31), 2, 4);
  const Request gmres4 = at_depth(make_request("GMRES, 4 unknowns per node, two coupled faces", LinearSolverType::LS_TYPE_GMRES, 4, 5, 50, res_two, 32), 1, 6);
  const Request cg3 = at_depth(make_request("CG, 3 unknowns per node", LinearSolverType::LS_TYPE_CG, 3, 300, 0, res_none, 33), 5, 0);
  const Request cg4 = at_depth(make_request("CG, 4 unknowns per node", LinearSolverType::LS_TYPE_CG, 4, 300, 0, res_all, 34), 4, 0);
  const Request again3 = at_depth(make_request("GMRES, 3 unknowns per node, other values, no face coupled", LinearSolverType::LS_TYPE_GMRES, 3, 100, 10, res_none, 35), 2, 3);
  const Request bicgs3 = at_depth(make_request("BICGS, 3 unknowns per node", LinearSolverType::LS_TYPE_BICGS, 3, 100, 0, res_none, 36), 3, 0);
  const Request gmres2 = at_depth(make_request("GMRES, 2 unknowns per node", LinearSolverType::LS_TYPE_GMRES, 2, 100, 10, res_none, 37), 1, 3);
  const Request gmres1 = at_depth(make_request("GMRES, 1 unknown per node", LinearSolverType::LS_TYPE_GMRES, 1, 100, 10, res_none, 38), 1, 3);
  const Request cg1 = at_depth(make_request("CG, 1 unknown per node", LinearSolverType::LS_TYPE_CG, 1, 300, 0, res_none, 39), 3, 0);
  Request krylov0 = make_request("GMRES with a Krylov space of dimension 0", LinearSolverType::LS_TYPE_GMRES, 3, 3, 0, res_all, 40);
  krylov0.c.success = false;

  // The solve after an error and wherever only its being done matters:
  // limits end it.
  const int quickCycles = deep ? 2 : 1, quickSteps = deep ? 4 : 3;
  Request quick3 = make_request("GMRES, 3 unknowns per node, " + std::to_string(quickCycles) + " cycle(s) of " + std::to_string(quickSteps)
      + " steps, three coupled faces", LinearSolverType::LS_TYPE_GMRES, 3, quickCycles, quickSteps, res_all, 48);
  quick3.c.relTol = 1.0e-13;
  quick3.c.success = false;
  quick3.c.sameSteps = true;
  Request unit = make_request("GMRES whose restart finds a residual of exactly 0", LinearSolverType::LS_TYPE_GMRES, 3, 3, 1, res_none, 41);
  unit.unitSystem = true;
  unit.c.relTol = 0.0;
  unit.c.absTol = 0.0;

  // The solves the device takes, and those it leaves to the CPU solver,
  // each with the words finalize() and process 0 use for it.
  const std::vector<Request> taken = {gmres3, gmres4, cg3, cg4, again3};
  const std::vector<Request> left = {bicgs3, bicgs3, gmres2, gmres1, cg1, krylov0};
  const std::vector<std::string> reasons = {"the BICGS solver", "GMRES with 2 unknown(s) per node", "GMRES with 1 unknown(s) per node",
      "CG with 1 unknown(s) per node", "GMRES with a Krylov space of dimension 0", "the NS solver", "CG with 2 unknown(s) per node"};

  // The references: by hand for what the device takes, and FSILS with the
  // device solver switched off for the rest.
  const Outcome quickRef = reference_solve(p, quick3);
  std::vector<Outcome> takenRef, leftRef;
  for (const Request& q : taken) {
    takenRef.push_back(reference_solve(p, q));
  }

  // The MPI calls of fsils_solve. Without the device solver they are those
  // of the preconditioner and the Krylov solver, as in 'ref'. The device
  // layer adds, between the two: at the first solve after finalize() one
  // reduction of 12 ints, in which the processes compare their switches (also
  // when no device is asked for: a process cannot know that of the others);
  // when it starts its back end, the calls with which a process finds its
  // place among the processes of its node that see the same devices (the
  // node is split off, the lengths of the lists of visible devices and then
  // the lists go to all its processes, the communicator is freed) and the
  // one with which process 0 learns the device of every process (the name
  // of a node as long as MPI allows and 96 characters for the device); and
  // for GMRES with a coupled face the reduction of gmres_v
  // (agreement_on_faces).
  const MPI_Comm comm = p.lhs.commu.comm;
  const auto calls_with_layer = [&](const Outcome& ref, const bool first, const bool starts, const bool gmres) {
    const auto solver = ref.calls.begin() + static_cast<std::ptrdiff_t>(ref.solverAt);
    MpiCalls all(ref.calls.begin(), solver);
    if (first && size > 1) {
      all.push_back(reduction(12, MPI_INT, MPI_MIN, comm));
    }
    if (starts) {
      all.push_back(plain_call("MPI_Comm_split_type", comm));
      all.push_back(gathering("MPI_Allgather", 1, MPI_INT, -1, node_comm));
      all.push_back(gathering("MPI_Allgatherv", visible.size(), MPI_CHAR, -1, node_comm));
      all.push_back(plain_call("MPI_Comm_free", node_comm));
      all.push_back(gathering("MPI_Gather", MPI_MAX_PROCESSOR_NAME + 97, MPI_CHAR, 0, comm));
    }
    if (gmres && ref.coupled && size > 1) {
      all.push_back(reduction(1, MPI_INT, MPI_MAX, comm));
    }
    all.insert(all.end(), solver, ref.calls.end());
    return all;
  };
  const std::string compared = "one MPI_Allreduce of 12 ints in which the processes compare their switches";

  // 1. No switch set: FSILS as without the device layer, and no output.
  {
    set_switches({});
    std::vector<Outcome> got;
    const Text text = captured([&] {
      for (const Request& q : taken) {
        got.push_back(call_fsils_solve(p, q));
      }
      for (const Request& q : left) {
        leftRef.push_back(call_fsils_solve(p, q));
      }
      fsils_dev::finalize();
    });
    for (size_t k = 0; k < taken.size(); k++) {
      compare("[switches: none set] " + taken[k].c.name + ": fsils_solve against its steps written out with the CPU solver", takenRef[k], got[k], true, taken[k].c);
      check_calls(calls_with_layer(takenRef[k], k == 0, false, false), got[k].calls, "[switches: none set] " + taken[k].c.name
          + ": fsils_solve makes the MPI calls of the preconditioner and the CPU solver" + ((k == 0) ? ", and before its first solve " + compared : ""));
    }
    for (size_t k = 0; k < left.size(); k++) {
      check(leftRef[k].error.empty() && leftRef[k].success == left[k].c.success, "[switches: none set] " + left[k].c.name
          + ": FSILS itself solves the case as intended", leftRef[k].error + " " + leftRef[k].summary());
    }
    if (reads) {
      check(text.out.empty() && text.err.empty(), "[switches: none set] fsils_solve and finalize print nothing", one_line(text.out + text.err));
    }
  }

  // 2. SV_FSILS_DEVICE=off: the other switches are not even looked at.
  {
    const std::vector<std::string> off = {"SV_FSILS_DEVICE=off", "SV_FSILS_DEVICE_ORTH=bogus", "SV_FSILS_DEVICE_REDUCE=bogus",
        "SV_FSILS_DEVICE_SYNC=bogus", "SV_FSILS_DEVICE_ID=bogus", "SV_FSILS_DEVICE_PROFILE=bogus"};
    set_switches(off);
    std::vector<Outcome> got;
    const Text text = captured([&] {
      for (const Request& q : taken) {
        got.push_back(call_fsils_solve(p, q));
      }
      fsils_dev::finalize();
    });
    for (size_t k = 0; k < taken.size(); k++) {
      compare("[switches: " + join(off) + "] " + taken[k].c.name + ": fsils_solve against its steps written out with the CPU solver",
          takenRef[k], got[k], true, taken[k].c);
      check_calls(calls_with_layer(takenRef[k], k == 0, false, false), got[k].calls, "[switches: " + join(off) + "] " + taken[k].c.name
          + ": fsils_solve makes the MPI calls of the preconditioner and the CPU solver" + ((k == 0) ? ", and before its first solve " + compared : ""));
    }
    if (reads) {
      check(text.out.empty() && text.err.empty(), "[switches: " + join(off) + "] fsils_solve and finalize print nothing", one_line(text.out + text.err));
    }
  }

  // 3. The device with mgs: the bits of the CPU solver for what the device
  // takes; the rest is left to the CPU solver, said once per reason by
  // process 0 and counted by finalize().
  {
    set_switches(good);
    const std::string name = "[switches: " + join(good) + "] ";
    std::vector<Outcome> gotTaken, gotLeft;
    std::vector<bool> untouched;
    long nLeft = 0;

    // fsils_dev::solve called as fsils_solve calls it, for a solve it does
    // not take: false, and nothing changed.
    const auto direct = [&](const int type, const int dof) {
      FSILS_lsType ls;
      fsils_ls_create(ls, LinearSolverType::LS_TYPE_GMRES, 1.0e-8, 1.0e-14, 50, 10);
      ls.LS_type = static_cast<LinearSolverType>(type);
      ls.RI.itr = -5;
      ls.RI.fNorm = -5.0;
      const Array<double> Val = matrix_values(p, dof, Family::general, 42);
      const Array<double> R0 = global_vector(p, dof, 82);
      Array<double> R = R0;
      mark_nS(p);
      const bool on_device = fsils_dev::solve(p.lhs, ls, dof, Val, R);
      bool same = !on_device && ls.RI.itr == -5 && ls.RI.fNorm == -5.0
          && bit_differences(R.data(), R0.data(), static_cast<size_t>(R.size())) == 0;
      for (const double nS : read_nS(p)) {
        same = same && (nS == nS_mark);
      }
      untouched.push_back(same);
    };

    const Text text = captured([&] {
      for (const Request& q : taken) {
        gotTaken.push_back(call_fsils_solve(p, q));
      }
      for (const Request& q : left) {
        gotLeft.push_back(call_fsils_solve(p, q));
        nLeft++;
      }
      direct(static_cast<int>(LinearSolverType::LS_TYPE_NS), 4);
      direct(static_cast<int>(LinearSolverType::LS_TYPE_NS), 3);
      direct(static_cast<int>(LinearSolverType::LS_TYPE_BICGS), 4);
      direct(static_cast<int>(LinearSolverType::LS_TYPE_GMRES), 2);
      direct(static_cast<int>(LinearSolverType::LS_TYPE_CG), 2);
      nLeft += 5;
      // A solver type FSILS does not have (its types are 795 to 798; 0
      // is a value the type can hold): fsils_solve reports it, the device
      // solver neither takes nor counts it.
      direct(0, 3);
      fsils_dev::finalize();
    });

    for (size_t k = 0; k < taken.size(); k++) {
      compare(name + taken[k].c.name + ": fsils_solve on the device against the CPU solver", takenRef[k], gotTaken[k], exactMgs, taken[k].c);
      if (exactMgs || taken[k].c.sameSteps) {
        check_calls(calls_with_layer(takenRef[k], k == 0, k == 0, taken[k].c.gmres), gotTaken[k].calls, name + taken[k].c.name
            + ": fsils_solve on the device makes the MPI calls of the preconditioner and the CPU solver" + ((k == 0) ? ", and before its first solve "
            + compared + " and the two calls with which a process finds its place on its node" : "")
            + ((taken[k].c.gmres && takenRef[k].coupled) ? "; one MPI_Allreduce of an int for the coupled faces" : ""));
      }
    }
    for (size_t k = 0; k < left.size(); k++) {
      compare(name + left[k].c.name + ": fsils_solve, left to the CPU solver, against FSILS with the device switched off",
          leftRef[k], gotLeft[k], true, left[k].c);
      check_calls(leftRef[k].calls, gotLeft[k].calls, name + left[k].c.name + ": fsils_solve, left to the CPU solver, makes the MPI calls of "
          "FSILS with the device switched off");
    }
    const char* const directName[] = {"the NS solver with 4 unknowns per node", "the NS solver with 3 unknowns per node",
        "the BICGS solver with 4 unknowns per node", "GMRES with 2 unknowns per node", "CG with 2 unknowns per node",
        "a solver type FSILS does not have"};
    for (size_t k = 0; k < untouched.size(); k++) {
      check(untouched[k], name + "fsils_dev::solve for " + directName[k] + " returns false and has changed neither the right-hand side nor ls nor face.nS");
    }

    if (reads) {
      const std::string all = one_line(text.out);
      if (rank == 0) {
        const std::string first = "[fsils_dev] GMRES and CG of FSILS run on a device. Process 0 of " + std::to_string(size) + ": ";
        check(count_lines(text.out, first) == 1 && count_lines(text.out, "; orthogonalisation mgs") == 1
            && count_lines(text.out, "run on a device") == 1, name + "process 0 says once, at the first solve, that the solvers run on a device, "
            "with the number of processes and the orthogonalisation", all);
        if (host) {
          check(count_lines(text.out, "host back end (a CPU standing in for a device), reductions in the order of FSILS; device memory in use:") == 2,
              name + "the first line and the summary of process 0 name the host back end and the order of FSILS", all);
        } else {
          // The solver layer has to tell its back end the place of the
          // process as the test program found it: among the processes of
          // the node that see the same devices, and how many the node has.
          check(!ownDevice.empty() && text.out.find(first + ownDevice) != std::string::npos
              && count_lines(text.out, ownPlace + "; device memory in use:") == 2,
              name + "the first line and the summary of process 0 name its CUDA device and its place among the processes of its node",
              all + " / expected: " + first + ownDevice + " ..." + ownPlace);
        }
        for (const std::string& reason : reasons) {
          check(count_lines(text.out, "[fsils_dev] not on the device: " + reason + ". Such solves use the CPU solver of FSILS (said once).") == 1,
              name + "process 0 says once that solves stay on the CPU for the reason '" + reason + "'", all);
        }
        const std::string summary = "[fsils_dev] 5 solve(s) on the device (3 GMRES, 2 CG), " + std::to_string(nLeft)
            + " left to the CPU solver; the structure of a matrix was sent 2 time(s). ";
        check(count_lines(text.out, summary) == 1, name + "finalize: process 0 prints '" + summary + "'", all);
        check(count_lines(text.out, "[fsils_dev]") - count_lines(text.out, device_line) == 2 + static_cast<int>(reasons.size())
            && count_other_lines(text.out) == 2 + static_cast<int>(reasons.size()),
            name + "process 0 prints these lines and, but for the devices of the processes, no others (no profile was asked for)", all);
        // Which process has which device: said right after the first line,
        // and not at all by the host back end, which has none.
        check(text.out.find("; orthogonalisation mgs\n" + devicesText) != std::string::npos
            && count_lines(text.out, device_line) == count_lines(devicesText, device_line) && (!host || devicesText.empty())
            && (host || !devicesText.empty()),
            name + (host ? "process 0 prints no line about devices: the host back end has none" : "after its first line process 0 "
            "says which process has which device, node by node"), all + " / expected after the first line: " + one_line(devicesText));
      } else {
        check(text.out.empty(), name + "a process other than 0 prints nothing", all);
      }
      check(text.err.empty(), name + "nothing is written to stderr", one_line(text.err));
    }

    const Text more = captured([&] {
      fsils_dev::finalize();
      fsils_dev::finalize();
    });
    if (reads) {
      check(more.out.empty() && more.err.empty(), name + "finalize called again, twice, prints nothing", one_line(more.out + more.err));
    }
  }

  // Solves under switches, finalize() included; what was printed is
  // returned, and the MPI calls of that finalize() are in finalizeCalls.
  MpiCalls finalizeCalls;
  const auto run = [&](Problem& q, const std::vector<std::string>& switches, const std::vector<Request>& requests,
      std::vector<Outcome>& got) {
    set_switches(switches);
    return captured([&] {
      for (const Request& request : requests) {
        got.push_back(call_fsils_solve(q, request));
      }
      const MpiRecord record(finalizeCalls);
      fsils_dev::finalize();
    });
  };

  // The switches are read at the first solve and kept until finalize():
  // values that would be refused, set after that solve, are not looked at.
  {
    const std::string name = "[switches: " + join(good) + ", after the first solve SV_FSILS_DEVICE=bogus] ";
    std::vector<Outcome> got;
    set_switches(good);
    const Text text = captured([&] {
      got.push_back(call_fsils_solve(p, quick3));
      set_switches({"SV_FSILS_DEVICE=bogus", "SV_FSILS_DEVICE_ORTH=bogus"});
      got.push_back(call_fsils_solve(p, quick3));
      fsils_dev::finalize();
    });
    compare(name + "the first solve against the CPU solver", quickRef, got[0], exactMgs, quick3.c);
    compare(name + "the second solve, the switches changed and not read again, against the CPU solver", quickRef, got[1], exactMgs, quick3.c);
    check_calls(calls_with_layer(quickRef, false, false, true), got[1].calls, name + "the second solve makes the MPI calls of the "
        "preconditioner and the CPU solver and one MPI_Allreduce of an int for the coupled faces: the switches are not compared again");
    if (reads) {
      check(text.err.empty() && (rank != 0 || count_lines(text.out, "[fsils_dev] 2 solve(s) on the device (2 GMRES, 0 CG), 0 left to the CPU solver") == 1),
          name + "both solves run on the device, and nothing is written to stderr", one_line(text.out + text.err));
    }
  }

  // A device solver whose first solve is one of CG says that the solvers
  // run on a device as well.
  {
    const std::string name = "[switches: " + join(good) + ", the first solve is one of CG] ";
    std::vector<Outcome> got;
    const Text text = run(p, good, {cg3}, got);
    compare(name + cg3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[2], got[0], exactMgs, cg3.c);
    if (reads) {
      check((rank == 0) ? (count_lines(text.out, "[fsils_dev] GMRES and CG of FSILS run on a device.") == 1
          && count_lines(text.out, "[fsils_dev] 1 solve(s) on the device (0 GMRES, 1 CG), 0 left to the CPU solver") == 1) : text.out.empty(),
          name + "process 0 says once that the solvers run on a device and counts the solve; the others print nothing", one_line(text.out));
    }
  }

  // 4. The device with its defaults: cgs2. CG has no orthogonalisation: on
  // the host, in the order of FSILS, it has the bits of the CPU solver
  // whatever the orthogonalisation of GMRES is.
  {
    const std::vector<std::string> switches = {on};
    const std::string name = "[switches: " + join(switches) + "] ";
    std::vector<Outcome> got;
    const Text text = run(p, switches, {gmres3, cg3}, got);
    compare(name + gmres3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[0], got[0], false, gmres3.c);
    compare(name + cg3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[2], got[1], exactMgs, cg3.c);
    if (reads && rank == 0) {
      check(count_lines(text.out, "; orthogonalisation cgs2") == 1, name + "process 0 names cgs2, the default orthogonalisation", one_line(text.out));
      if (host) {
        check(count_lines(text.out, "reductions in the order of FSILS; device memory in use:") == 2,
            name + "the host back end adds up in the order of FSILS by default", one_line(text.out));
      }
      check(count_lines(text.out, "profile of process 0") == 0, name + "no profile is printed unless asked for", one_line(text.out));
    }
    check_calls(MpiCalls(), finalizeCalls, name + "finalize makes no MPI call when no profile was asked for");
  }

  // 5. The order of a GPU, waiting after every launch, and the profile.
  {
    const std::vector<std::string> switches = {on, "SV_FSILS_DEVICE_ORTH=mgs", "SV_FSILS_DEVICE_REDUCE=grid", "SV_FSILS_DEVICE_SYNC=1",
        "SV_FSILS_DEVICE_PROFILE=1"};
    const std::string name = "[switches: " + join(switches) + "] ";
    std::vector<Outcome> got;
    const Text text = run(p, switches, {gmres3, gmres4, cg3}, got);
    compare(name + gmres3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[0], got[0], false, gmres3.c);
    compare(name + gmres4.c.name + ": fsils_solve on the device against the CPU solver", takenRef[1], got[1], false, gmres4.c);
    compare(name + cg3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[2], got[2], false, cg3.c);
    if (reads && rank == 0) {
      const std::string all = one_line(text.out);
      if (host) {
        check(count_lines(text.out, "reductions in the order of a CUDA grid; device memory in use:") == 2,
            name + "the host back end says that it adds up in the order of a CUDA grid", all);
      }
      check(count_lines(text.out, "[fsils_dev] profile of process 0, the device waiting after every launch (seconds: process 0 [largest of any process])") == 1
          && count_other_lines(text.out) == 9, name + "finalize: process 0 prints the summary, the head of the profile and its six lines", all);

      // Every step of GMRES and of CG is one product: ls.itr of them,
      // but one more for a CG that its iteration limit ended.
      const long products = got[0].itr + got[1].itr + (cg3.c.sameSteps ? cg3.c.mItr : got[2].itr);
      const char* const kinds[6] = {"products", "halo exchanges", "coupled faces", "dot products and norms", "vector updates",
          "transfers of matrices, faces and vectors"};
      const long expected[6] = {products, has_exchanges(p.lhs) ? products : 0, got[0].itr + got[1].itr, -1, -1, 4 + 4 + 3};
      for (int k = 0; k < 6; k++) {
        long calls = -1;
        double own = -1.0, most = -1.0;
        const bool found = profile_line(text.out, kinds[k], calls, own, most);
        check(found && (expected[k] < 0 ? calls > 0 : calls == expected[k]) && own >= 0.0 && most >= own - 0.0011,
            name + "finalize: the profile line '" + kinds[k] + "' has the calls of the solves ("
            + (expected[k] < 0 ? "some" : std::to_string(expected[k])) + "), seconds, and a largest value not below that of process 0", all);
      }
    }
    if (reads) {
      check(text.err.empty() && (rank == 0 || text.out.empty()), name + "only process 0 prints, and nothing goes to stderr", one_line(text.out + text.err));
    }

    // The largest seconds of any process come to process 0 in one call.
    MpiCalls collected;
    if (size > 1) {
      MpiCall call = reduction(fsils_dev::Profile::nClasses, MPI_DOUBLE, MPI_MAX, comm);
      call.name = "MPI_Reduce";
      call.peer = 0;
      collected.push_back(call);
    }
    check_calls(collected, finalizeCalls, name + "finalize: the seconds of the profile are collected in one MPI_Reduce of 6 values to process 0");
  }

  // 6. Every switch with the value that is its default, on all processes
  // and then on the odd ones only: the same settings, no error.
  for (const bool all : {true, false}) {
    std::vector<std::string> switches = {on};
    if (all || rank % 2 == 1) {
      switches = {on, "SV_FSILS_DEVICE_ORTH=cgs2", std::string("SV_FSILS_DEVICE_REDUCE=") + (host ? "serial" : "grid"),
          "SV_FSILS_DEVICE_SYNC=0", "SV_FSILS_DEVICE_PROFILE=0"};
    }
    const std::string name = std::string("[switches: every switch set to its default value, on ") + (all ? "all processes" : "the odd processes only")
        + "; here: " + join(switches) + "] ";
    std::vector<Outcome> got;
    const Text text = run(p, switches, {gmres3, cg3}, got);
    compare(name + gmres3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[0], got[0], false, gmres3.c);
    compare(name + cg3.c.name + ": fsils_solve on the device against the CPU solver", takenRef[2], got[1], exactMgs, cg3.c);
    if (reads && rank == 0) {
      check(count_lines(text.out, "; orthogonalisation cgs2") == 1 && count_lines(text.out, "profile of process 0") == 0,
          name + "process 0 names cgs2 and prints no profile", one_line(text.out));
      if (host) {
        check(count_lines(text.out, "reductions in the order of FSILS; device memory in use:") == 2,
            name + "the host back end adds up in the order of FSILS", one_line(text.out));
      }
    }
  }

  // fsils_solve under 'switches' has to end, on this process, with an
  // error that names the process and has every part of 'parts'; its text
  // has to be on stderr. The next solve, with good switches, has to work:
  // without finalize() where the switches themselves were refused.
  //
  // 'when' is when this process has to write the line of the error. A
  // process that cannot read its own switches writes it before it compares
  // them with those of the others (the MPI_Allreduce of 12 MPI_INT with
  // MPI_MIN): the others end the run as soon as they know, and a launcher
  // may then stop this process before it has said what only it can say.
  // Every other error is found after the comparison.
  enum When { before, after };
  bool unwatched = false;  // said once that the write calls cannot be counted
  const auto expect_error = [&](const std::vector<std::string>& switches, const std::string& parts, const std::string& what,
      const bool finalizeFirst, const When when) {
    const std::string name = "[switches: " + what + "; here: " + join(switches) + "] ";
    set_switches(switches);
    Outcome failed;
    Writes writes;
    int comparisons = 0;
    bool saidBefore = false;
    at_mpi_call = [&](const MpiCall& call) {
      if (std::strcmp(call.name, "MPI_Allreduce") == 0 && call.count == 12 && call.type == MPI_INT && call.op == MPI_MIN) {
        if (comparisons++ == 0) {
          saidBefore = running_watch != nullptr && running_watch->written();
        }
      }
    };
    const Text text = captured_writes([&] { failed = call_fsils_solve(p, gmres3); }, writes);
    at_mpi_call = nullptr;
    check_throws([&] {
      if (!failed.error.empty()) {
        throw std::runtime_error(failed.error);
      }
    }, who + "|" + parts, name + "fsils_solve ends with an error that names this process and the reason");
    if (reads) {
      check(!failed.error.empty() && text.err == failed.error + "\n" && text.out.empty(),
          name + "the text of the error, and nothing else, is written to stderr of this process", one_line(text.err + text.out));
      if (writes.calls >= 0) {
        check(writes.calls == 1, name + "the line of the error reaches stderr with one write call", writes.text());
        if (size > 1) {
          check(comparisons == 1 && saidBefore == (when == before), name + (when == before ? "this process, which cannot read "
              "its own switches, has written its line when it compares them with those of the others" : "this process has "
              "written nothing when it compares its switches with those of the others: the error is found after that"),
              (comparisons == 0) ? std::string("the switches were not compared at all") : std::to_string(comparisons)
              + " comparison(s), " + (saidBefore ? "a line" : "nothing") + " written before the first");
        }
      } else if (!unwatched) {
        unwatched = true;
        not_run("[switches] the line of an error of fsils_solve reaches stderr with one write call, and it is written before or "
            "after the comparison of the switches as the kind of error asks", "stderr of this process cannot be sent to a datagram socket");
      }
    }
    if (finalizeFirst) {
      fsils_dev::finalize();
    }
    std::vector<Outcome> got;
    const Text next = run(p, good, {quick3}, got);
    compare(name + "the next solve, with " + join(good) + ", against the CPU solver", quickRef, got[0], exactMgs, quick3.c);
    check_calls(calls_with_layer(quickRef, true, true, true), got[0].calls, name + "the next solve, with " + join(good) + ", makes the MPI "
        "calls of a first solve on the device: nothing is left of the attempt that failed");
    if (reads && rank == 0) {
      check(count_lines(next.out, "[fsils_dev] 1 solve(s) on the device (1 GMRES, 0 CG), 0 left to the CPU solver") == 1,
          name + "the next solve, with " + join(good) + ", runs on the device (finalize says so)", one_line(next.out));
    }
  };

  // 7. Values that are not understood or cannot be honoured.
  expect_error({"SV_FSILS_DEVICE=gpu"}, "SV_FSILS_DEVICE=gpu is not understood: use off, host or cuda", "a device that does not exist", false, before);
  expect_error({"SV_FSILS_DEVICE=HOST"}, "SV_FSILS_DEVICE=HOST is not understood: use off, host or cuda", "a device in capitals", false, before);
  expect_error({on, "SV_FSILS_DEVICE_ORTH=cgs"}, "SV_FSILS_DEVICE_ORTH=cgs is not understood: use cgs2 or mgs", "an orthogonalisation that does not exist", false, before);
  expect_error({on, "SV_FSILS_DEVICE_REDUCE=tree"}, "SV_FSILS_DEVICE_REDUCE=tree is not understood: use serial or grid", "an order of adding up that does not exist", false, before);
  expect_error({on, "SV_FSILS_DEVICE_SYNC=yes"}, "SV_FSILS_DEVICE_SYNC=yes is not understood: use 1 or 0", "SYNC that is neither 1 nor 0", false, before);
  expect_error({on, "SV_FSILS_DEVICE_PROFILE=2"}, "SV_FSILS_DEVICE_PROFILE=2 is not understood: use 1 or 0", "PROFILE that is neither 1 nor 0", false, before);
  expect_error({"SV_FSILS_DEVICE=host", "SV_FSILS_DEVICE_ID=0"}, "SV_FSILS_DEVICE_ID=0 cannot be honoured by the host back end, which has no devices",
      "a device number for the host back end", false, before);
  expect_error({"SV_FSILS_DEVICE=cuda", "SV_FSILS_DEVICE_REDUCE=serial"}, "SV_FSILS_DEVICE_REDUCE=serial cannot be honoured by the CUDA back end",
      "the serial order of FSILS on a GPU", false, before);
  for (const char* id : {"x", "-1", "1.5", "3 ", "99999999999"}) {
    expect_error({"SV_FSILS_DEVICE=cuda", std::string("SV_FSILS_DEVICE_ID=") + id}, std::string("SV_FSILS_DEVICE_ID=") + id
        + " is not understood: use the number of a CUDA device, 0 or larger", "a device number that is not a number of a device", false, before);
  }

  // 'cuda' in a program built without the CUDA back end. Whether this is
  // such a program is asked of make_cuda_backend() itself (in a program
  // with the CUDA back end the question makes a back end for a moment: on
  // the device of this process, not on device 0 for all of them).
  {
    std::string built;
    try {
      fsils_dev::Options probe;
      probe.local_rank = local_rank;
      probe.local_size = local_size;
      probe.node_size = node_size;
      const std::unique_ptr<fsils_dev::Backend> probed(fsils_dev::make_cuda_backend(probe));
    } catch (const std::exception& e) {
      built = e.what();
    }
    if (built.find("built without the CUDA back end") != std::string::npos) {
      expect_error({"SV_FSILS_DEVICE=cuda"}, "[fsils_dev cuda] this program was built without the CUDA back end: configure with -DSV_USE_CUDA=ON",
          "cuda in a program built without the CUDA back end", true, after);
      expect_error({"SV_FSILS_DEVICE=cuda", "SV_FSILS_DEVICE_ID=0", "SV_FSILS_DEVICE_REDUCE=grid"},
          "[fsils_dev cuda] this program was built without the CUDA back end", "cuda with a device number and the order of a GPU, both accepted, "
          "in a program built without the CUDA back end", true, after);
    } else if (rank == 0) {
      not_run("[switches] cuda in a program built without the CUDA back end", "this program has the CUDA back end");
    }
  }

  // 8. Switches that are not the same on every process: every process has
  // to end with an error that names the switch, none may wait for another.
  if (size > 1) {
    const int last = size - 1;
    const auto differ = [&](const std::string& variable, const std::vector<std::string>& mine, const std::string& here) {
      expect_error(mine, variable + " is not the same on every process (here: '" + here + "')|hand them to all of them (Open MPI: mpirun -x "
          + variable + ")", variable + " differs between the processes", false, after);
    };
    if (rank == 0) {
      differ("SV_FSILS_DEVICE", {on}, device);
    } else {
      differ("SV_FSILS_DEVICE", {}, "");
    }
    if (rank == last) {
      differ("SV_FSILS_DEVICE", {"SV_FSILS_DEVICE=off"}, "off");
    } else {
      differ("SV_FSILS_DEVICE", {on}, device);
    }
    if (rank % 2 == 0) {
      differ("SV_FSILS_DEVICE_ORTH", {on, "SV_FSILS_DEVICE_ORTH=mgs"}, "mgs");
    } else {
      differ("SV_FSILS_DEVICE_ORTH", {on}, "");
    }
    if (host) {
      if (rank == 0) {
        differ("SV_FSILS_DEVICE_REDUCE", {on, "SV_FSILS_DEVICE_REDUCE=grid"}, "grid");
      } else {
        differ("SV_FSILS_DEVICE_REDUCE", {on, "SV_FSILS_DEVICE_REDUCE=serial"}, "serial");
      }
    }
    if (rank == last) {
      differ("SV_FSILS_DEVICE_SYNC", {on, "SV_FSILS_DEVICE_SYNC=1"}, "1");
    } else {
      differ("SV_FSILS_DEVICE_SYNC", {on, "SV_FSILS_DEVICE_SYNC=0"}, "0");
    }
    if (rank == 0) {
      differ("SV_FSILS_DEVICE_PROFILE", {on, "SV_FSILS_DEVICE_PROFILE=1"}, "1");
    } else {
      differ("SV_FSILS_DEVICE_PROFILE", {on}, "");
    }

    // A value only one process cannot read: that process says what is
    // wrong, the others that another process stopped.
    if (rank == last) {
      expect_error({on, "SV_FSILS_DEVICE_ORTH=bogus"}, "SV_FSILS_DEVICE_ORTH=bogus is not understood: use cgs2 or mgs",
          "a value the last process alone has and cannot read", false, before);
      expect_error({"SV_FSILS_DEVICE=bogus"}, "SV_FSILS_DEVICE=bogus is not understood: use off, host or cuda",
          "a device the last process alone asks for and that does not exist, the others asking for none", false, before);
    } else {
      expect_error({on}, "another process could not read its SV_FSILS_DEVICE switches (see its message)",
          "a value the last process alone has and cannot read", false, after);
      expect_error({}, "another process could not read its SV_FSILS_DEVICE switches (see its message)",
          "a device the last process alone asks for and that does not exist, the others asking for none", false, after);
    }
  } else {
    not_run("[switches] switches that differ between the processes", "there is one process");
  }

  // Memory that runs out on a process that cannot read its switches: one
  // allocation of C++ fails during the call of the device solver, or that
  // one and all after it, for every allocation the call makes. Whatever
  // fails, the process compares its switches with those of the others
  // exactly once: they wait in that comparison for every process, and one
  // that left before it would leave them there. Here every process has
  // the switch that cannot be read and the same allocation fails on each.
  // fsils_dev::solve is called as fsils_solve calls it, so that the
  // allocations that fail are those of the device solver and no others.
  {
    const std::vector<std::string> bad = {"SV_FSILS_DEVICE=gpu"};
    const std::string reason = "SV_FSILS_DEVICE=gpu is not understood: use off, host or cuda";
    const int dof = 3, tries = 48;
    FSILS_lsType ls;
    fsils_ls_create(ls, LinearSolverType::LS_TYPE_GMRES, 1.0e-8, 1.0e-14, 50, 10);
    const Array<double> Val = matrix_values(p, dof, Family::general, 47);
    Array<double> R = global_vector(p, dof, 87);
    fsils_dev::finalize();
    set_switches(bad);
    for (int mode = 0; mode < 2; mode++) {
      const bool on = (mode == 1);
      const std::string how = "[switches: a device that does not exist, and " + std::string(on ? "an allocation and all after it fail"
          : "one allocation fails") + " during the call; here: " + join(bad) + "] ";
      std::string wrong;
      int failing = 0, beyond = 0;
      for (int k = 0; k < tries; k++) {
        int comparisons = 0, failures = 0;
        enum { returned, runtime_error, other_exception } ended = returned;
        char said[600] = "";
        at_mpi_call = [&](const MpiCall& call) {
          if (std::strcmp(call.name, "MPI_Allreduce") == 0 && call.count == 12 && call.type == MPI_INT && call.op == MPI_MIN) {
            comparisons++;
          }
        };
        Writes w;
        doing(how + "allocation " + std::to_string(k) + " of the call fails");
        const Text t = captured_writes([&] {
          const FailingNew memory(k, on);
          // No memory is asked for in these handlers: it may still be failing.
          try {
            fsils_dev::solve(p.lhs, ls, dof, Val, R);
          } catch (const std::runtime_error& e) {
            ended = runtime_error;
            std::snprintf(said, sizeof(said), "%s", e.what());
          } catch (const std::exception& e) {
            ended = other_exception;
            std::snprintf(said, sizeof(said), "%s", e.what());
          }
          failures = new_failures;
        }, w);
        doing("");
        at_mpi_call = nullptr;
        const std::string error = said;
        bool good = ended != returned && comparisons == (size > 1 ? 1 : 0) && (!reads || t.out.empty());
        if (failures == 0 || !on) {
          // Beyond the last allocation, or with one that fails: the error
          // names the process and its text is a line of stderr. With no
          // failure it is the one line there and gives the reason.
          good = good && ended == runtime_error && error.compare(0, who.size(), who) == 0
              && (!reads || ("\n" + t.err).find("\n" + error + "\n") != std::string::npos);
          if (failures == 0) {
            good = good && (!reads || t.err == error + "\n") && error.find(reason) != std::string::npos;
          }
        }
        (failures == 0 ? beyond : failing)++;
        if (!good && wrong.empty()) {
          wrong = "allocation " + std::to_string(k) + " (" + std::to_string(failures) + " failed): " + std::to_string(comparisons)
              + " comparison(s) of the switches; " + (ended == returned ? "the call returned" : ended == runtime_error
              ? "std::runtime_error: " + error : "another exception: " + error) + " / stderr: " + one_line(t.err) + " / stdout: " + one_line(t.out);
        }
      }
      check(wrong.empty(), how + "the call ends with an error and this process has compared its switches with those of the others "
          + (size > 1 ? "exactly once" : "(not at all, being alone)") + (on ? "" : "; the error names the process and is a line of stderr"),
          wrong);
      check(failing > 0 && beyond > 0, how + "the tries reach every allocation of the call, and go beyond the last",
          std::to_string(failing) + " tries with a failure, " + std::to_string(beyond) + " without, of " + std::to_string(tries));
    }
    std::vector<Outcome> got;
    const Text next = run(p, good, {quick3}, got);
    const std::string name = "[switches: after the calls in which memory ran out] ";
    compare(name + "the next solve, with " + join(good) + ", against the CPU solver", quickRef, got[0], exactMgs, quick3.c);
    check_calls(calls_with_layer(quickRef, true, true, true), got[0].calls, name + "the next solve, with " + join(good) + ", makes the MPI "
        "calls of a first solve on the device: nothing is left of the attempts that failed");
  }

  // 9. Coupled faces the device does not take, through fsils_solve: the
  // CPU solver runs, process 0 says why once per reason, finalize counts.
  {
    const std::string name = "[switches: " + join(good) + "] ";
    const Request shared3 = at_depth(make_request("GMRES, 3 unknowns per node, two coupled faces with a common node on one process",
        LinearSolverType::LS_TYPE_GMRES, 3, 100, 10, res_all, 43), 1, 3);
    const Request shared4 = at_depth(make_request("GMRES, 4 unknowns per node, two coupled faces with a common node on one process",
        LinearSolverType::LS_TYPE_GMRES, 4, 100, 10, res_all, 44), 1, 3);
    const Request mixed4 = at_depth(make_request("GMRES, 4 unknowns per node, coupled faces of 3 and of 4 components",
        LinearSolverType::LS_TYPE_GMRES, 4, 100, 10, res_all, 45), 1, 3);
    const Request mixed3 = at_depth(make_request("GMRES, 3 unknowns per node, coupled faces of 3 and of 4 components",
        LinearSolverType::LS_TYPE_GMRES, 3, 100, 10, res_all, 46), 1, 3);
    std::vector<Outcome> ref, got;
    make_faces(p, 3, 3, true);
    ref.push_back(reference_solve(p, shared3));
    ref.push_back(reference_solve(p, shared4));
    ref.push_back(reference_solve(p, shared3));
    make_faces(p, 3, 4, false);
    ref.push_back(reference_solve(p, mixed4));
    ref.push_back(reference_solve(p, mixed3));

    make_faces(p, 3, 3, true);
    set_switches(good);
    const Text text = captured([&] {
      got.push_back(call_fsils_solve(p, shared3));
      got.push_back(call_fsils_solve(p, shared4));
      got.push_back(call_fsils_solve(p, shared3));
      make_faces(p, 3, 4, false);
      got.push_back(call_fsils_solve(p, mixed4));
      got.push_back(call_fsils_solve(p, mixed3));
      fsils_dev::finalize();
    });
    make_faces(p, 3, 3, false);

    const Request* const asked[5] = {&shared3, &shared4, &shared3, &mixed4, &mixed3};
    for (int k = 0; k < 4; k++) {
      compare(name + asked[k]->c.name + ": fsils_solve, left to the CPU solver, against the CPU solver", ref[k], got[k], true, asked[k]->c);
      check_calls(calls_with_layer(ref[k], k == 0, k == 0, true), got[k].calls, name + asked[k]->c.name + ": fsils_solve, left to the CPU "
          "solver, makes the MPI calls of the CPU path and, before the solver, the MPI_Allreduce of an int in which the processes agree on the faces");
    }
    compare(name + mixed3.c.name + " (3 of each count): fsils_solve on the device against the CPU solver", ref[4], got[4], exactMgs, mixed3.c);
    if (reads && rank == 0) {
      const std::string all = one_line(text.out);
      check(count_lines(text.out, "[fsils_dev] not on the device: a node that belongs to two coupled faces (or twice to one). "
          "Such solves use the CPU solver of FSILS (said once).") == 1, name + "process 0 says once that a node of two coupled faces keeps solves on the CPU", all);
      check(count_lines(text.out, "[fsils_dev] not on the device: coupled faces with different numbers of components. "
          "Such solves use the CPU solver of FSILS (said once).") == 1, name + "process 0 says once that coupled faces of different sizes keep solves on the CPU", all);
      check(count_lines(text.out, "[fsils_dev] 1 solve(s) on the device (1 GMRES, 0 CG), 4 left to the CPU solver; the structure of a matrix was sent 1 time(s). ") == 1
          && count_other_lines(text.out) == 4, name + "finalize: process 0 counts 1 solve on the device and 4 left to the CPU solver", all);
    }
    if (reads) {
      check(text.err.empty() && (rank == 0 || text.out.empty()), name + "solves left to the CPU: only process 0 prints, and nothing goes to stderr",
          one_line(text.out + text.err));
    }
  }

  // 10. An error of the linear system, not of the device: the text of the
  // CPU solver, not written to stderr by the device layer.
  {
    const std::string name = "[switches: " + join(good) + "] " + unit.c.name + ": ";
    const Outcome ref = reference_solve(p, unit);
    set_switches(good);
    Outcome got;
    std::vector<Outcome> next;
    const Text text = captured([&] {
      got = call_fsils_solve(p, unit);
      next.push_back(call_fsils_solve(p, gmres3));
      fsils_dev::finalize();
    });
    check(ref.error.find("A zero matrix norm has been computed") != std::string::npos,
        name + "FSILS itself stops with 'A zero matrix norm has been computed'", ref.error);
    check(got.solverError && got.error == ref.error && !got.error.empty(),
        name + "fsils_solve ends with a SolverError that has the text of the CPU solver and no name of a process", got.error);
    if (reads) {
      check(text.err.empty(), name + "the device layer writes nothing to stderr for a SolverError", one_line(text.err));
    }
    compare(name + "the next solve against the CPU solver", takenRef[0], next[0], exactMgs, gmres3.c);
  }

  // 11. An lhs that is made again. fsils_lhs_free and fsils_lhs_create tell
  // the device solver, which then has no copy of that lhs; sizes and
  // addresses need not show the change. Here the lhs comes back with the
  // same sizes and another order of its nodes, several times: where its
  // lists go is up to the allocator, which may give them the memory they
  // had. Then the same is done in a way that leaves the lists where they
  // are for certain.
  {
    const std::string name = "[switches: " + join(good) + ", an lhs that is made again] ";
    Request plain = make_request("GMRES, 3 unknowns per node, " + std::to_string(quickCycles) + " cycle(s) of " + std::to_string(quickSteps + 1)
        + " steps", LinearSolverType::LS_TYPE_GMRES, 3, quickCycles, quickSteps + 1, res_none, 47);
    plain.c.relTol = 1.0e-13;
    plain.c.success = false;
    plain.c.sameSteps = true;
    const int rounds = 4;
    std::vector<Outcome> ref, got;
    bool samePlace = false, inPlace = false;
    Outcome stale;
    set_switches(good);
    Text first, middle, second, third;
    {
      Problem c(meshes[mesh_quadrants], 0);

      first = captured([&] {
        ref.push_back(reference_solve(c, plain));
        got.push_back(call_fsils_solve(c, plain));

        c.recreate(meshes[mesh_quadrants], 0, 1, true);
        ref.push_back(reference_solve(c, plain));
        got.push_back(call_fsils_solve(c, plain));

        for (int k = 0; k < rounds; k++) {
          const std::vector<const int*> before = places(c.lhs);
          c.recreate(meshes[mesh_quadrants], 0, 2 + k, false);
          samePlace = samePlace || (places(c.lhs) == before);
          ref.push_back(reference_solve(c, plain));
          got.push_back(call_fsils_solve(c, plain));
        }

        // Made again and not solved: what finalize() reports next is what
        // fsils_lhs_create left of the device copy.
        c.recreate(meshes[mesh_quadrants], 0, 2 + rounds, false);
      });
      middle = captured([&] { fsils_dev::finalize(); });

      // The same without leaving it to the allocator: the lhs gets another
      // structure in the memory its lists have (see take_structure).
      // Whoever does that has to say so with fsils_dev::invalidate, as
      // fsils_lhs_create does; the solve before that is the control.
      {
        const Problem other(meshes[mesh_quadrants], 0, 40);
        third = captured([&] {
          ref.push_back(reference_solve(c, plain));
          got.push_back(call_fsils_solve(c, plain));
          inPlace = c.take_structure(other);
          ref.push_back(reference_solve(c, plain));
          stale = call_fsils_solve(c, plain);
          fsils_dev::invalidate(c.lhs);
          got.push_back(call_fsils_solve(c, plain));
          fsils_dev::finalize();
        });
      }
      second = captured([&] {
        c.recreate(meshes[mesh_slabs], 0, 0, true);
        ref.push_back(reference_solve(c, plain));
        got.push_back(call_fsils_solve(c, plain));
      });
    }
    const Text end = captured([&] { fsils_dev::finalize(); });

    compare(name + "the first solve: fsils_solve on the device against the CPU solver", ref[0], got[0], exactMgs, plain.c);
    compare(name + "freed and made again with another order of the nodes: fsils_solve on the device against the CPU solver", ref[1], got[1], exactMgs, plain.c);
    for (int k = 0; k < rounds; k++) {
      compare(name + "made again, without being freed, with another order of the nodes, round " + std::to_string(k + 1)
          + ": fsils_solve on the device against the CPU solver", ref[2 + k], got[2 + k], exactMgs, plain.c);
    }
    compare(name + "before it gets another structure in the same memory: fsils_solve on the device against the CPU solver", ref[2 + rounds],
        got[2 + rounds], exactMgs, plain.c);
    check(inPlace, name + "the test gives the lhs another structure in the memory its lists have");
    if (on_all(inPlace)) {
      const Outcome& cpu = ref[3 + rounds];
      const bool differs = !stale.error.empty() || bit_differences(cpu.X.data(), stale.X.data(), static_cast<size_t>(cpu.X.size())) > 0;
      check(on_any(differs), name + "control: while the device solver is not told that the lhs has another structure in the same memory, "
          "fsils_solve gives another solution than the CPU solver");
    }
    compare(name + "another structure in the same memory, the device solver told by fsils_dev::invalidate: fsils_solve on the device against the CPU solver",
        ref[3 + rounds], got[3 + rounds], exactMgs, plain.c);
    compare(name + "freed and made again from another mesh: fsils_solve on the device against the CPU solver", ref[4 + rounds], got[4 + rounds], exactMgs, plain.c);

    // Whether a round found the lists where they were is up to the
    // allocator; the case that does not depend on it follows below.
    const bool sameSomewhere = on_any(samePlace);
    if (args.verbose && rank == 0) {
      std::printf("part 2: an lhs made again without being freed: %s\n", sameSomewhere ? "in some round the allocator gave its lists the "
          "memory they had, on some process" : "in no round did the allocator give its lists the memory they had");
    }
    if (reads && rank == 0) {
      const std::string count = std::to_string(2 + rounds);
      check(count_lines(middle.out, "[fsils_dev] " + count + " solve(s) on the device (" + count + " GMRES, 0 CG), 0 left to the CPU solver; "
          "the structure of a matrix was sent " + count + " time(s). ") == 1,
          name + "finalize: the structure was sent once for every time the lhs was made and solved", one_line(middle.out));
      check(count_lines(end.out, "[fsils_dev] 1 solve(s) on the device (1 GMRES, 0 CG), 0 left to the CPU solver; the structure of a matrix was sent 1 time(s). ") == 1,
          name + "finalize: a device solver that starts after finalize counts from 0", one_line(end.out));
      check(count_lines(third.out, "the structure of a matrix was sent 2 time(s). ") == 1,
          name + "finalize: the structure was sent for the first solve and for the one after fsils_dev::invalidate, not for the one between", one_line(third.out));
      if (host) {
        check(count_lines(first.out, "device memory in use:") == 1 && count_lines(first.out, "device memory in use: 0 bytes vectors, 0 bytes matrices, ") == 0,
            name + "the first solve: device memory of vectors and matrices is in use", one_line(first.out));
        check(count_lines(middle.out, "device memory in use: 0 bytes vectors, 0 bytes matrices, ") == 1,
            name + "finalize: once fsils_lhs_create has made the lhs again, no device memory of vectors and matrices is in use", one_line(middle.out));
        check(count_lines(end.out, "device memory in use: 0 bytes vectors, 0 bytes matrices, ") == 1,
            name + "finalize: once fsils_lhs_free has freed the lhs, no device memory of vectors and matrices is in use", one_line(end.out));
      }
    }
  }

  // 12. Processes without nodes, through fsils_solve.
  {
    const std::string name = "[switches: " + join(good) + ", " + meshes[mesh_one].name + "] ";
    Problem e(meshes[mesh_one], 4);
    make_faces(e, 3, 3, false);
    const std::vector<Request> requests = {gmres3, gmres4, cg3};
    std::vector<Outcome> ref, got;
    for (const Request& q : requests) {
      ref.push_back(reference_solve(e, q));
    }
    const Text text = run(e, good, requests, got);
    for (size_t k = 0; k < requests.size(); k++) {
      compare(name + requests[k].c.name + ": fsils_solve on the device against the CPU solver", ref[k], got[k], exactMgs, requests[k].c);
    }
    if (reads) {
      check((rank == 0) ? (count_lines(text.out, "run on a device") == 1 && count_lines(text.out, "3 solve(s) on the device (2 GMRES, 1 CG)") == 1)
          : text.out.empty(), name + "process 0 prints the first line and the summary, also when it has no nodes; the others print nothing", one_line(text.out));
    }
  }

  set_switches({});
  fsils_dev::finalize();
}

//---------------
// provoke_error
//---------------
// --fail-rank R: process R makes an error of the device inside
// fsils_dev::guarded while the others wait for it in an MPI call. The error
// leaves run_solver_tests() as an exception; main() prints it with the rank
// and ends the run for all processes, with a status that is not 0.
//
void provoke_error()
{
  if (args.fail_rank < 0) {
    return;
  }
  if (args.fail_rank >= size) {
    check(false, "--fail-rank names a process of this run", "rank " + std::to_string(args.fail_rank) + " of " + std::to_string(size));
    return;
  }
  if (rank == args.fail_rank) {
    const std::unique_ptr<fsils_dev::Backend> be = make_backend(false, false);
    const int rowPtr[2] = {0, 0}, colPtr[1] = {0};
    fsils_dev::Matrix* const A = be->matrix_create(3, 1, 1, 1, rowPtr, colPtr);
    double* const gone = be->vec_create(A, 2);
    be->vec_destroy(gone);
    std::fflush(stdout);
    fsils_dev::guarded([&] { be->vec_zero(A, gone); });
    check(false, "--fail-rank: an operation on a vector that was destroyed is an error of the back end");
  }

  // Reached by the failing process only if nothing failed.
  MPI_Barrier(MPI_COMM_WORLD);
}

//----------------
// test_placement
//----------------
// How a process finds its place among the processes that see the same
// devices, and how process 0 learns which process has which device. Both
// are given made-up keys, nodes and devices here, by a rule of the rank,
// and each process counts from the rule alone what it has to get.
//
void test_placement()
{
  const std::string where = "[placement] ";
  const MPI_Comm world = MPI_COMM_WORLD;

  struct Rule
  {
    const char* name;
    std::function<std::string(int)> key;
  };
  const std::string longKey(5000, 'k');
  const std::vector<Rule> rules = {
      {"every process has the same key", [](int) { return std::string("first device\nsecond device\n"); }},
      {"every process has the empty key", [](int) { return std::string(); }},
      {"every process has a key of its own", [](int r) { return "device " + std::to_string(r); }},
      {"even and odd processes have two keys", [](int r) { return std::string((r % 2 == 0) ? "even" : "odd"); }},
      {"process 0 has the empty key, the others one key", [](int r) { return std::string((r == 0) ? "" : "x"); }},
      {"the last process has the empty key, the others one key", [](int r) { return std::string((r == size - 1) ? "" : "x"); }},
      {"keys of one length that differ in their last character", [](int r) { return std::string((r % 3 == 0) ? "aaa" : "aab"); }},
      {"keys of one length that differ in their first character", [](int r) { return std::string((r % 3 == 0) ? "baa" : "aaa"); }},
      {"keys of which one begins with the other", [](int r) { return std::string((r % 2 == 0) ? "ab" : "abc"); }},
      {"keys of 0, 1 and 2 equal characters", [](int r) { return std::string(static_cast<size_t>(r % 3), 'x'); }},
      {"keys that give the same characters when written one after the other",
          [](int r) { return std::string((r % 4 == 0) ? "a" : (r % 4 == 1) ? "bc" : (r % 4 == 2) ? "ab" : "c"); }},
      {"keys of 5001 characters that differ in the last", [&](int r) { return longKey + ((r % 2 == 0) ? "0" : "1"); }},
      {"keys with a zero byte in them", [](int r) { return std::string("a\0b", 3) + ((r % 2 == 0) ? std::string("\0", 1) : std::string("c")); }},
  };
  for (const Rule& rule : rules) {
    const std::string mine = rule.key(rank);
    int expectedRank = 0, expectedSize = 0;
    for (int q = 0; q < size; q++) {
      if (rule.key(q) == mine) {
        expectedRank += (q < rank) ? 1 : 0;
        expectedSize++;
      }
    }
    int gotRank = -1, gotSize = -1;
    MpiCalls calls;
    {
      const MpiRecord record(calls);
      fsils_dev::place_among_same(world, mine, gotRank, gotSize);
    }
    check(gotRank == expectedRank && gotSize == expectedSize, where + "place_among_same, " + rule.name + ": the rank of this process "
        "among those with its key, in the order of their ranks, and their number", "rank " + std::to_string(gotRank) + " of "
        + std::to_string(gotSize) + ", expected " + std::to_string(expectedRank) + " of " + std::to_string(expectedSize));
    check_calls({gathering("MPI_Allgather", 1, MPI_INT, -1, world), gathering("MPI_Allgatherv", mine.size(), MPI_CHAR, -1, world)}, calls,
        where + "place_among_same, " + rule.name + ": the lengths of the keys go to all processes, then their characters");
  }

  // On a part of the processes: the ranks and the number are those of the
  // communicator it is given, and so are its calls.
  {
    MPI_Comm half;
    MPI_Comm_split(world, rank % 2, 0, &half);
    const std::string mine = (rank % 4 < 2) ? "lower" : "upper";
    int expectedRank = 0, expectedSize = 0;
    for (int q = rank % 2; q < size; q += 2) {
      if ((q % 4 < 2) == (rank % 4 < 2)) {
        expectedRank += (q < rank) ? 1 : 0;
        expectedSize++;
      }
    }
    int gotRank = -1, gotSize = -1;
    MpiCalls calls;
    {
      const MpiRecord record(calls);
      fsils_dev::place_among_same(half, mine, gotRank, gotSize);
    }
    check(gotRank == expectedRank && gotSize == expectedSize, where + "place_among_same on every second process: only the processes "
        "of the communicator it is given count", "rank " + std::to_string(gotRank) + " of " + std::to_string(gotSize) + ", expected "
        + std::to_string(expectedRank) + " of " + std::to_string(expectedSize));
    check_calls({gathering("MPI_Allgather", 1, MPI_INT, -1, half), gathering("MPI_Allgatherv", mine.size(), MPI_CHAR, -1, half)}, calls,
        where + "place_among_same on every second process: its calls are on the communicator it is given");
    MPI_Comm_free(&half);
  }

  // devices_of_processes. What process 0 has to get is written down a
  // second time here, straight from the sentence in fsils_dev_solver.h:
  // the nodes in the order of their first process, the devices of a node
  // in the order of their first process, and with every device its
  // processes, a run of ranks as first-last. Of the text of a device the
  // first 95 characters count.
  struct Layout
  {
    const char* name;
    std::function<std::string(int)> node;
    std::function<std::string(int)> device;
    std::vector<std::string> literal;  // what process 0 gets on 1, 2, 3 and 4 processes, if it is written out here
  };
  const auto listed = [&](const Layout& l) {
    const auto device = [&](const int q) { return l.device(q).substr(0, 95); };
    bool any = false;
    for (int q = 0; q < size; q++) {
      any = any || !device(q).empty();
    }
    std::string text;
    for (int a = 0; any && a < size; a++) {
      bool firstOfNode = true;
      for (int b = 0; b < a; b++) {
        firstOfNode = firstOfNode && l.node(b) != l.node(a);
      }
      if (!firstOfNode) {
        continue;
      }
      text += "[fsils_dev] On " + l.node(a) + ": ";
      bool firstDevice = true;
      for (int d = a; d < size; d++) {
        const auto has = [&](const int q) { return q >= 0 && q < size && l.node(q) == l.node(a) && device(q) == device(d); };
        bool firstOfDevice = (l.node(d) == l.node(a));
        for (int b = 0; b < d; b++) {
          firstOfDevice = firstOfDevice && !has(b);
        }
        if (!firstOfDevice) {
          continue;
        }
        std::string ranks;
        int count = 0;
        for (int q = d; q < size; q++) {
          if (!has(q)) {
            continue;
          }
          count++;
          if (has(q - 1)) {
            continue;
          }
          int last = q;
          while (has(last + 1)) {
            last++;
          }
          ranks += (ranks.empty() ? "" : ", ") + std::to_string(q) + ((last > q) ? "-" + std::to_string(last) : "");
        }
        text += std::string(firstDevice ? "" : "; ") + (device(d).empty() ? "no device" : "device " + device(d))
            + ((count > 1) ? " for processes " : " for process ") + ranks;
        firstDevice = false;
      }
      text += "\n";
    }
    return text;
  };
  const std::string longNode(MPI_MAX_PROCESSOR_NAME - 1, 'n');
  const std::vector<Layout> layouts = {
      {"no process has a device", [](int) { return std::string("node"); }, [](int) { return std::string(); }, {"", "", "", ""}},
      {"one node, every process has a device of its own", [](int) { return std::string("node"); },
          [](int r) { return "d" + std::to_string(r); },
          {"[fsils_dev] On node: device d0 for process 0\n", "[fsils_dev] On node: device d0 for process 0; device d1 for process 1\n",
           "[fsils_dev] On node: device d0 for process 0; device d1 for process 1; device d2 for process 2\n",
           "[fsils_dev] On node: device d0 for process 0; device d1 for process 1; device d2 for process 2; device d3 for process 3\n"}},
      {"one node, two processes on every device", [](int) { return std::string("node"); }, [](int r) { return "d" + std::to_string(r / 2); },
          {"[fsils_dev] On node: device d0 for process 0\n", "[fsils_dev] On node: device d0 for processes 0-1\n",
           "[fsils_dev] On node: device d0 for processes 0-1; device d1 for process 2\n",
           "[fsils_dev] On node: device d0 for processes 0-1; device d1 for processes 2-3\n"}},
      {"one node, all processes on one device", [](int) { return std::string("node"); }, [](int) { return std::string("d"); },
          {"[fsils_dev] On node: device d for process 0\n", "[fsils_dev] On node: device d for processes 0-1\n",
           "[fsils_dev] On node: device d for processes 0-2\n", "[fsils_dev] On node: device d for processes 0-3\n"}},
      {"two nodes in turn, one device each", [](int r) { return std::string((r % 2 == 0) ? "na" : "nb"); }, [](int) { return std::string("g"); },
          {"[fsils_dev] On na: device g for process 0\n",
           "[fsils_dev] On na: device g for process 0\n[fsils_dev] On nb: device g for process 1\n",
           "[fsils_dev] On na: device g for processes 0, 2\n[fsils_dev] On nb: device g for process 1\n",
           "[fsils_dev] On na: device g for processes 0, 2\n[fsils_dev] On nb: device g for processes 1, 3\n"}},
      {"process 1 alone on a device between the others", [](int) { return std::string("node"); },
          [](int r) { return std::string((r == 1) ? "x" : "y"); },
          {"[fsils_dev] On node: device y for process 0\n", "[fsils_dev] On node: device y for process 0; device x for process 1\n",
           "[fsils_dev] On node: device y for processes 0, 2; device x for process 1\n",
           "[fsils_dev] On node: device y for processes 0, 2-3; device x for process 1\n"}},
      {"process 0 has no device, the others share one", [](int) { return std::string("node"); },
          [](int r) { return std::string((r == 0) ? "" : "d"); },
          {"", "[fsils_dev] On node: no device for process 0; device d for process 1\n",
           "[fsils_dev] On node: no device for process 0; device d for processes 1-2\n",
           "[fsils_dev] On node: no device for process 0; device d for processes 1-3\n"}},
      {"the last process has no device", [](int) { return std::string("node"); }, [](int r) { return std::string((r == size - 1) ? "" : "d"); }, {}},
      {"two nodes of two processes, each with two devices", [](int r) { return "n" + std::to_string(r / 2 % 2); },
          [](int r) { return "d" + std::to_string(r % 2); }, {}},
      {"names of nodes as long as MPI allows that differ in their last character",
          [&](int r) { return longNode.substr(1) + ((r % 2 == 0) ? "0" : "1"); }, [](int) { return std::string("d"); }, {}},
      {"devices that differ after their 95th character only", [](int) { return std::string("node"); },
          [](int r) { return std::string(95, 'u') + std::to_string(r); }, {}},
      {"devices that differ in their 95th character", [](int) { return std::string("node"); },
          [](int r) { return std::string(94, 'u') + ((r % 2 == 0) ? "a" : "b") + "tail"; }, {}},
  };
  for (const Layout& l : layouts) {
    const std::string expected = listed(l);
    std::string got;
    MpiCalls calls;
    {
      const MpiRecord record(calls);
      got = fsils_dev::devices_of_processes(world, l.node(rank), l.device(rank));
    }
    if (rank == 0) {
      check(got == expected, where + "devices_of_processes, " + l.name + ": process 0 gets a line for every node with its devices and "
          "their processes", one_line(got) + " / expected: " + one_line(expected));
      if (size <= static_cast<int>(l.literal.size())) {
        const std::string& literal = l.literal[static_cast<size_t>(size - 1)];
        check(got == literal, where + "devices_of_processes, " + l.name + ": the text for " + std::to_string(size) + " process(es) as "
            "it is written out in the test", one_line(got) + " / expected: " + one_line(literal));
      }
    } else {
      check(got.empty(), where + "devices_of_processes, " + l.name + ": a process other than 0 gets nothing", one_line(got));
    }
    check_calls({gathering("MPI_Gather", MPI_MAX_PROCESSOR_NAME + 97, MPI_CHAR, 0, world)}, calls,
        where + "devices_of_processes, " + l.name + ": one MPI_Gather to process 0, of a record of fixed length");
  }
}

//---------------
// make_backends
//---------------
// The back ends the tests run on. False if one could not be made on any
// process (said by a failing check): nothing can be tested then.
//
bool make_backends(std::vector<BackendUnderTest>& backends)
{
  const auto add = [&](const std::string& label, const bool serialOrder, const bool grid, const bool reverse) {
    BackendUnderTest b;
    b.label = label;
    b.serialOrder = serialOrder;
    b.be = make_backend(grid, reverse);
    backends.push_back(std::move(b));
  };
  std::string problem;
  try {
    if (args.backend == "host") {
      add("host, order of FSILS", true, false, false);
      add("host, order of a CUDA grid", false, true, false);
      add("host, order of FSILS, threads in descending order", true, false, true);
    } else {
      // A GPU has one order of adding up; the bits of FSILS are never
      // expected of it.
      add("cuda", false, true, false);
    }
  } catch (const std::exception& e) {
    problem = e.what();
  }
  check(problem.empty(), "the " + args.backend + " back end can be made", problem);
  return on_all(problem.empty());
}

};

//------------
// find_place
//------------
// The place of this process, found as the solver layer finds it (start()
// in fsils_dev_solver.cpp): among the processes of its node that see the
// same CUDA devices. A process that cannot list its devices is placed among
// those of its node that cannot either, and says what is wrong where it
// makes its back end.
//
void find_place()
{
  std::string seen;
  if (args.backend == "cuda") {
    try {
      seen = fsils_dev::cuda_visible_devices();
    } catch (const std::exception&) {
    }
  }
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_size(node, &node_size);
  fsils_dev::place_among_same(node, seen, local_rank, local_size);
  MPI_Comm_free(&node);
}

//------------------
// run_solver_tests
//------------------
//
void run_solver_tests()
{
  fsils_fused = fsils_uses_fma();
  if (rank == 0) {
    std::printf("part 2: %s\n", fsils_fused ? "FSILS itself is compiled with fused multiply-add: its bits are not expected, "
        "the comparisons with FSILS allow for rounding" : "FSILS is compiled without fused multiply-add: the host back end "
        "in the order of FSILS is expected to have its bits");
    std::fflush(stdout);
  }

  deep = (size <= 2);
  if (rank == 0) {
    std::printf("part 2: %d process%s: %s\n", size, (size == 1) ? "" : "es", deep ? "every solve of the test runs"
        : "the operations are compared on every mesh, and of the solves a short list with few steps (all of them run on 1 and 2 processes)");
    std::fflush(stdout);
  }

  std::vector<BackendUnderTest> backends;
  if (!make_backends(backends)) {
    return;
  }

  const std::vector<Mesh> meshes = make_meshes();
  for (size_t im = 0; im < meshes.size(); im++) {
    const Mesh& mesh = meshes[im];
    Problem p(mesh, 4);
    make_faces(p, 3, 3, false);

    // The third host back end differs from the first in the order of its
    // threads, which no result may depend on and the number of processes
    // has no part in.
    for (const int dof : {3, 4}) {
      for (size_t k = 0; k < backends.size(); k++) {
        if (deep || k < 2) {
          test_operations(p, dof, backends[k]);
        }
      }
    }

    // The solvers live as long as the lhs they have copies of. Every
    // orthogonalisation on every back end is for one mesh, the one with
    // the most neighbours; the other meshes have the solvers that differ
    // most. Where the test is not deep, a mesh has one of the two numbers
    // of unknowns, in turn.
    const std::vector<int> dofs = deep ? std::vector<int>{3, 4} : std::vector<int>{3 + static_cast<int>(im % 2)};
    std::vector<Variant> variants = make_variants(backends, deep && im == mesh_quadrants);
    for (const int dof : dofs) {
      run_cases(p, dof, deep ? standard_cases() : brief_cases(), variants, "faces of 3 components");
    }
    for (const Variant& v : variants) {
      check(v.solver->structure_copies() == static_cast<long>(dofs.size()), "[" + p.mesh.name + "] (" + v.label + ") all solves of an lhs "
          "sent its structure once for each number of unknowns per node, " + std::to_string(dofs.size()) + " time(s)",
          std::to_string(v.solver->structure_copies()) + " times");
    }

    // Faces with a fourth component, which a system of 3 unknowns per node
    // does not use, and faces of both kinds, which have the same number of
    // components for 3 unknowns only.
    const std::vector<Case> few = deep ? short_cases() : std::vector<Case>{brief_gmres()};
    make_faces(p, 4, 4, false);
    for (const int dof : dofs) {
      if (deep || dof == 4) {
        run_cases(p, dof, few, variants, "faces of 4 components");
      }
    }

    make_faces(p, 3, 4, false);
    if (deep || dofs[0] == 3) {
      run_cases(p, 3, few, variants, "faces of 3 and of 4 components");
    }
    test_refusals(p, 4, variants, "faces of 3 and of 4 components", "coupled faces with different numbers of components");

    make_faces(p, 3, 3, true);
    for (const int dof : {3, 4}) {
      test_refusals(p, dof, variants, "two faces with a common node on one process",
          "a node that belongs to two coupled faces (or twice to one)");
    }

    // A coupled face without components, and one whose arrays are not
    // what FSILS makes them: fewer rows than components, on the processes
    // that hold nodes of the face.
    make_faces(p, 3, 3, false);
    {
      const int kept = p.lhs.face[0].dof;
      p.lhs.face[0].dof = 0;
      test_refusals(p, 3, variants, "a coupled face of 0 components", "a coupled face without components");
      p.lhs.face[0].dof = kept;
    }
    test_refusals(p, 3, variants, "a coupled face with one row of scaled values",
        "a coupled face whose arrays do not have the sizes FSILS gives them", [&] {
          auto& face = p.lhs.face[0];
          if (face.nNo > 0) {
            face.scaled_unit_pressure_load.resize(1, face.nNo);
          }
        });
  }

  test_bookkeeping(meshes);
  test_release_failure(meshes);
  test_placement();
  test_dispatch(meshes);

  for (BackendUnderTest& b : backends) {
    std::string error;
    try {
      b.be->shutdown();
    } catch (const std::exception& e) {
      error = e.what();
    }
    check(error.empty(), "(" + b.label + ") the back end shuts down without an error after all tests", error);
  }

  double worst = 0.0;
  MPI_Allreduce(&worst_difference, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("part 2: largest relative difference of a solution from that of FSILS where its bits are not expected "
        "(classical Gram-Schmidt, sums in the order of a GPU): %.3e, allowed %.1e\n", worst, tol_same_steps);
    std::fflush(stdout);
  }

  provoke_error();
}

};

//------------
// Allocation
//------------
// The allocation function of C++ for the whole test program, so that a test
// can make it fail (FailingNew). Without such a test it is malloc, as the
// one of the C++ library is.
//
// Not inlined: a compiler that puts these bodies into their callers sees
// free() there for memory of an operator new it has not inlined, and warns
// of a pair that does not match (-Wmismatched-new-delete of g++ 12 and 13).
//
#if defined(__GNUC__)
#define FSILS_DEV_TEST_NOINLINE __attribute__((noinline))
#else
#define FSILS_DEV_TEST_NOINLINE
#endif

FSILS_DEV_TEST_NOINLINE void* operator new(std::size_t size)
{
  if (fsils_dev_test::new_has_to_fail()) {
    throw std::bad_alloc();
  }
  void* p = std::malloc(size > 0 ? size : 1);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

FSILS_DEV_TEST_NOINLINE void operator delete(void* p) noexcept
{
  std::free(p);
}

FSILS_DEV_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept
{
  std::free(p);
}

//-----------
// MPI calls
//-----------
// The profiling interface of MPI: a program may define an MPI function
// itself and reach the one of the library by its PMPI_ name. The functions
// FSILS and the device solver call between processes are defined here; each
// notes its call where the test asked for it (MpiRecord) and passes it on
// unchanged.
//
extern "C" {

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype datatype, MPI_Op op, MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Allreduce", count, datatype, op, -1, -1, comm);
  return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

int MPI_Reduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype datatype, MPI_Op op, int root, MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Reduce", count, datatype, op, root, -1, comm);
  return PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);
}

int MPI_Isend(const void* buf, int count, MPI_Datatype datatype, int dest, int tag, MPI_Comm comm, MPI_Request* request)
{
  fsils_dev_test::note_mpi_call("MPI_Isend", count, datatype, MPI_OP_NULL, dest, tag, comm);
  return PMPI_Isend(buf, count, datatype, dest, tag, comm, request);
}

int MPI_Irecv(void* buf, int count, MPI_Datatype datatype, int source, int tag, MPI_Comm comm, MPI_Request* request)
{
  fsils_dev_test::note_mpi_call("MPI_Irecv", count, datatype, MPI_OP_NULL, source, tag, comm);
  return PMPI_Irecv(buf, count, datatype, source, tag, comm, request);
}

int MPI_Send(const void* buf, int count, MPI_Datatype datatype, int dest, int tag, MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Send", count, datatype, MPI_OP_NULL, dest, tag, comm);
  return PMPI_Send(buf, count, datatype, dest, tag, comm);
}

int MPI_Recv(void* buf, int count, MPI_Datatype datatype, int source, int tag, MPI_Comm comm, MPI_Status* status)
{
  fsils_dev_test::note_mpi_call("MPI_Recv", count, datatype, MPI_OP_NULL, source, tag, comm);
  return PMPI_Recv(buf, count, datatype, source, tag, comm, status);
}

int MPI_Wait(MPI_Request* request, MPI_Status* status)
{
  fsils_dev_test::note_mpi_call("MPI_Wait", 0, MPI_DATATYPE_NULL, MPI_OP_NULL, -1, -1, MPI_COMM_NULL);
  return PMPI_Wait(request, status);
}

int MPI_Barrier(MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Barrier", 0, MPI_DATATYPE_NULL, MPI_OP_NULL, -1, -1, comm);
  return PMPI_Barrier(comm);
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount, MPI_Datatype recvtype,
    MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Allgather", sendcount, sendtype, MPI_OP_NULL, -1, -1, comm);
  return PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Allgatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, const int recvcounts[], const int displs[],
    MPI_Datatype recvtype, MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Allgatherv", sendcount, sendtype, MPI_OP_NULL, -1, -1, comm);
  return PMPI_Allgatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs, recvtype, comm);
}

int MPI_Gather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount, MPI_Datatype recvtype, int root,
    MPI_Comm comm)
{
  fsils_dev_test::note_mpi_call("MPI_Gather", sendcount, sendtype, MPI_OP_NULL, root, -1, comm);
  return PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm);
}

// The communicator this call makes is the one a record names node_comm,
// until it is freed.
int MPI_Comm_split_type(MPI_Comm comm, int split_type, int key, MPI_Info info, MPI_Comm* newcomm)
{
  fsils_dev_test::note_mpi_call("MPI_Comm_split_type", 0, MPI_DATATYPE_NULL, MPI_OP_NULL, -1, -1, comm);
  const int result = PMPI_Comm_split_type(comm, split_type, key, info, newcomm);
  fsils_dev_test::note_split(*newcomm);
  return result;
}

int MPI_Comm_free(MPI_Comm* comm)
{
  fsils_dev_test::note_mpi_call("MPI_Comm_free", 0, MPI_DATATYPE_NULL, MPI_OP_NULL, -1, -1, *comm);
  fsils_dev_test::note_free(*comm);
  return PMPI_Comm_free(comm);
}

};
