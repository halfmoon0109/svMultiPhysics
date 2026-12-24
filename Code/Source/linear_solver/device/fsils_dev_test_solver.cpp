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
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fsils_dev_test {

namespace {

using namespace fsi_linear_solver;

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

Vector<int> to_vector(const std::vector<int>& v)
{
  Vector<int> out(static_cast<int>(v.size()));
  for (size_t i = 0; i < v.size(); i++) {
    out(static_cast<int>(i)) = v[i];
  }
  return out;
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

  // Makes the lhs (again).
  void create(const int nFaces)
  {
    Vector<int> gNodes = to_vector(part.gnode), rowPtr = to_vector(part.rowPtr), colPtr = to_vector(part.colPtr);
    fsils_lhs_create(lhs, commu, mesh.gnNo, part.nNo(), part.nnz(), gNodes, rowPtr, colPtr, nFaces);
  }

  // Another mesh, or another order of the nodes, in the same lhs.
  void recreate(const Mesh& m, const int nFaces, const std::uint64_t order)
  {
    fsils_lhs_free(lhs);
    mesh = m;
    part = make_part(m, order);
    create(nFaces);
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
  const std::uint64_t k = (family == Family::spd) ? key(seed, static_cast<std::uint64_t>(cell), std::min(u, v), std::max(u, v))
      : key(seed, static_cast<std::uint64_t>(cell), u, v);
  return ((i == j) ? -1.0 : 0.0) + 0.125 * dyadic(k);
}

//---------------
// matrix_values
//---------------
// The values FSILS gets from this process: the sum over its cells.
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
Array<double> global_vector(const Problem& p, const int dof, const std::uint64_t seed)
{
  Array<double> v(dof, p.lhs.nNo);
  for (int a = 0; a < p.part.nNo(); a++) {
    for (int i = 0; i < dof; i++) {
      v(i, p.lhs.map(a)) = dyadic(key(seed, static_cast<std::uint64_t>(p.part.gnode[a]), static_cast<std::uint64_t>(i)));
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
  std::uint64_t state = key(seed, static_cast<std::uint64_t>(rank));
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

//-------------------
// BackendUnderTest
//-------------------
// A back end with the options of one run of the tests.
//
struct BackendUnderTest
{
  std::string label;
  bool serialOrder = false;  // reductions add up in the order of FSILS
  std::unique_ptr<fsils_dev::Backend> be;
};

std::unique_ptr<fsils_dev::Backend> make_backend(const bool grid, const bool reverse)
{
  fsils_dev::Options options;
  options.grid_reduce = grid;
  options.reverse = reverse;
  if (args.backend == "cuda") {
    return std::unique_ptr<fsils_dev::Backend>(fsils_dev::make_cuda_backend(options));
  }
  return std::unique_ptr<fsils_dev::Backend>(fsils_dev::make_host_backend(options));
}

// Does FSILS itself, as it was compiled, fuse a*b+c? See fsils_uses_fma().
bool fsils_fused = false;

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

// Host copy of a device vector.
Array<double> fetch(fsils_dev::System& sys, const int dof, const int nNo, const double* d)
{
  Array<double> h(dof, nNo);
  sys.download(h, d);
  return h;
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
  const int nNo = lhs.nNo;
  const bool exact = b.serialOrder && !fsils_fused;

  fsils_dev::Profile profile;
  fsils_dev::System sys(*b.be, lhs, dof, profile);
  check(sys.len() == static_cast<size_t>(dof) * static_cast<size_t>(nNo), where + "System::len is dof times the nodes of the lhs");
  check(sys.matches(lhs), where + "System::matches the lhs it was made from");

  const Array<double> Val = matrix_values(p, dof, Family::general, 11);
  sys.set_values(Val);
  const size_t len = sys.len();
  double* w = sys.work(6);

  // mul
  const Array<double> X = global_vector(p, dof, 21);
  Array<double> KX(dof, nNo);
  spar_mul::fsils_spar_mul_vv(lhs, lhs.rowPtr, lhs.colPtr, dof, Val, X, KX);
  sys.upload(w, X);
  sys.mul(w, w + len);
  check_elementwise(fetch(sys, dof, nNo, w + len), KX, where + "System::mul gives what fsils_spar_mul_vv gives");

  // commu
  Array<double> C = local_vector(p, dof, 22);
  sys.upload(w, C);
  sys.commu(w);
  fsils_commuv(lhs, dof, C);
  check_elementwise(fetch(sys, dof, nNo, w), C, where + "System::commu gives what fsils_commuv gives");

  // dot and norm
  const Array<double> U = local_vector(p, dof, 23), V = local_vector(p, dof, 24);
  sys.upload(w, U);
  sys.upload(w + len, V);
  const double dotDev = sys.dot(w, w + len);
  const double dotRef = dot::fsils_dot_v(dof, lhs.mynNo, lhs.commu, U, V);
  const double normDev = sys.norm(w);
  const double normRef = norm::fsi_ls_normv(dof, lhs.mynNo, lhs.commu, U);
  if (exact) {
    check_same_bits(&dotRef, &dotDev, 1, where + "System::dot has the bits of fsils_dot_v");
    check_same_bits(&normRef, &normDev, 1, where + "System::norm has the bits of fsi_ls_normv");
  } else {
    // Relative to the norms of the vectors: the terms cancel.
    const double scale = normRef * norm::fsi_ls_normv(dof, lhs.mynNo, lhs.commu, V);
    const double a[2] = {scale, dotRef}, d[2] = {scale, dotDev};
    check_close(a, d, 2, 1.0e-13, where + "System::dot is fsils_dot_v up to rounding");
    check_close(&normRef, &normDev, 1, 1.0e-13, where + "System::norm is fsi_ls_normv up to rounding");
  }
}

};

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

  std::vector<BackendUnderTest> backends;
  {
    BackendUnderTest b;
    b.label = args.backend + ", order of FSILS";
    b.serialOrder = (args.backend == "host");
    b.be = make_backend(false, false);
    backends.push_back(std::move(b));
  }

  const std::vector<Mesh> meshes = make_meshes();
  for (const Mesh& mesh : meshes) {
    Problem p(mesh, 0);
    if (rank == 0 && args.verbose) {
      std::printf("mesh '%s': %d nodes\n", mesh.name.c_str(), mesh.gnNo);
    }
    for (const int dof : {3, 4}) {
      for (BackendUnderTest& b : backends) {
        test_operations(p, dof, b);
      }
    }
  }
}

};
