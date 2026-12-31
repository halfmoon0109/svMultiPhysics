// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Solver layer of the FSILS device solver: GMRES and CG of FSILS written
// against the device interface of fsils_dev.h.
//
// This is ordinary C++ for the host compiler; nothing here is device code.
// The vectors of a solve live behind a Backend, everything else stays on
// the host as in FSILS: the Hessenberg matrix and its rotations, the
// tolerances, and all of MPI (the exchange of the values of shared nodes
// goes through host buffers, so no GPU-aware MPI is needed).
//
// The first part of this header is what FSILS itself calls. The second
// part, the classes the entry points are made of, is public for the test
// program (fsils_dev_test.cpp), which compares each of their operations
// with the FSILS routine it replaces.
//
// Environment switches. They are read at the first call of solve() and
// kept until finalize(); a value that is not listed is an error. Each
// process reads its own environment. At that first call the processes
// compare what they read (one MPI_Allreduce when there is more than one
// process, also when no device is asked for), and switches that differ
// between them are an error on every process. SV_FSILS_DEVICE_ID is not
// compared.
//
//   SV_FSILS_DEVICE          off (default) | host | cuda
//                            host: the CPU stand-in for a device, cuda: a GPU
//   SV_FSILS_DEVICE_ORTH     cgs2 (default) | mgs
//                            orthogonalisation of GMRES, see Orthogonalisation
//   SV_FSILS_DEVICE_REDUCE   serial | grid
//                            order in which the host back end adds up dot
//                            products: as FSILS does (default for host), or as
//                            a GPU does (the only order of cuda)
//   SV_FSILS_DEVICE_SYNC     1: wait for the device after every launch, so
//                            that a fault is reported where it happened
//   SV_FSILS_DEVICE_ID       n: the CUDA device of this process (normally the
//                            same value is given to all). Default: the
//                            processes of a node that see the same devices,
//                            in blocks over those devices
//   SV_FSILS_DEVICE_PROFILE  1: calls and seconds per kind of operation at the
//                            end (implies waiting after every launch)
//
// With SV_FSILS_DEVICE unset or 'off' none of the others is looked at and
// FSILS solves every system exactly as it does without this layer.

#ifndef FSILS_DEV_SOLVER_H
#define FSILS_DEV_SOLVER_H

#include "fsils_dev.h"

#include "fils_struct.hpp"

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fsils_dev {

//--------------------
// What FSILS calls
//--------------------

// Called by fsils_solve() in place of its Krylov solver, after the
// preconditioner has been applied on the host. Returns true if the solve
// was done on a device: R then holds the solution and ls.RI what the CPU
// solver would have left there. Returns false if no device was asked for,
// or if the device path does not cover this solve: the NS and BICGS
// solvers, a number of unknowns per node other than 3 or 4, GMRES with a
// Krylov space of dimension below 1, or coupled faces that cannot be put
// on a device (a node that two of them update or that one of them lists
// twice, faces with different numbers of components or with none, arrays
// that do not have the sizes FSILS gives them). Nothing was changed then,
// the caller runs the CPU solver, and process 0 says so once per reason. A
// solver type FSILS does not know is left to the caller without a word;
// fsils_solve reports it.
//
// A request that cannot be honoured (an unknown value of a switch, 'cuda'
// in a build without CUDA, no usable device) and any error of the device
// are exceptions. Their text is written to stderr with the rank of the
// process before they leave this function, because the solver prints an
// exception on process 0 only. It is written as one line with one call, so
// that the lines of processes that fail together are not mixed.
bool solve(fsi_linear_solver::FSILS_lhsType& lhs, fsi_linear_solver::FSILS_lsType& ls, const int dof,
    const Array<double>& Val, Array<double>& R);

// Called by fsils_lhs_create() and fsils_lhs_free(): forgets the device
// copy of the structure of 'lhs' and gives its device memory back.
void invalidate(const fsi_linear_solver::FSILS_lhsType& lhs);

// Called by FsilsLinearAlgebra::finalize(), before MPI_Finalize: process 0
// prints what was done, all device memory is released and the back end is
// shut down. Without a device there is nothing to print or release. In
// both cases the switches are forgotten: the next solve reads them again.
// May be called repeatedly.
void finalize();

// Runs fn. An exception that leaves it is written to stderr with the rank
// of this process and thrown on with that text; the three functions above
// do all their work through this one. A SolverError passes unchanged. (A
// process that cannot read its own switches writes that line earlier,
// before it compares them with those of the others.)
void guarded(const std::function<void()>& fn);

//---------------------------------
// For the test program from here
//---------------------------------

// The rank of this process among the processes of 'comm' that give the
// same key, counted in the order of their ranks in 'comm', and the number
// of those processes. Every process of 'comm' calls it at the same time
// (one MPI_Allgather of the lengths of the keys, one MPI_Allgatherv of
// their characters: the keys themselves are compared; together they must
// have fewer than 2^31 characters). The solver layer calls it with the
// processes of a node and, as the key, the CUDA devices a process can see:
// the result is Options::local_rank and Options::local_size.
void place_among_same(const MPI_Comm comm, const std::string& key, int& rank, int& size);

// Which process has which device, for the log. Every process of 'comm'
// calls it at the same time with the name of its node, as MPI gives it,
// and what tells its device from the others of that node
// (Backend::device(); empty: none; of a longer text the first 95
// characters count). Process 0 of 'comm' gets one line per node, each
// ending in a new line, with the devices of the node and the ranks of
// their processes in 'comm'; it gets nothing if no process has a device,
// and every other process gets nothing (one MPI_Gather).
std::string devices_of_processes(const MPI_Comm comm, const std::string& node, const std::string& device);

// An error of the linear system, not of the device: thrown with the text
// of the CPU solver, by every process at once, and printed by the solver
// as it prints the one of the CPU solver.
class SolverError : public std::runtime_error
{
  public:
    explicit SolverError(const std::string& text) : std::runtime_error(text) {}
};

// How GMRES makes a new Krylov vector orthogonal to the earlier ones.
//
//   mgs   modified Gram-Schmidt, the sequence of FSILS: for every earlier
//         vector one dot product and one update. With the host back end in
//         the order of FSILS the solve has the bits of the CPU solver,
//         unless the compiler fuses a*b+c in FSILS itself (the device
//         sources are compiled without that, see the CMake file).
//   cgs2  classical Gram-Schmidt, applied twice: all dot products of a pass
//         in one launch and one MPI reduction, all updates in a second
//         launch. Four launches per Krylov vector instead of two for every
//         earlier vector; the Hessenberg matrix differs from the one of mgs
//         by rounding.
enum class Orthogonalisation { cgs2, mgs };

// What the solver layer has done, by kind of operation.
struct Profile
{
  enum Class { product, halo, faces, reductions, updates, transfers, nClasses };

  // Seconds are measured only when this is set. They are attributable only
  // if the back end waits after every launch (Options::sync).
  bool timed = false;

  long calls[nClasses] = {0, 0, 0, 0, 0, 0};
  double seconds[nClasses] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

// The column h(0..i+1, i) of the Hessenberg matrix that every Arnoldi step
// produced, before the rotations are applied to it.
struct ArnoldiTrace
{
  std::vector<std::vector<double>> columns;
};

// The faces of a solve in the flattened form of Backend::matrix_set_faces:
// the coupled ones with the two vectors add_bc_mul uses, the others without
// entries. Face f is face f of the lhs.
struct FaceLists
{
  // Components of a face entry: min(face.dof, dof), the same for every
  // coupled face.
  int ncomp = 0;

  // gather: face.flowrate_derivative_node_indices and
  // face.scaled_flowrate_derivative; scatter: face.glob and
  // face.scaled_unit_pressure_load.
  std::vector<int> gOff, gNode, sOff, sNode;
  std::vector<double> gVal, sVal;

  // Per face: face.res if the face is coupled, 0 otherwise.
  std::vector<double> coef;

  // Is any face coupled? The same on every process.
  bool coupled = false;

  int count() const
  {
    return static_cast<int>(coef.size());
  }
};

// Fills 'faces' from the faces of 'lhs', using the scaled vectors of the
// coupled ones as the preconditioner left them. Returns 0, or the reason
// why these faces cannot be put on a device (face_problem_text). The answer
// is that of this process; another process may have a different one.
int flatten_faces(const fsi_linear_solver::FSILS_lhsType& lhs, const int dof, FaceLists& faces);

const char* face_problem_text(const int problem);

//--------
// System
//--------
// The device copy of one FSILS matrix: the structure and the halo lists,
// made once from an lhs; values and coupled faces, sent for every solve;
// and the work vectors of the solvers. Its operations are the FSILS
// routines they are named after in the comments, MPI included.
//
class System
{
  public:
    System(Backend& be, const fsi_linear_solver::FSILS_lhsType& lhs, const int dof, Profile& profile);
    ~System();

    System(const System&) = delete;
    System& operator=(const System&) = delete;

    // False once 'lhs' is no longer what this copy was made from, as far as
    // sizes and addresses show it.
    bool matches(const fsi_linear_solver::FSILS_lhsType& lhs) const;

    // Gives the device memory back. The destructor does the same, but
    // reports a failure on stderr instead of throwing.
    void release();

    // For every solve: the values of the matrix, dof*dof for each block.
    void set_values(const Array<double>& Val);

    // For every solve that applies the coupled faces; lists in which no
    // face is coupled remove them.
    void set_faces(const FaceLists& faces);

    // 'count' work vectors, one after the other. They are kept between
    // solves and replaced by more when a solve needs more; their contents
    // are undefined.
    double* work(const size_t count);

    Backend& backend() const
    {
      return be_;
    }

    const Matrix* matrix() const
    {
      return A_;
    }

    // Values of a vector, dof*nNo.
    size_t len() const
    {
      return len_;
    }

    // y = K x with the contributions of the other processes
    // (spar_mul::fsils_spar_mul_vv).
    void mul(const double* x, double* y);

    // Adds to the values of every shared node those the other processes
    // hold for it (fsils_commuv).
    void commu(double* x);

    // y = y + sum over the coupled faces of res s (g . x), with s the scaled
    // unit pressure load and g the scaled flow rate derivative of the face
    // (add_bc_mul::add_bc_mul with BCOP_TYPE_ADD).
    void add_bc(const double* x, double* y);

    // Over the nodes all processes own (dot::fsils_dot_v, norm::fsi_ls_normv).
    double dot(const double* u, const double* v);
    double norm(const double* u);

    // out[j] = dot(U_j, w) for the 'count' vectors that start at U, with
    // one launch and one MPI reduction for all of them.
    void mdot(const double* U, const int count, const double* w, double* out);

    // Element-wise operations and transfers of the back end, counted for
    // the profile.
    void axpy(const double a, const double* x, double* y);
    void scal(const double a, double* x);
    void div(const double a, double* x);
    void copy(const double* x, double* y);
    void sub_rev(const double* r, double* u);
    void maxpy(const double* U, const int count, const double* coef, double* w);
    void zero(double* x);
    void upload(double* x, const Array<double>& h);
    void download(Array<double>& h, const double* x);

  private:
    Backend& be_;
    Profile& profile_;
    Matrix* A_ = nullptr;
    int dof_ = 0;
    size_t len_ = 0;

    // What the lhs looked like when the copy was made.
    int nNo_ = 0;
    int mynNo_ = 0;
    int nnz_ = 0;
    const int* rowPtr_ = nullptr;
    const int* colPtr_ = nullptr;
    int nTasks_ = 1;
    MPI_Comm comm_ = MPI_COMM_NULL;
    std::vector<const int*> reqPtr_;

    // Halo exchange: request i talks to process reqRank_[i] about the
    // buffer positions [reqOff_[i], reqOff_[i+1]).
    std::vector<int> reqRank_, reqOff_;
    std::vector<double> sBuf_, rBuf_;
    std::vector<MPI_Request> sReq_, rReq_;

    // Coupled faces of the current solve: is there one, the coefficient of
    // every face, and the sums of this process and of all processes.
    bool fCoupled_ = false;
    std::vector<double> fCoef_, fSum_, fSumAll_;

    double* work_ = nullptr;
    size_t workCount_ = 0;
    std::vector<double> local_;
};

struct SolverOptions
{
  Orthogonalisation orth = Orthogonalisation::cgs2;

  // Measure seconds for the profile.
  bool timed = false;
};

//--------
// Solver
//--------
// gmres::gmres_v and cgrad::cgrad_v on a back end, with the device copies
// of the systems they have solved so far.
//
class Solver
{
  public:
    // The back end must outlive the solver.
    Solver(Backend& be, const SolverOptions& options);
    ~Solver();

    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    // gmres::gmres_v. Returns false, with nothing changed and the reason in
    // why_not(), if the Krylov space has a dimension below 1 or the coupled
    // faces of this solve cannot be put on a device; every process returns
    // the same.
    bool gmres_v(fsi_linear_solver::FSILS_lhsType& lhs, fsi_linear_solver::FSILS_subLsType& ls, const int dof,
        const Array<double>& Val, Array<double>& R);

    // cgrad::cgrad_v
    void cgrad_v(fsi_linear_solver::FSILS_lhsType& lhs, fsi_linear_solver::FSILS_subLsType& ls, const int dof,
        const Array<double>& K, Array<double>& R);

    const std::string& why_not() const
    {
      return whyNot_;
    }

    // The device copy for (lhs, dof), made at the first request and again
    // when the lhs has changed.
    System& system(const fsi_linear_solver::FSILS_lhsType& lhs, const int dof);

    // Forgets the device copies made from 'lhs'.
    void invalidate(const fsi_linear_solver::FSILS_lhsType& lhs);

    // Forgets all device copies.
    void release();

    const Profile& profile() const
    {
      return profile_;
    }

    // How often the structure of a matrix was sent to the device.
    long structure_copies() const
    {
      return structureCopies_;
    }

    // When set, every Arnoldi step of gmres_v adds its column.
    ArnoldiTrace* trace = nullptr;

    // Called once, when the first solve has everything on the device and is
    // about to iterate.
    std::function<void()> after_setup;

  private:
    void orthogonalize_(System& sys, double* u, const int i, Array<double>& h);
    void setup_done_();

    Backend& be_;
    SolverOptions opt_;
    Profile profile_;
    std::map<std::pair<const fsi_linear_solver::FSILS_lhsType*, int>, std::unique_ptr<System>> systems_;
    std::string whyNot_;
    long structureCopies_ = 0;
    std::vector<double> h1_, h2_, coef_;
};

};

#endif
