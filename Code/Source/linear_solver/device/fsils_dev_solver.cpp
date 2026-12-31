// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Solver layer of the FSILS device solver, see fsils_dev_solver.h.
//
// gmres_v and cgrad_v below follow gmres::gmres_v (gmres.cpp) and
// cgrad::cgrad_v (cgrad.cpp) statement by statement. A statement that works
// on whole vectors is one call of the back end; the statements between them
// are the ones of FSILS. The MPI calls are those of the routines replaced,
// with the same arguments and in the same order (fsils_commuv, fsils_dot_v,
// fsi_ls_normv, add_bc_mul), so that with the host back end adding up in
// the order of FSILS the result does not differ from the CPU solver.

#include "fsils_dev_solver.h"

#include "add_bc_mul.h"
#include "fsils_api.hpp"
#include "norm.h"

#include "CmMod.h"

#include "mpi.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <math.h>
#include <set>

namespace fsils_dev {

using namespace fsi_linear_solver;

namespace {

// Reasons for which the coupled faces of a solve stay on the CPU. The
// processes agree on the largest of their numbers.
enum FaceProblem { faces_fine = 0, faces_without_components = 1, faces_of_mixed_size = 2, faces_share_a_node = 3,
    faces_of_unknown_shape = 4 };

// The tag fsils_commuv uses.
const int halo_tag = 1;

// Who is talking: defined with the dispatch, at the end of this file.
std::string process_name();

//------------
// say_stderr
//------------
// Writes one line to stderr with one call. stderr is not buffered, and a C
// library may hand a formatted line to the system in pieces (glibc 2.39
// does, 128 bytes at a time): the pieces of processes that speak at the
// same moment would be mixed in the stderr they share. Does not throw:
// without the memory to put the line and its end together, the two are
// written one after the other.
//
void say_stderr(const std::string& line) noexcept
{
  try {
    std::fputs((line + "\n").c_str(), stderr);
  } catch (...) {
    std::fputs(line.c_str(), stderr);
    std::fputs("\n", stderr);
  }
  std::fflush(stderr);
}

//-----------
// SaidError
//-----------
// An error whose line this process has written to stderr already;
// guarded() passes it on as it is.
//
class SaidError : public std::runtime_error
{
  public:
    explicit SaidError(const std::string& text) : std::runtime_error(text) {}
};

//-------
// Timed
//-------
// Counts one operation of a class for the profile and, if seconds are
// wanted, measures it. The back end waits after every launch in that case,
// so the time covers what the device did.
//
class Timed
{
  public:
    Timed(Profile& profile, const Profile::Class c)
      : profile_(profile), class_(c), start_(profile.timed ? MPI_Wtime() : 0.0)
    {
    }

    ~Timed()
    {
      profile_.calls[class_]++;
      if (profile_.timed) {
        profile_.seconds[class_] += MPI_Wtime() - start_;
      }
    }

  private:
    Profile& profile_;
    Profile::Class class_;
    double start_;
};

};

//-------------------
// face_problem_text
//-------------------
//
const char* face_problem_text(const int problem)
{
  switch (problem) {
    case faces_fine:
      return "";
    case faces_without_components:
      return "a coupled face without components";
    case faces_of_mixed_size:
      return "coupled faces with different numbers of components";
    case faces_share_a_node:
      return "a node that belongs to two coupled faces (or twice to one)";
    case faces_of_unknown_shape:
      return "a coupled face whose arrays do not have the sizes FSILS gives them";
    default:
      return "coupled faces the device path does not know";
  }
}

//---------------
// flatten_faces
//---------------
// The faces as add_bc_mul uses them: for a coupled face the entries of its
// first loop (the scaled flow rate derivative at the nodes this process
// owns; a node may come more than once) and of its second loop (the scaled
// unit pressure load at every node of the face on this process), each in
// the order of that loop. A face that is not coupled has no entries, but
// keeps its place: add_bc_mul adds up one sum for every face of the lhs.
//
int flatten_faces(const FSILS_lhsType& lhs, const int dof, FaceLists& faces)
{
  faces = FaceLists();
  const int nFaces = lhs.nFaces;
  faces.gOff.assign(static_cast<size_t>(nFaces) + 1, 0);
  faces.sOff.assign(static_cast<size_t>(nFaces) + 1, 0);
  faces.coef.assign(static_cast<size_t>(nFaces), 0.0);

  // What every process finds alike: the number of components.
  for (int faIn = 0; faIn < nFaces; faIn++) {
    const auto& face = lhs.face[faIn];
    if (!face.coupledFlag) {
      continue;
    }
    faces.coupled = true;
    const int ncomp = std::min(face.dof, dof);
    if (ncomp < 1) {
      return faces_without_components;
    }
    if (faces.ncomp == 0) {
      faces.ncomp = ncomp;
    } else if (faces.ncomp != ncomp) {
      return faces_of_mixed_size;
    }
  }
  if (!faces.coupled) {
    return faces_fine;
  }

  const int ncomp = faces.ncomp;
  for (int faIn = 0; faIn < nFaces; faIn++) {
    const auto& face = lhs.face[faIn];
    if (face.coupledFlag) {
      const int nGather = face.scaled_flowrate_derivative.ncols();
      const int nScatter = face.nNo;
      if (face.flowrate_derivative_node_indices.size() < nGather || (nGather > 0
          && face.scaled_flowrate_derivative.nrows() < ncomp) || face.glob.size() < nScatter || (nScatter > 0
          && (face.scaled_unit_pressure_load.nrows() < ncomp || face.scaled_unit_pressure_load.ncols() < nScatter))) {
        return faces_of_unknown_shape;
      }
      for (int a = 0; a < nGather; a++) {
        faces.gNode.push_back(face.flowrate_derivative_node_indices(a));
        for (int i = 0; i < ncomp; i++) {
          faces.gVal.push_back(face.scaled_flowrate_derivative(i, a));
        }
      }
      for (int a = 0; a < nScatter; a++) {
        faces.sNode.push_back(face.glob(a));
        for (int i = 0; i < ncomp; i++) {
          faces.sVal.push_back(face.scaled_unit_pressure_load(i, a));
        }
      }
      faces.coef[faIn] = face.res;
    }
    faces.gOff[faIn + 1] = static_cast<int>(faces.gNode.size());
    faces.sOff[faIn + 1] = static_cast<int>(faces.sNode.size());
  }

  // One thread per scatter entry updates its node: no node may come twice.
  std::vector<int> target(faces.sNode);
  std::sort(target.begin(), target.end());
  if (std::adjacent_find(target.begin(), target.end()) != target.end()) {
    return faces_share_a_node;
  }
  return faces_fine;
}

//--------
// System
//--------
//
System::System(Backend& be, const FSILS_lhsType& lhs, const int dof, Profile& profile)
  : be_(be), profile_(profile), dof_(dof)
{
  nNo_ = lhs.nNo;
  mynNo_ = lhs.mynNo;
  nnz_ = lhs.nnz;
  rowPtr_ = lhs.rowPtr.data();
  colPtr_ = lhs.colPtr.data();
  nTasks_ = lhs.commu.nTasks;
  comm_ = lhs.commu.comm;

  // The lists of fsils_commuv, the requests one after the other. Like
  // fsils_commuv, a single process and a process without neighbours have
  // nothing to exchange.
  std::vector<int> packNode;
  reqOff_.push_back(0);
  if (lhs.commu.nTasks != 1 && lhs.cS.size() != 0) {
    for (int i = 0; i < lhs.nReq; i++) {
      for (int j = 0; j < lhs.cS[i].n; j++) {
        packNode.push_back(lhs.cS[i].ptr(j));
      }
      reqRank_.push_back(lhs.cS[i].iP);
      reqOff_.push_back(static_cast<int>(packNode.size()));
      reqPtr_.push_back(lhs.cS[i].ptr.data());
    }
  }
  const int nPack = static_cast<int>(packNode.size());

  // For the unpacking every node once, with the buffer positions that
  // belong to it in ascending order: the order in which fsils_commuv adds
  // what the neighbours sent (request after request).
  std::vector<int> haloNode, haloOff, haloPos(static_cast<size_t>(nPack));
  {
    std::vector<int> slot(static_cast<size_t>(nNo_), -1);
    std::vector<int> count;
    for (int p = 0; p < nPack; p++) {
      const int k = packNode[p];
      if (k < 0 || k >= nNo_) {
        throw std::runtime_error("[fsils_dev] the communication lists of the lhs name node " + std::to_string(k)
            + ", which is not one of its " + std::to_string(nNo_) + " nodes");
      }
      if (slot[k] < 0) {
        slot[k] = static_cast<int>(haloNode.size());
        haloNode.push_back(k);
        count.push_back(0);
      }
      count[slot[k]]++;
    }
    haloOff.push_back(0);
    for (size_t h = 0; h < haloNode.size(); h++) {
      haloOff.push_back(haloOff[h] + count[h]);
    }
    std::vector<int> next(haloOff.begin(), haloOff.end() - 1);
    for (int p = 0; p < nPack; p++) {
      haloPos[next[slot[packNode[p]]]++] = p;
    }
  }

  A_ = be_.matrix_create(dof, nNo_, mynNo_, nnz_, rowPtr_, colPtr_);
  try {
    be_.matrix_set_halo(A_, nPack, packNode.data(), static_cast<int>(haloNode.size()), haloNode.data(), haloOff.data(),
        haloPos.data());
    len_ = be_.vec_len(A_);
  } catch (...) {
    Matrix* A = A_;
    A_ = nullptr;
    be_.matrix_destroy(A);
    throw;
  }

  sBuf_.resize(static_cast<size_t>(dof) * static_cast<size_t>(nPack));
  rBuf_.resize(static_cast<size_t>(dof) * static_cast<size_t>(nPack));
  sReq_.resize(reqRank_.size());
  rReq_.resize(reqRank_.size());
}

System::~System()
{
  // A destructor does not throw: the error is said, by the process it
  // happened on, and nothing else is done about it. Where there is not the
  // memory to put that line together, or the error is none that has a text,
  // a line that needs neither is written in its place: nothing was written
  // before, since say_stderr() does not throw.
  try {
    try {
      release();
    } catch (const std::exception& e) {
      say_stderr("[fsils_dev] " + process_name() + ": " + e.what() + " (while a device copy of an FSILS matrix was destroyed)");
    }
  } catch (...) {
    std::fputs("[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no text, to say which)\n", stderr);
    std::fflush(stderr);
  }
}

//---------
// matches
//---------
// The structure of an lhs has no version number. What can be compared for
// free are its sizes and the addresses of its lists; an lhs that was made
// again reaches this layer through invalidate() in any case.
//
bool System::matches(const FSILS_lhsType& lhs) const
{
  if (lhs.nNo != nNo_ || lhs.mynNo != mynNo_ || lhs.nnz != nnz_ || lhs.rowPtr.data() != rowPtr_
      || lhs.colPtr.data() != colPtr_ || lhs.commu.nTasks != nTasks_ || lhs.commu.comm != comm_) {
    return false;
  }
  const bool exchanges = (lhs.commu.nTasks != 1 && lhs.cS.size() != 0);
  const size_t nReq = exchanges ? static_cast<size_t>(lhs.nReq) : 0;
  if (nReq != reqRank_.size()) {
    return false;
  }
  for (size_t i = 0; i < nReq; i++) {
    if (lhs.cS[i].iP != reqRank_[i] || lhs.cS[i].n != reqOff_[i+1] - reqOff_[i] || lhs.cS[i].ptr.data() != reqPtr_[i]) {
      return false;
    }
  }
  return true;
}

//---------
// release
//---------
//
void System::release()
{
  if (work_ != nullptr) {
    double* work = work_;
    work_ = nullptr;
    workCount_ = 0;
    be_.vec_destroy(work);
  }
  if (A_ != nullptr) {
    Matrix* A = A_;
    A_ = nullptr;
    be_.matrix_destroy(A);
  }
}

//------------
// set_values
//------------
//
void System::set_values(const Array<double>& Val)
{
  if (nnz_ > 0 && (Val.nrows() != dof_ * dof_ || Val.ncols() != nnz_)) {
    throw std::runtime_error("[fsils_dev] the matrix values are " + std::to_string(Val.nrows()) + " x "
        + std::to_string(Val.ncols()) + ", expected " + std::to_string(dof_ * dof_) + " x " + std::to_string(nnz_));
  }
  const Timed timed(profile_, Profile::transfers);
  be_.matrix_set_values(A_, Val.data());
}

//-----------
// set_faces
//-----------
// Without a coupled face the back end is told that there are no faces, and
// add_bc() returns at once, as add_bc_mul does.
//
void System::set_faces(const FaceLists& faces)
{
  const Timed timed(profile_, Profile::transfers);
  const int nFaces = faces.coupled ? faces.count() : 0;
  be_.matrix_set_faces(A_, nFaces, faces.ncomp, faces.gOff.data(), faces.gNode.data(), faces.gVal.data(),
      faces.sOff.data(), faces.sNode.data(), faces.sVal.data());
  fCoupled_ = faces.coupled;
  fCoef_ = faces.coef;
  fSum_.assign(static_cast<size_t>(nFaces), 0.0);
  fSumAll_.assign(static_cast<size_t>(nFaces), 0.0);
}

//------
// work
//------
// The old vectors are given back before the new ones are made: both at
// once need not fit.
//
double* System::work(const size_t count)
{
  if (count > workCount_) {
    if (work_ != nullptr) {
      double* old = work_;
      work_ = nullptr;
      workCount_ = 0;
      be_.vec_destroy(old);
    }
    work_ = be_.vec_create(A_, count);
    workCount_ = count;
  }
  return work_;
}

//-----
// mul
//-----
// fsils_spar_mul_vv: the product of the rows this process holds, then
// fsils_commuv.
//
void System::mul(const double* x, double* y)
{
  {
    const Timed timed(profile_, Profile::product);
    be_.spmv(A_, x, y);
  }
  commu(y);
}

//-------
// commu
//-------
// fsils_commuv: the device packs what the neighbours need into one buffer,
// which comes to the host in one copy; the requests are sent and received
// from host memory as fsils_commuv does it, and what arrived goes back in
// one copy and is added on the device.
//
void System::commu(double* x)
{
  const int nReq = static_cast<int>(reqRank_.size());
  if (nReq == 0) {
    return;
  }
  const Timed timed(profile_, Profile::halo);
  be_.halo_pack(A_, x, sBuf_.data());

  for (int i = 0; i < nReq; i++) {
    const size_t first = static_cast<size_t>(dof_) * static_cast<size_t>(reqOff_[i]);
    const int n = (reqOff_[i+1] - reqOff_[i]) * dof_;
    MPI_Irecv(rBuf_.data() + first, n, cm_mod::mpreal, reqRank_[i], halo_tag, comm_, &rReq_[i]);
    MPI_Isend(sBuf_.data() + first, n, cm_mod::mpreal, reqRank_[i], halo_tag, comm_, &sReq_[i]);
  }

  for (int i = 0; i < nReq; i++) {
    MPI_Status stat;
    MPI_Wait(&rReq_[i], &stat);
  }

  be_.halo_unpack_add(A_, rBuf_.data(), x);

  for (int i = 0; i < nReq; i++) {
    MPI_Status stat;
    MPI_Wait(&sReq_[i], &stat);
  }
}

//--------
// add_bc
//--------
// add_bc_mul with BCOP_TYPE_ADD: the sum of every face over the entries of
// this process, in one launch; the sums of all processes (fsils_bcast_v);
// the update of the face nodes, in one launch.
//
void System::add_bc(const double* x, double* y)
{
  if (!fCoupled_) {
    return;
  }
  const Timed timed(profile_, Profile::faces);
  be_.bc_gather(A_, x, fSum_.data());
  if (nTasks_ > 1) {
    MPI_Allreduce(fSum_.data(), fSumAll_.data(), static_cast<int>(fSum_.size()), cm_mod::mpreal, MPI_SUM, comm_);
    be_.bc_scatter(A_, fCoef_.data(), fSumAll_.data(), y);
  } else {
    be_.bc_scatter(A_, fCoef_.data(), fSum_.data(), y);
  }
}

//-----
// dot
//-----
// fsils_dot_v
//
double System::dot(const double* u, const double* v)
{
  const Timed timed(profile_, Profile::reductions);
  double result = be_.dot(A_, u, v);

  if (nTasks_ == 1) {
    return result;
  }

  double tmp = 0.0;
  MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);
  return tmp;
}

//------
// norm
//------
// fsi_ls_normv
//
double System::norm(const double* u)
{
  const Timed timed(profile_, Profile::reductions);
  double result = be_.dot(A_, u, u);

  if (nTasks_ != 1) {
    double tmp = 0.0;
    MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);
    result = tmp;
  }

  return sqrt(result);
}

//------
// mdot
//------
//
void System::mdot(const double* U, const int count, const double* w, double* out)
{
  const Timed timed(profile_, Profile::reductions);
  if (nTasks_ == 1) {
    be_.mdot(A_, U, count, w, out);
    return;
  }
  local_.resize(static_cast<size_t>(count));
  be_.mdot(A_, U, count, w, local_.data());
  MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_SUM, comm_);
}

//----------------------------
// element-wise and transfers
//----------------------------
//
void System::axpy(const double a, const double* x, double* y)
{
  const Timed timed(profile_, Profile::updates);
  be_.axpy(A_, a, x, y);
}

void System::scal(const double a, double* x)
{
  const Timed timed(profile_, Profile::updates);
  be_.scal(A_, a, x);
}

void System::div(const double a, double* x)
{
  const Timed timed(profile_, Profile::updates);
  be_.div(A_, a, x);
}

void System::copy(const double* x, double* y)
{
  const Timed timed(profile_, Profile::updates);
  be_.copy(A_, x, y);
}

void System::sub_rev(const double* r, double* u)
{
  const Timed timed(profile_, Profile::updates);
  be_.sub_rev(A_, r, u);
}

void System::maxpy(const double* U, const int count, const double* coef, double* w)
{
  const Timed timed(profile_, Profile::updates);
  be_.maxpy(A_, U, count, coef, w);
}

void System::zero(double* x)
{
  const Timed timed(profile_, Profile::updates);
  be_.vec_zero(A_, x);
}

void System::upload(double* x, const Array<double>& h)
{
  if (h.nrows() != dof_ || h.ncols() != nNo_) {
    if (nNo_ > 0) {
      throw std::runtime_error("[fsils_dev] a vector of " + std::to_string(h.nrows()) + " x " + std::to_string(h.ncols())
          + " values was passed for a system of " + std::to_string(dof_) + " x " + std::to_string(nNo_));
    }
  }
  const Timed timed(profile_, Profile::transfers);
  be_.vec_upload(A_, x, h.data());
}

void System::download(Array<double>& h, const double* x)
{
  const Timed timed(profile_, Profile::transfers);
  be_.vec_download(A_, h.data(), x);
}

//--------
// Solver
//--------
//
Solver::Solver(Backend& be, const SolverOptions& options) : be_(be), opt_(options)
{
  profile_.timed = options.timed;
}

Solver::~Solver()
{
}

//--------
// system
//--------
//
System& Solver::system(const FSILS_lhsType& lhs, const int dof)
{
  const std::pair<const FSILS_lhsType*, int> key(&lhs, dof);
  auto it = systems_.find(key);
  if (it != systems_.end()) {
    if (it->second->matches(lhs)) {
      return *it->second;
    }
    // The lhs was made again in the same place: the copy is stale.
    const std::unique_ptr<System> stale(std::move(it->second));
    systems_.erase(it);
    stale->release();
  }
  std::unique_ptr<System> made(new System(be_, lhs, dof, profile_));
  structureCopies_++;
  System& sys = *made;
  systems_[key] = std::move(made);
  return sys;
}

//------------
// invalidate
//------------
//
void Solver::invalidate(const FSILS_lhsType& lhs)
{
  for (auto it = systems_.begin(); it != systems_.end(); ) {
    if (it->first.first == &lhs) {
      const std::unique_ptr<System> gone(std::move(it->second));
      it = systems_.erase(it);
      gone->release();
    } else {
      ++it;
    }
  }
}

//---------
// release
//---------
//
void Solver::release()
{
  while (!systems_.empty()) {
    const std::unique_ptr<System> gone(std::move(systems_.begin()->second));
    systems_.erase(systems_.begin());
    gone->release();
  }
}

void Solver::setup_done_()
{
  if (after_setup) {
    const std::function<void()> call = after_setup;
    after_setup = nullptr;
    call();
  }
}

//----------------
// orthogonalize_
//----------------
// Makes u(:,:,i+1) orthogonal to the vectors before it, fills column i of
// the Hessenberg matrix and normalises the vector: orthogonalize_v of
// gmres.cpp.
//
void Solver::orthogonalize_(System& sys, double* u, const int i, Array<double>& h)
{
  const size_t len = sys.len();
  double* w = u + len * static_cast<size_t>(i + 1);

  if (opt_.orth == Orthogonalisation::mgs) {
    for (int j = 0; j <= i; j++) {
      const double* uj = u + len * static_cast<size_t>(j);
      h(j, i) = sys.dot(uj, w);
      sys.axpy(-h(j, i), uj, w);
    }
  } else {
    // Classical Gram-Schmidt projects on all earlier vectors at once and
    // loses orthogonality where modified Gram-Schmidt does not; a second
    // pass over the result restores it. The coefficients of the two
    // passes add up to the column of the Hessenberg matrix.
    const int n = i + 1;
    h1_.resize(static_cast<size_t>(n));
    h2_.resize(static_cast<size_t>(n));
    coef_.resize(static_cast<size_t>(n));

    sys.mdot(u, n, w, h1_.data());
    for (int j = 0; j < n; j++) {
      coef_[j] = -h1_[j];
    }
    sys.maxpy(u, n, coef_.data(), w);

    sys.mdot(u, n, w, h2_.data());
    for (int j = 0; j < n; j++) {
      coef_[j] = -h2_[j];
    }
    sys.maxpy(u, n, coef_.data(), w);

    for (int j = 0; j < n; j++) {
      h(j, i) = h1_[j] + h2_[j];
    }
  }

  h(i + 1, i) = sys.norm(w);
  sys.scal(1.0 / h(i + 1, i), w);

  if (trace != nullptr) {
    std::vector<double> column(static_cast<size_t>(i + 2));
    for (int j = 0; j <= i + 1; j++) {
      column[j] = h(j, i);
    }
    trace->columns.push_back(column);
  }
}

//---------
// gmres_v
//---------
// gmres::gmres_v. The norm of the right-hand side is taken on the host, by
// the routine gmres_v uses, before anything is sent: a solve that ends at
// once because the right-hand side is small costs no transfer. The squared
// norms of the coupled faces (face.nS) are computed where gmres_v computes
// them, by its routine: the solve does not use them, as that of gmres_v
// does not (its 'flag' is a constant false), but the lhs is left as the CPU
// solver leaves it. The Krylov vectors are device vectors of the system;
// ls.u, where gmres_v keeps its own, is not touched.
//
bool Solver::gmres_v(FSILS_lhsType& lhs, FSILS_subLsType& ls, const int dof, const Array<double>& Val, Array<double>& R)
{
  whyNot_.clear();

  // A Krylov space of dimension 0 has no first vector; the CPU solver is
  // left to deal with that.
  if (ls.sD < 1) {
    whyNot_ = "GMRES with a Krylov space of dimension " + std::to_string(ls.sD);
    return false;
  }

  // Can the coupled faces of this solve go to a device? A process answers
  // for the face nodes it holds, but all must take the same path, or their
  // MPI calls would no longer match. Which faces are coupled is the same on
  // every process, so without one there is nothing to agree on.
  FaceLists faces;
  int problem = flatten_faces(lhs, dof, faces);
  bool anyCoupled = false;
  for (int faIn = 0; faIn < lhs.nFaces; faIn++) {
    anyCoupled = anyCoupled || lhs.face[faIn].coupledFlag;
  }
  if (anyCoupled && lhs.commu.nTasks > 1) {
    int all = faces_fine;
    MPI_Allreduce(&problem, &all, 1, MPI_INT, MPI_MAX, lhs.commu.comm);
    problem = all;
  }
  if (problem != faces_fine) {
    whyNot_ = face_problem_text(problem);
    return false;
  }

  const int mynNo = lhs.mynNo;

  ls.callD = fsi_linear_solver::fsils_cpu_t();
  ls.success = false;
  double eps = norm::fsi_ls_normv(dof, mynNo, lhs.commu, R);
  ls.iNorm = eps;
  ls.fNorm = eps;
  eps = std::max(ls.absTol, ls.relTol*eps);
  ls.itr = 0;
  int last_i = 0;

  add_bc_mul::compute_coupled_face_norms(lhs, dof - 1);

  if (ls.iNorm <= ls.absTol) {
    ls.callD = std::numeric_limits<double>::epsilon();
    ls.dB = 0.0;
    ls.success = true;
    R = 0.0;
    return true;
  }

  // The system of this solve on the device. Nothing below relies on what a
  // work vector held before: X is cleared here, and every Krylov vector is
  // written by a product before it is read.
  System& sys = system(lhs, dof);
  sys.set_values(Val);
  sys.set_faces(faces);
  const size_t len = sys.len();
  double* work = sys.work(static_cast<size_t>(ls.sD) + 3);
  double* dR = work;
  double* X = work + len;
  double* u = work + 2 * len;
  sys.upload(dR, R);
  sys.zero(X);
  setup_done_();

  Array<double> h(ls.sD + 1, ls.sD);
  Vector<double> y(ls.sD), c(ls.sD), s(ls.sD), err(ls.sD + 1);

  for (int l = 0; l < ls.mItr; l++) {
    ls.dB = ls.fNorm;
    ls.itr = ls.itr + 1;
    sys.mul(X, u);

    sys.add_bc(X, u);

    // u_slice = R - u_slice
    sys.sub_rev(dR, u);

    err[0] = sys.norm(u);
    if (err[0] == 0.0) {
      throw SolverError("FSILS: A zero matrix norm has been computed. This is probably caused by ill-posed boundary conditions.");
    }

    // u_slice = u.rslice(0) / err[0]
    sys.div(err[0], u);

    for (int i = 0; i < ls.sD; i++) {
      ls.itr = ls.itr + 1;
      last_i = i;
      double* u_slice = u + len * static_cast<size_t>(i);
      double* u_slice_1 = u + len * static_cast<size_t>(i + 1);
      sys.mul(u_slice, u_slice_1);

      sys.add_bc(u_slice, u_slice_1);

      orthogonalize_(sys, u, i, h);

      for (int j = 0; j <= i-1; j++) {
        double tmp = c(j)*h(j,i) + s(j)*h(j+1,i);
        h(j+1,i) = -s(j)*h(j,i) + c(j)*h(j+1,i);
        h(j,i) = tmp;
      }

      double tmp = sqrt(h(i,i)*h(i,i) + h(i+1,i)*h(i+1,i));
      c(i) = h(i,i) / tmp;
      s(i) = h(i+1,i) / tmp;
      h(i,i) = tmp;
      h(i+1,i) = 0.0;
      err(i+1) = -s(i)*err(i);
      err(i) = c(i)*err(i);

      if (fabs(err(i+1)) < eps) {
        ls.success = true;
        break;
      }
    } // for int i = 0; i < ls.sD

    if (last_i >= ls.sD) {
      last_i = ls.sD - 1;
    }

    for (int i = 0; i <= last_i; i++) {
      y(i) = err(i);
    }

    for (int j = last_i; j >= 0; j--) {
      for (int k = j+1; k <= last_i; k++) {
        y(j) = y(j) - h(j,k)*y(k);
      }
      y(j) = y(j) / h(j,j);
    }

    // X = X + y(j) u(:,:,j) for j = 0, ..., last_i. In one launch this has
    // the bits of the single updates (Backend::maxpy); they are kept for
    // mgs so that the sequence is that of the CPU solver in every respect.
    if (opt_.orth == Orthogonalisation::mgs) {
      for (int j = 0; j <= last_i; j++) {
        sys.axpy(y(j), u + len * static_cast<size_t>(j), X);
      }
    } else {
      sys.maxpy(u, last_i + 1, y.data(), X);
    }

    ls.fNorm = fabs(err(last_i+1));
    if (ls.success) {
      break;
    }
  }

  // R = X
  sys.download(R, X);
  ls.callD = fsi_linear_solver::fsils_cpu_t() - ls.callD;
  ls.dB  = 10.0 * log(ls.fNorm / ls.dB);
  return true;
}

//---------
// cgrad_v
//---------
// cgrad::cgrad_v. As in gmres_v the norm of the right-hand side is taken on
// the host by the routine cgrad_v uses.
//
void Solver::cgrad_v(FSILS_lhsType& lhs, FSILS_subLsType& ls, const int dof, const Array<double>& K, Array<double>& R)
{
  const int mynNo = lhs.mynNo;

  ls.callD = fsi_linear_solver::fsils_cpu_t();
  ls.success = false;
  ls.iNorm = norm::fsi_ls_normv(dof, mynNo, lhs.commu, R);
  double eps = pow(std::max(ls.absTol, ls.relTol* ls.iNorm), 2.0);

  double errO = ls.iNorm * ls.iNorm;
  double err  = errO;

  // The work vectors are R, X, P and KP. X = 0 and P = R as in cgrad_v; KP
  // is written by the product before it is read.
  System& sys = system(lhs, dof);
  sys.set_values(K);
  const size_t len = sys.len();
  double* work = sys.work(4);
  double* dR = work;
  double* X = work + len;
  double* P = work + 2 * len;
  double* KP = work + 3 * len;
  sys.upload(dR, R);
  sys.zero(X);
  sys.copy(dR, P);
  setup_done_();
  int last_i = 0;

  for (int i = 0; i < ls.mItr; i++) {
    last_i = i;

    if (err < eps) {
      ls.success = true;
      break;
    }

    errO = err;

    sys.mul(P, KP);

    double alpha = errO / sys.dot(P, KP);
    sys.axpy(alpha, P, X);
    sys.axpy(-alpha, KP, dR);

    err = sys.norm(dR);
    err = err * err;

    sys.axpy(errO/err, dR, P);
    sys.scal(err/errO, P);
  }

  // R = X
  sys.download(R, X);
  ls.itr = last_i;
  ls.fNorm = sqrt(err);
  ls.callD = fsi_linear_solver::fsils_cpu_t() - ls.callD;

  if (errO < std::numeric_limits<double>::epsilon()) {
    ls.dB = 0.0;
  } else {
    ls.dB = 5.0 * log(err/errO);
  }
}

namespace {

// What the environment asked for.
struct Config
{
  enum Device { off, host, cuda };
  Device device = off;
  Orthogonalisation orth = Orthogonalisation::cgs2;
  bool grid = false;
  bool sync = false;
  bool profile = false;
  int deviceId = -1;
};

// The device solver of this process. It exists from the first solve for
// which a device was requested until finalize().
struct State
{
  bool configured = false;
  Config config;
  std::unique_ptr<Backend> backend;  // declared before the solver: destroyed after it
  std::unique_ptr<Solver> solver;
  MPI_Comm comm = MPI_COMM_NULL;
  int task = 0;
  int nTasks = 1;
  std::string devices;  // on process 0: devices_of_processes()
  long nGmres = 0;
  long nCg = 0;
  long nCpu = 0;
  std::set<std::string> said;
};

// Never destroyed: if a run ends without finalize(), nothing of the device
// solver is taken down while the program exits, when MPI and the runtime
// of the device may already be gone. The memory goes with the process.
State& g_state = *new State;

//-----------
// node_name
//-----------
// The node this process runs on, as MPI names it.
//
std::string node_name()
{
  int length = 0;
  char node[MPI_MAX_PROCESSOR_NAME + 1];
  MPI_Get_processor_name(node, &length);
  node[length] = '\0';
  return node;
}

//--------------
// process_name
//--------------
// Who is talking: the rank the user knows, and the node it runs on.
//
std::string process_name()
{
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (!initialized || finalized) {
    return "a process outside MPI";
  }
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return "rank " + std::to_string(rank) + " of " + std::to_string(size) + " on " + node_name();
}

//---------
// setting
//---------
// The value of an environment variable; unset and empty are the same.
//
std::string setting(const char* name)
{
  const char* value = std::getenv(name);
  return (value == nullptr) ? "" : value;
}

bool flag_setting(const char* name)
{
  const std::string value = setting(name);
  if (value.empty() || value == "0") {
    return false;
  }
  if (value == "1") {
    return true;
  }
  throw std::runtime_error(std::string(name) + "=" + value + " is not understood: use 1 or 0");
}

//-------------
// read_config
//-------------
// A value that is not understood is an error, and so is one that could not
// be honoured: running on with a default would be a silent change of what
// was asked for.
//
Config read_config()
{
  Config config;
  const std::string device = setting("SV_FSILS_DEVICE");
  if (device.empty() || device == "off") {
    return config;
  } else if (device == "host") {
    config.device = Config::host;
  } else if (device == "cuda") {
    config.device = Config::cuda;
  } else {
    throw std::runtime_error("SV_FSILS_DEVICE=" + device + " is not understood: use off, host or cuda");
  }

  const std::string orth = setting("SV_FSILS_DEVICE_ORTH");
  if (orth.empty() || orth == "cgs2") {
    config.orth = Orthogonalisation::cgs2;
  } else if (orth == "mgs") {
    config.orth = Orthogonalisation::mgs;
  } else {
    throw std::runtime_error("SV_FSILS_DEVICE_ORTH=" + orth + " is not understood: use cgs2 or mgs");
  }

  const std::string reduce = setting("SV_FSILS_DEVICE_REDUCE");
  if (reduce.empty()) {
    config.grid = (config.device == Config::cuda);
  } else if (reduce == "grid") {
    config.grid = true;
  } else if (reduce == "serial") {
    if (config.device == Config::cuda) {
      throw std::runtime_error("SV_FSILS_DEVICE_REDUCE=serial cannot be honoured by the CUDA back end: a GPU adds up "
          "on its grid of blocks (the serial order of FSILS exists in the host back end only)");
    }
    config.grid = false;
  } else {
    throw std::runtime_error("SV_FSILS_DEVICE_REDUCE=" + reduce + " is not understood: use serial or grid");
  }

  config.sync = flag_setting("SV_FSILS_DEVICE_SYNC");
  config.profile = flag_setting("SV_FSILS_DEVICE_PROFILE");

  const std::string id = setting("SV_FSILS_DEVICE_ID");
  if (!id.empty()) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(id.c_str(), &end, 10);
    if (errno != 0 || end == id.c_str() || *end != '\0' || value < 0 || value > INT_MAX) {
      throw std::runtime_error("SV_FSILS_DEVICE_ID=" + id + " is not understood: use the number of a CUDA device, 0 or larger");
    }
    if (config.device != Config::cuda) {
      throw std::runtime_error("SV_FSILS_DEVICE_ID=" + id + " cannot be honoured by the host back end, which has no devices");
    }
    config.deviceId = static_cast<int>(value);
  }
  return config;
}

//-------
// agree
//-------
// The switches have to be the same on every process: with different ones
// the processes would make different MPI calls. They come from the
// environment, which a launcher may not hand to every node, so the first
// solve compares them. Every process ends here with an error, or none does:
// 'problem' is why this process could not read its own switches, or null.
//
// A process with such a problem writes its line before the others can know
// of it. They end with an error as soon as they do, and whatever launched
// the processes may then stop this one before it has written the one line
// that says what is wrong.
//
// Nothing leaves this function before the comparison: the others wait in
// it for every process. A process without the memory to put its line
// together goes on to the comparison all the same; its error is then said
// afterwards, by guarded().
//
void agree(const Config& config, const char* const problem, const FSILS_commuType& commu)
{
  enum { nValues = 6 };
  const char* names[nValues] = {"", "SV_FSILS_DEVICE", "SV_FSILS_DEVICE_ORTH", "SV_FSILS_DEVICE_REDUCE",
      "SV_FSILS_DEVICE_SYNC", "SV_FSILS_DEVICE_PROFILE"};
  const int mine[nValues] = {problem == nullptr ? 1 : 0, static_cast<int>(config.device),
      config.orth == Orthogonalisation::mgs ? 1 : 0, config.grid ? 1 : 0, config.sync ? 1 : 0, config.profile ? 1 : 0};

  // The smallest and, as the smallest of the negatives, the largest value
  // of every number among the processes.
  int local[2 * nValues], all[2 * nValues];
  for (int i = 0; i < nValues; i++) {
    local[i] = mine[i];
    local[nValues + i] = -mine[i];
    all[i] = local[i];
    all[nValues + i] = local[nValues + i];
  }

  std::string said;
  if (problem != nullptr) {
    try {
      said = "[fsils_dev] " + process_name() + ": " + problem;
      say_stderr(said);
    } catch (...) {
      said.clear();
    }
  }
  if (commu.nTasks > 1) {
    MPI_Allreduce(local, all, 2 * nValues, MPI_INT, MPI_MIN, commu.comm);
  }

  if (problem != nullptr) {
    if (said.empty()) {
      throw std::runtime_error(problem);
    }
    throw SaidError(said);
  }
  if (all[0] == 0) {
    throw std::runtime_error("another process could not read its SV_FSILS_DEVICE switches (see its message)");
  }
  for (int i = 1; i < nValues; i++) {
    if (all[i] != -all[nValues + i]) {
      throw std::runtime_error(std::string(names[i]) + " is not the same on every process (here: '" + setting(names[i])
          + "'). The switches of the device solver are read from the environment of each process: hand them to all "
          "of them (Open MPI: mpirun -x " + names[i] + ")");
    }
  }
}

//-------
// start
//-------
// The back end of this process. A process finds its place among the
// processes of its node here; the back end spreads them over the devices.
//
void start(State& st, const FSILS_lhsType& lhs)
{
  if (st.solver) {
    return;
  }
  const bool cuda = (st.config.device == Config::cuda);
  Options options;
  options.device_id = st.config.deviceId;
  options.grid_reduce = st.config.grid;
  options.sync = st.config.sync || st.config.profile;
  // The place of this process among those of its node that see the same
  // CUDA devices: a batch system may give every process, or every few, a
  // part of the devices of the node. A process that cannot list its devices
  // (none can be seen, or the program has no CUDA back end) is placed among
  // those of its node that cannot either; what is wrong is said below,
  // where its back end is made.
  std::string seen;
  if (cuda) {
    try {
      seen = cuda_visible_devices();
    } catch (const std::exception&) {
    }
  }
  MPI_Comm node;
  MPI_Comm_split_type(lhs.commu.comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_size(node, &options.node_size);
  place_among_same(node, seen, options.local_rank, options.local_size);
  MPI_Comm_free(&node);

  st.backend.reset(cuda ? make_cuda_backend(options) : make_host_backend(options));
  st.devices = devices_of_processes(lhs.commu.comm, node_name(), st.backend->device());

  SolverOptions solverOptions;
  solverOptions.orth = st.config.orth;
  solverOptions.timed = st.config.profile;
  st.solver.reset(new Solver(*st.backend, solverOptions));
  st.comm = lhs.commu.comm;
  st.task = lhs.commu.task;
  st.nTasks = lhs.commu.nTasks;

  // One line when the first solve has its data on the device, and after it
  // the devices of all processes, if they have any.
  if (st.task == 0) {
    Backend* backend = st.backend.get();
    const bool mgs = (st.config.orth == Orthogonalisation::mgs);
    const int nTasks = st.nTasks;
    const std::string devices = st.devices;
    st.solver->after_setup = [backend, mgs, nTasks, devices] {
      std::printf("[fsils_dev] GMRES and CG of FSILS run on a device. Process 0 of %d: %s; orthogonalisation %s\n%s", nTasks,
          backend->describe().c_str(), mgs ? "mgs" : "cgs2", devices.c_str());
      std::fflush(stdout);
    };
  }
}

};

//------------------
// place_among_same
//------------------
// The keys themselves are compared, not a digest of them: first every
// process learns the lengths of all keys, then their characters.
//
void place_among_same(const MPI_Comm comm, const std::string& key, int& rank, int& size)
{
  int me = 0, n = 1;
  MPI_Comm_rank(comm, &me);
  MPI_Comm_size(comm, &n);
  int mine = static_cast<int>(key.size());
  std::vector<int> lengths(static_cast<size_t>(n)), starts(static_cast<size_t>(n));
  MPI_Allgather(&mine, 1, MPI_INT, lengths.data(), 1, MPI_INT, comm);
  int total = 0;
  for (int p = 0; p < n; p++) {
    starts[static_cast<size_t>(p)] = total;
    total += lengths[static_cast<size_t>(p)];
  }
  std::vector<char> keys(static_cast<size_t>(total) + 1);
  MPI_Allgatherv(key.data(), mine, MPI_CHAR, keys.data(), lengths.data(), starts.data(), MPI_CHAR, comm);
  rank = 0;
  size = 0;
  for (int p = 0; p < n; p++) {
    if (lengths[static_cast<size_t>(p)] == mine
        && std::memcmp(&keys[static_cast<size_t>(starts[static_cast<size_t>(p)])], key.data(), key.size()) == 0) {
      rank += (p < me) ? 1 : 0;
      size++;
    }
  }
}

//----------------------
// devices_of_processes
//----------------------
//
std::string devices_of_processes(const MPI_Comm comm, const std::string& node, const std::string& device)
{
  enum { nodeChars = MPI_MAX_PROCESSOR_NAME + 1, deviceChars = 96, record = nodeChars + deviceChars };
  int me = 0, n = 1;
  MPI_Comm_rank(comm, &me);
  MPI_Comm_size(comm, &n);
  char mine[record];
  std::memset(mine, 0, sizeof(mine));
  std::snprintf(mine, nodeChars, "%s", node.c_str());
  std::snprintf(mine + nodeChars, deviceChars, "%s", device.c_str());
  std::vector<char> all((me == 0) ? static_cast<size_t>(record) * static_cast<size_t>(n) : 1);
  MPI_Gather(mine, record, MPI_CHAR, all.data(), record, MPI_CHAR, 0, comm);
  if (me != 0) {
    return "";
  }

  // Nodes in the order of their first process, and so the devices of a node.
  std::vector<std::string> nodes;
  std::vector<std::vector<std::string>> devices;
  std::vector<std::vector<std::vector<int>>> ranks;
  bool any = false;
  for (int p = 0; p < n; p++) {
    const std::string itsNode = &all[static_cast<size_t>(record) * static_cast<size_t>(p)];
    const std::string itsDevice = &all[static_cast<size_t>(record) * static_cast<size_t>(p) + nodeChars];
    any = any || !itsDevice.empty();
    size_t a = 0;
    while (a < nodes.size() && nodes[a] != itsNode) {
      a++;
    }
    if (a == nodes.size()) {
      nodes.push_back(itsNode);
      devices.emplace_back();
      ranks.emplace_back();
    }
    size_t d = 0;
    while (d < devices[a].size() && devices[a][d] != itsDevice) {
      d++;
    }
    if (d == devices[a].size()) {
      devices[a].push_back(itsDevice);
      ranks[a].emplace_back();
    }
    ranks[a][d].push_back(p);
  }
  if (!any) {
    return "";
  }
  std::string text;
  for (size_t a = 0; a < nodes.size(); a++) {
    text += "[fsils_dev] On " + nodes[a] + ": ";
    for (size_t d = 0; d < devices[a].size(); d++) {
      // The ranks of a device ascend: runs of them are written as first-last.
      const std::vector<int>& r = ranks[a][d];
      std::string list;
      for (size_t k = 0; k < r.size(); k++) {
        size_t last = k;
        while (last + 1 < r.size() && r[last + 1] == r[last] + 1) {
          last++;
        }
        list += (list.empty() ? "" : ", ") + std::to_string(r[k]) + ((last > k) ? "-" + std::to_string(r[last]) : "");
        k = last;
      }
      text += std::string((d > 0) ? "; " : "") + (devices[a][d].empty() ? "no device" : "device " + devices[a][d]) + " for process"
          + ((r.size() > 1) ? "es " : " ") + list;
    }
    text += "\n";
  }
  return text;
}

namespace {

//--------
// on_cpu
//--------
// A solve the device path does not cover: counted, and said once.
//
void on_cpu(State& st, const std::string& reason)
{
  st.nCpu++;
  if (st.said.insert(reason).second && st.task == 0) {
    std::printf("[fsils_dev] not on the device: %s. Such solves use the CPU solver of FSILS (said once).\n", reason.c_str());
    std::fflush(stdout);
  }
}

//-------------
// solve_inner
//-------------
//
bool solve_inner(State& st, FSILS_lhsType& lhs, FSILS_lsType& ls, const int dof, const Array<double>& Val, Array<double>& R)
{
  if (!st.configured) {
    // A process that cannot read its switches takes part in the comparison
    // like every other: agree() does not return when it is given a problem,
    // and no memory is asked for between the reading and the comparison.
    Config config;
    try {
      config = read_config();
    } catch (const std::exception& e) {
      agree(Config(), e.what(), lhs.commu);
    }
    agree(config, nullptr, lhs.commu);
    st.config = config;
    st.configured = true;
  }
  if (st.config.device == Config::off) {
    return false;
  }

  // The back end is made at the first solve of any kind: a device that was
  // asked for and cannot be used ends the run here, not at some later solve.
  start(st, lhs);

  std::string reason;
  switch (ls.LS_type) {
    case LinearSolverType::LS_TYPE_GMRES:
    case LinearSolverType::LS_TYPE_CG:
    break;

    case LinearSolverType::LS_TYPE_NS:
      reason = "the NS solver";
    break;

    case LinearSolverType::LS_TYPE_BICGS:
      reason = "the BICGS solver";
    break;

    default:
      // fsils_solve reports a solver type it does not know.
      return false;
  }
  const bool isGmres = (ls.LS_type == LinearSolverType::LS_TYPE_GMRES);
  if (reason.empty() && dof != 3 && dof != 4) {
    reason = std::string(isGmres ? "GMRES" : "CG") + " with " + std::to_string(dof) + " unknown(s) per node";
  }
  if (!reason.empty()) {
    on_cpu(st, reason);
    return false;
  }

  if (isGmres) {
    if (!st.solver->gmres_v(lhs, ls.RI, dof, Val, R)) {
      on_cpu(st, st.solver->why_not());
      return false;
    }
    st.nGmres++;
  } else {
    st.solver->cgrad_v(lhs, ls.RI, dof, Val, R);
    st.nCg++;
  }
  return true;
}

//---------
// summary
//---------
// What process 0 prints at the end. The seconds of the profile are those
// of process 0 and, in brackets, the largest of any process.
//
void summary(State& st)
{
  const Profile& profile = st.solver->profile();
  double most[Profile::nClasses];
  for (int c = 0; c < Profile::nClasses; c++) {
    most[c] = profile.seconds[c];
  }
  if (profile.timed && st.nTasks > 1) {
    MPI_Reduce(profile.seconds, most, Profile::nClasses, MPI_DOUBLE, MPI_MAX, 0, st.comm);
  }
  if (st.task != 0) {
    return;
  }
  std::printf("[fsils_dev] %ld solve(s) on the device (%ld GMRES, %ld CG), %ld left to the CPU solver; "
      "the structure of a matrix was sent %ld time(s). %s\n", st.nGmres + st.nCg, st.nGmres, st.nCg, st.nCpu,
      st.solver->structure_copies(), st.backend->describe().c_str());
  if (profile.timed) {
    const char* name[Profile::nClasses] = {"products", "halo exchanges", "coupled faces", "dot products and norms",
        "vector updates", "transfers of matrices, faces and vectors"};
    std::printf("[fsils_dev] profile of process 0, the device waiting after every launch (seconds: process 0 [largest of any process])\n");
    for (int c = 0; c < Profile::nClasses; c++) {
      std::printf("[fsils_dev]   %-42s %10ld calls %12.3f s [%.3f s]\n", name[c], profile.calls[c], profile.seconds[c], most[c]);
    }
  }
  std::fflush(stdout);
}

//-------------
// run_guarded
//-------------
// What guarded() does. A template, not a std::function: making one may ask
// for memory, and between the entry of the first solve and the comparison
// of the switches nothing may fail for want of it (see agree()).
//
template <class F>
void run_guarded(const F& fn)
{
  try {
    fn();
  } catch (const SolverError&) {
    throw;
  } catch (const SaidError&) {
    throw;
  } catch (const std::exception& e) {
    const std::string text = "[fsils_dev] " + process_name() + ": " + e.what();
    say_stderr(text);
    throw std::runtime_error(text);
  }
}

};

//---------
// guarded
//---------
//
void guarded(const std::function<void()>& fn)
{
  run_guarded(fn);
}

//-------
// solve
//-------
//
bool solve(FSILS_lhsType& lhs, FSILS_lsType& ls, const int dof, const Array<double>& Val, Array<double>& R)
{
  State& st = g_state;
  if (st.configured && st.config.device == Config::off) {
    return false;
  }
  bool solved = false;
  run_guarded([&] { solved = solve_inner(st, lhs, ls, dof, Val, R); });
  return solved;
}

//------------
// invalidate
//------------
//
void invalidate(const FSILS_lhsType& lhs)
{
  State& st = g_state;
  if (!st.solver) {
    return;
  }
  run_guarded([&] { st.solver->invalidate(lhs); });
}

//----------
// finalize
//----------
// The solver is called for every equation; the first call does the work.
// The switches are forgotten too, so that a later solve reads them again.
//
void finalize()
{
  State& st = g_state;
  if (!st.solver) {
    st = State();
    return;
  }
  run_guarded([&] {
    summary(st);
    // Whatever fails below, this device solver is over. (The back end is
    // declared first: it must be destroyed after the solver that uses it.)
    std::unique_ptr<Backend> backend(std::move(st.backend));
    std::unique_ptr<Solver> solver(std::move(st.solver));
    st = State();
    solver->release();
    solver.reset();
    backend->shutdown();
  });
}

};
