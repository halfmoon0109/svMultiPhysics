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
#include <limits>
#include <math.h>
#include <set>

namespace fsils_dev {

using namespace fsi_linear_solver;

namespace {

// Reasons for which the coupled faces of a solve stay on the CPU. The
// processes agree on the largest of their numbers.
enum FaceProblem { faces_fine = 0, faces_without_components = 1, faces_of_mixed_size = 2, faces_share_a_node = 3 };

// The tag fsils_commuv uses.
const int halo_tag = 1;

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
    default:
      return "coupled faces the device path does not know";
  }
}

//---------------
// flatten_faces
//---------------
// The coupled faces as add_bc_mul uses them, in the two segments of
// Backend::matrix_set_faces:
//
//   face on one process   A: the face nodes in their order, then the cap
//                         nodes this process holds. add_bc_mul adds them up
//                         in one running sum. B is empty.
//   shared face           A: the face nodes sorted by node number; only the
//                         nodes this process owns (below mynNo) enter the
//                         sum. That is the sum fsils_dot_v makes of v . X
//                         with v zero outside the face, term for term: the
//                         zeros it adds on the way change nothing as long
//                         as X is finite. B: the cap nodes, which add_bc_mul
//                         adds up and reduces separately.
//
// The first face.nNo entries of a face are the nodes add_bc_mul updates. A
// node that is updated twice would be written by two threads of one launch,
// so such faces are left to the CPU.
//
int flatten_faces(const FSILS_lhsType& lhs, const int dof, FaceLists& faces)
{
  faces = FaceLists();
  faces.off.push_back(0);

  for (int faIn = 0; faIn < lhs.nFaces; faIn++) {
    const FSILS_faceType& face = lhs.face[faIn];
    if (!face.coupledFlag) {
      continue;
    }
    const int nsd = std::min(face.dof, dof);
    if (nsd < 1) {
      return faces_without_components;
    }
    if (faces.nsd != 0 && nsd != faces.nsd) {
      return faces_of_mixed_size;
    }
    faces.nsd = nsd;

    std::vector<int> order(static_cast<size_t>(face.nNo));
    for (int a = 0; a < face.nNo; a++) {
      order[a] = a;
    }
    if (face.sharedFlag) {
      std::stable_sort(order.begin(), order.end(), [&face](const int a, const int b) { return face.glob(a) < face.glob(b); });
    }
    for (int k = 0; k < face.nNo; k++) {
      const int a = order[k];
      faces.node.push_back(face.glob(a));
      for (int i = 0; i < nsd; i++) {
        faces.val.push_back(face.valM(i,a));
      }
    }
    faces.nScat.push_back(face.nNo);
    if (face.sharedFlag) {
      faces.mid.push_back(static_cast<int>(faces.node.size()));
    }

    if (face.has_cap) {
      for (int a = 0; a < face.cap_glob.size(); a++) {
        const int Ac = face.cap_glob(a);
        if (Ac < 0) {
          continue;  // cap node not on this rank
        }
        faces.node.push_back(Ac);
        for (int i = 0; i < nsd; i++) {
          faces.val.push_back(face.cap_valM(i,a));
        }
      }
    }
    if (!face.sharedFlag) {
      faces.mid.push_back(static_cast<int>(faces.node.size()));
    }
    faces.off.push_back(static_cast<int>(faces.node.size()));
    faces.lim.push_back(face.sharedFlag ? lhs.mynNo : lhs.nNo);
    faces.shared.push_back(face.sharedFlag ? 1 : 0);
    faces.cap.push_back(face.has_cap ? 1 : 0);
    faces.res.push_back(face.res);
  }

  std::vector<int> target;
  for (int f = 0; f < faces.count(); f++) {
    for (int e = faces.off[f]; e < faces.off[f] + faces.nScat[f]; e++) {
      target.push_back(faces.node[e]);
    }
  }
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
  try {
    release();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s (while a device copy of an FSILS matrix was destroyed)\n", e.what());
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
//
void System::set_faces(const FaceLists& faces)
{
  const Timed timed(profile_, Profile::transfers);
  const int nFaces = faces.count();
  be_.matrix_set_faces(A_, nFaces, faces.nsd, faces.off.data(), faces.mid.data(), faces.nScat.data(), faces.lim.data(),
      faces.node.data(), faces.val.data());
  fShared_ = faces.shared;
  fCap_ = faces.cap;
  fRes_ = faces.res;
  S2_.assign(2 * static_cast<size_t>(nFaces), 0.0);
  S1_.assign(static_cast<size_t>(nFaces), 0.0);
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
// add_bc_mul with BCOP_TYPE_ADD. The sums of all faces come from the device
// in one launch; what add_bc_mul does with the sum of a face, MPI
// reductions included, follows here face by face in its order.
//
void System::add_bc(const double* x, double* y)
{
  const size_t nFaces = fRes_.size();
  if (nFaces == 0) {
    return;
  }
  const Timed timed(profile_, Profile::faces);
  be_.bc_gather(A_, x, S2_.data());

  for (size_t f = 0; f < nFaces; f++) {
    const double coef = fRes_[f];
    double S = 0.0;

    if (fShared_[f]) {
      // Computing S = coef * v^T * X, as fsils_dot_v
      double result = S2_[2*f];
      if (nTasks_ != 1) {
        double tmp = 0.0;
        MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);
        result = tmp;
      }
      S = coef * result;

      // Add cap surface contribution to S
      if (fCap_[f]) {
        double Scap = S2_[2*f + 1];
        if (nTasks_ > 1) {
          double tmp = 0.0;
          MPI_Allreduce(&Scap, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);
          Scap = tmp;
        }
        S = S + coef * Scap;
      }
    } else {
      // The face nodes and the cap nodes were added up in one sum.
      S = S2_[2*f];
      S = coef * S;
    }
    S1_[f] = S;
  }

  be_.bc_scatter(A_, S1_.data(), y);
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
// gmres::gmres_v. What differs from it:
//   - the norm of the right-hand side is taken on the host, by the routine
//     gmres_v uses, before anything is sent: a solve that ends at once
//     because the right-hand side is small costs no transfer;
//   - bc_pre() is left out. It only fills face.nS, which add_bc_mul reads
//     for BCOP_TYPE_PRE; gmres_v never asks for that (its 'flag' is a
//     constant false), and the NS solver, which does, computes nS itself.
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
  long nGmres = 0;
  long nCg = 0;
  long nCpu = 0;
  std::set<std::string> said;
};

State g_state;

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
  int rank = 0, size = 1, length = 0;
  char node[MPI_MAX_PROCESSOR_NAME + 1];
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Get_processor_name(node, &length);
  node[length] = '\0';
  return "rank " + std::to_string(rank) + " of " + std::to_string(size) + " on " + node;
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
  Options options;
  options.device_id = st.config.deviceId;
  options.grid_reduce = st.config.grid;
  options.sync = st.config.sync || st.config.profile;
  MPI_Comm node;
  MPI_Comm_split_type(lhs.commu.comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &options.local_rank);
  MPI_Comm_size(node, &options.local_size);
  MPI_Comm_free(&node);

  st.backend.reset((st.config.device == Config::cuda) ? make_cuda_backend(options) : make_host_backend(options));

  SolverOptions solverOptions;
  solverOptions.orth = st.config.orth;
  solverOptions.timed = st.config.profile;
  st.solver.reset(new Solver(*st.backend, solverOptions));
  st.comm = lhs.commu.comm;
  st.task = lhs.commu.task;
  st.nTasks = lhs.commu.nTasks;

  // One line when the first solve has its data on the device.
  if (st.task == 0) {
    Backend* backend = st.backend.get();
    const bool mgs = (st.config.orth == Orthogonalisation::mgs);
    const int nTasks = st.nTasks;
    st.solver->after_setup = [backend, mgs, nTasks] {
      std::printf("[fsils_dev] GMRES and CG of FSILS run on a device. Process 0 of %d: %s; orthogonalisation %s\n", nTasks,
          backend->describe().c_str(), mgs ? "mgs" : "cgs2");
      std::fflush(stdout);
    };
  }
}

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
    st.config = read_config();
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

};

//---------
// guarded
//---------
//
void guarded(const std::function<void()>& fn)
{
  try {
    fn();
  } catch (const SolverError&) {
    throw;
  } catch (const std::exception& e) {
    const std::string text = "[fsils_dev] " + process_name() + ": " + e.what();
    std::fprintf(stderr, "%s\n", text.c_str());
    std::fflush(stderr);
    throw std::runtime_error(text);
  }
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
  guarded([&] { solved = solve_inner(st, lhs, ls, dof, Val, R); });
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
  guarded([&] { st.solver->invalidate(lhs); });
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
  guarded([&] {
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
