#!/usr/bin/env python3
"""Mutation run for the solver layer of the FSILS device solver.

One deliberate defect at a time is put into a scratch copy of
Code/Source/linear_solver; the mutated file is compiled and linked in front
of the FSILS library of the CPU-only build, and the unchanged test program
(solver part) is run on 1, 2 and 4 MPI processes. A defect is 'detected'
when a run fails, dies or hangs.

usage: mutate_solver.py [index ...]
"""
import os
import re
import shutil
import subprocess
import sys

SP = '/path/to/scratch'
LS = '/home/user/svMultiPhysics/Code/Source/linear_solver'
W = SP + '/gpu/me/mut'
BLD = SP + '/gpu/build-host/svMultiPhysics-build'
FM = BLD + '/Source/linear_solver/CMakeFiles/_simvascular_linear_solver.dir/flags.make'
TOBJ = BLD + '/Source/linear_solver/CMakeFiles/fsils_dev_test.dir'
S = 'device/fsils_dev_solver.cpp'

M = [
 ('baseline: no change', S, '', ''),
 # --- coupled faces
 ('flatten_faces: nodes of a shared face are not sorted', S, "    if (face.sharedFlag) {\n      std::stable_sort", "    if (false) {\n      std::stable_sort"),
 ('flatten_faces: a shared face adds up the nodes of other processes too', S, "faces.lim.push_back(face.sharedFlag ? lhs.mynNo : lhs.nNo);", "faces.lim.push_back(lhs.nNo);"),
 ('flatten_faces: cap nodes of other processes are kept', S, "        if (Ac < 0) {\n          continue;  // cap node not on this rank\n        }\n", ""),
 ('flatten_faces: unscaled normals (val instead of valM)', S, "faces.val.push_back(face.valM(i,a));", "faces.val.push_back(face.val(i,a));"),
 ('flatten_faces: unscaled cap normals', S, "faces.val.push_back(face.cap_valM(i,a));", "faces.val.push_back(face.cap_val(i,a));"),
 ('flatten_faces: a node on two faces is accepted', S, "  if (std::adjacent_find(target.begin(), target.end()) != target.end()) {", "  if (false) {"),
 ('flatten_faces: cap of a shared face added to the face sum (one segment)', S, "    if (!face.sharedFlag) {\n      faces.mid.push_back(static_cast<int>(faces.node.size()));\n    }", "    if (!face.sharedFlag) {\n      faces.mid.push_back(static_cast<int>(faces.node.size()));\n    } else {\n      faces.mid.back() = static_cast<int>(faces.node.size());\n    }"),
 ('add_bc: sum of a shared face not reduced over the processes', S, "      if (nTasks_ != 1) {\n        double tmp = 0.0;\n        MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);\n        result = tmp;\n      }\n      S = coef * result;", "      S = coef * result;"),
 ('add_bc: cap sum of a shared face not reduced', S, "        if (nTasks_ > 1) {\n          double tmp = 0.0;\n          MPI_Allreduce(&Scap, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);\n          Scap = tmp;\n        }\n", ""),
 ('add_bc: cap contribution of a shared face dropped', S, "        S = S + coef * Scap;", "        S = S + 0.0 * Scap;"),
 ('add_bc: resistance not applied on a face of one process', S, "      S = S2_[2*f];\n      S = coef * S;", "      S = S2_[2*f];"),
 ('add_bc: resistance not applied on a shared face', S, "      S = coef * result;", "      S = result;"),
 ('add_bc: cap added as (coef*Scap) after the face sum was scaled twice', S, "        S = S + coef * Scap;", "        S = coef * (result + Scap);"),
 ('set_faces: resistances of the earlier solve are kept', S, "  fRes_ = faces.res;", "  if (fRes_.size() != faces.res.size()) fRes_ = faces.res;"),
 # --- halo exchange
 ('halo: positions of a node in descending order', S, "    for (int p = 0; p < nPack; p++) {\n      haloPos[next[slot[packNode[p]]]++] = p;", "    for (int p = nPack - 1; p >= 0; p--) {\n      haloPos[next[slot[packNode[p]]]++] = p;"),
 ('commu: what the neighbours sent is not added', S, "  be_.halo_unpack_add(A_, rBuf_.data(), x);\n", ""),
 ('commu: every request sends the start of the buffer', S, "MPI_Isend(sBuf_.data() + first, n,", "MPI_Isend(sBuf_.data(), n,"),
 ('commu: every request receives into the start of the buffer', S, "MPI_Irecv(rBuf_.data() + first, n,", "MPI_Irecv(rBuf_.data(), n,"),
 ('mul: product without the contributions of the other processes', S, "    be_.spmv(A_, x, y);\n  }\n  commu(y);", "    be_.spmv(A_, x, y);\n  }"),
 # --- reductions
 ('dot: not reduced over the processes', S, "  double tmp = 0.0;\n  MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);\n  return tmp;", "  return result;"),
 ('norm: not reduced over the processes', S, "  if (nTasks_ != 1) {\n    double tmp = 0.0;\n    MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);\n    result = tmp;\n  }\n\n  return sqrt(result);", "  return sqrt(result);"),
 ('norm: square root left out', S, "  return sqrt(result);", "  return result;"),
 ('mdot: maximum instead of sum over the processes', S, "MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_SUM, comm_);", "MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_MAX, comm_);"),
 ('mdot: one value less reduced', S, "MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_SUM, comm_);", "out[count-1] = local_[count-1]; MPI_Allreduce(local_.data(), out, count - 1, cm_mod::mpreal, MPI_SUM, comm_);"),
 # --- orthogonalisation
 ('cgs2: column of H without the second pass', S, "      h(j, i) = h1_[j] + h2_[j];", "      h(j, i) = h1_[j];"),
 ('cgs2: first pass adds instead of subtracting', S, "    sys.mdot(u, n, w, h1_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = -h1_[j];", "    sys.mdot(u, n, w, h1_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = h1_[j];"),
 ('cgs2: second pass adds instead of subtracting', S, "    sys.mdot(u, n, w, h2_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = -h2_[j];", "    sys.mdot(u, n, w, h2_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = h2_[j];"),
 ('cgs2: projects on one vector less', S, "    const int n = i + 1;\n    h1_.resize", "    const int n = (i > 0) ? i : 1;\n    h1_.resize"),
 ('mgs: update adds instead of subtracting', S, "      sys.axpy(-h(j, i), uj, w);", "      sys.axpy(h(j, i), uj, w);"),
 ('mgs: skips the last earlier vector', S, "    for (int j = 0; j <= i; j++) {\n      const double* uj", "    for (int j = 0; j < i || j == 0; j++) {\n      const double* uj"),
 ('new vector normalised by a division', S, "  sys.scal(1.0 / h(i + 1, i), w);", "  sys.div(h(i + 1, i), w);"),
 # --- gmres_v
 ('gmres: right-hand side below the absolute tolerance leaves R as it was', S, "    ls.success = true;\n    R = 0.0;\n    return true;", "    ls.success = true;\n    return true;"),
 ('gmres: early exit when the norm equals the tolerance is missed', S, "  if (ls.iNorm <= ls.absTol) {", "  if (ls.iNorm < ls.absTol) {"),
 ('gmres: the cycle is not counted as an iteration', S, "    ls.dB = ls.fNorm;\n    ls.itr = ls.itr + 1;\n    sys.mul(X, u);", "    ls.dB = ls.fNorm;\n    sys.mul(X, u);"),
 ('gmres: first Krylov vector normalised by a multiplication', S, "    sys.div(err[0], u);", "    sys.scal(1.0 / err[0], u);"),
 ('gmres: residual of a restart without the coupled faces', S, "    sys.mul(X, u);\n\n    sys.add_bc(X, u);\n", "    sys.mul(X, u);\n"),
 ('gmres: Krylov vectors without the coupled faces', S, "      sys.add_bc(u_slice, u_slice_1);\n", ""),
 ('gmres: residual with the wrong sign (u = u - R)', S, "    sys.sub_rev(dR, u);", "    sys.sub_rev(dR, u); sys.scal(-1.0, u);"),
 ('gmres: final norm taken one entry early', S, "    ls.fNorm = fabs(err(last_i+1));", "    ls.fNorm = fabs(err(last_i));"),
 ('gmres: dB with factor 20', S, "  ls.dB  = 10.0 * log(ls.fNorm / ls.dB);", "  ls.dB  = 20.0 * log(ls.fNorm / ls.dB);"),
 ('gmres/cgs2: solution update leaves out the last vector', S, "      sys.maxpy(u, last_i + 1, y.data(), X);", "      sys.maxpy(u, last_i, y.data(), X);"),
 ('gmres/mgs: solution update leaves out the last vector', S, "      for (int j = 0; j <= last_i; j++) {\n        sys.axpy(y(j), u + len * static_cast<size_t>(j), X);", "      for (int j = 0; j < last_i; j++) {\n        sys.axpy(y(j), u + len * static_cast<size_t>(j), X);"),
 ('gmres: X is not cleared', S, "  sys.upload(dR, R);\n  sys.zero(X);\n  setup_done_();\n\n  Array<double> h", "  sys.upload(dR, R);\n  setup_done_();\n\n  Array<double> h"),
 ('gmres: one work vector too few', S, "sys.work(static_cast<size_t>(ls.sD) + 3);", "sys.work(static_cast<size_t>(ls.sD) + 2);"),
 ('gmres: the processes do not agree on the face problem', S, "    MPI_Allreduce(&problem, &all, 1, MPI_INT, MPI_MAX, lhs.commu.comm);\n    problem = all;", "    all = problem;"),
 ('gmres: matrix values of the earlier solve are kept', S, "  System& sys = system(lhs, dof);\n  sys.set_values(Val);\n  sys.set_faces(faces);", "  System& sys = system(lhs, dof);\n  if (structureCopies_ == 1 && nSolvesForMutant_++ == 0) sys.set_values(Val);\n  sys.set_faces(faces);"),
 ('gmres: coupled faces of the earlier solve are kept', S, "  sys.set_values(Val);\n  sys.set_faces(faces);", "  sys.set_values(Val);\n  if (nSolvesForMutant_++ == 0) sys.set_faces(faces);"),
 ('gmres: a zero residual norm is not an error', S, "    if (err[0] == 0.0) {\n      throw SolverError(", "    if (false) {\n      throw SolverError("),
 ('gmres: success is reported although the tolerance was not met', S, "    ls.fNorm = fabs(err(last_i+1));\n    if (ls.success) {", "    ls.fNorm = fabs(err(last_i+1));\n    ls.success = true;\n    if (ls.success) {"),
 ('gmres: Givens rotation applied with the wrong sign', S, "        h(j+1,i) = -s(j)*h(j,i) + c(j)*h(j+1,i);", "        h(j+1,i) = s(j)*h(j,i) + c(j)*h(j+1,i);"),
 # --- cgrad_v
 ('cg: P is not set to R', S, "  sys.zero(X);\n  sys.copy(dR, P);", "  sys.zero(X);"),
 ('cg: X is not cleared', S, "  sys.upload(dR, R);\n  sys.zero(X);\n  sys.copy(dR, P);", "  sys.upload(dR, R);\n  sys.copy(dR, P);"),
 ('cg: residual update adds', S, "    sys.axpy(-alpha, KP, dR);", "    sys.axpy(alpha, KP, dR);"),
 ('cg: new direction computed as P = R + beta P in the other order', S, "    sys.axpy(errO/err, dR, P);\n    sys.scal(err/errO, P);", "    sys.scal(err/errO, P);\n    sys.axpy(1.0, dR, P);"),
 ('cg: iteration count one too large', S, "  ls.itr = last_i;", "  ls.itr = last_i + 1;"),
 ('cg: dB with factor 10', S, "    ls.dB = 5.0 * log(err/errO);", "    ls.dB = 10.0 * log(err/errO);"),
 ('cg: final norm without the square root', S, "  ls.fNorm = sqrt(err);", "  ls.fNorm = err;"),
 ('cg: tolerance not squared', S, "  double eps = pow(std::max(ls.absTol, ls.relTol* ls.iNorm), 2.0);", "  double eps = std::max(ls.absTol, ls.relTol* ls.iNorm);"),
 ('cg: matrix values of the earlier solve are kept', S, "  System& sys = system(lhs, dof);\n  sys.set_values(K);", "  System& sys = system(lhs, dof);\n  if (nSolvesForMutant_++ == 0) sys.set_values(K);"),
 # --- cache
 ('cache: a copy is used although the lhs has changed', S, "    if (it->second->matches(lhs)) {\n      return *it->second;\n    }", "    if (true) {\n      return *it->second;\n    }"),
 ('cache: matches() does not look at the communication lists', S, "    if (lhs.cS[i].iP != reqRank_[i] || lhs.cS[i].n != reqOff_[i+1] - reqOff_[i] || lhs.cS[i].ptr.data() != reqPtr_[i]) {", "    if (false) {"),
 ('cache: matches() does not look at the structure addresses', S, "lhs.rowPtr.data() != rowPtr_\n      || lhs.colPtr.data() != colPtr_ ||", "false\n      || false ||"),
 ('cache: invalidate() keeps the copy', S, "    if (it->first.first == &lhs) {", "    if (false) {"),
 ('cache: the copy is made again for every solve', S, "    if (it->second->matches(lhs)) {\n      return *it->second;\n    }", "    if (false) {\n      return *it->second;\n    }"),
 # --- dispatch
 ('dispatch: 1 or 2 unknowns per node go to the device', S, "  if (reason.empty() && dof != 3 && dof != 4) {", "  if (false) {"),
 ('dispatch: the NS solver is taken as CG', S, '      reason = "the NS solver";', '      reason = "";'),
 ('dispatch: the BICGS solver is taken as CG', S, '      reason = "the BICGS solver";', '      reason = "";'),
 ('dispatch: an unknown value of SV_FSILS_DEVICE means off', S, '    throw std::runtime_error("SV_FSILS_DEVICE=" + device + " is not understood: use off, host or cuda");', '    return config;'),
 ('dispatch: an unknown orthogonalisation means cgs2', S, '    throw std::runtime_error("SV_FSILS_DEVICE_ORTH=" + orth + " is not understood: use cgs2 or mgs");', '    config.orth = Orthogonalisation::cgs2;'),
 ('dispatch: mgs asked for, cgs2 used', S, "    config.orth = Orthogonalisation::mgs;", "    config.orth = Orthogonalisation::cgs2;"),
 ('dispatch: a solve left to the CPU is reported as done', S, "    if (!st.solver->gmres_v(lhs, ls.RI, dof, Val, R)) {\n      on_cpu(st, st.solver->why_not());\n      return false;\n    }", "    if (!st.solver->gmres_v(lhs, ls.RI, dof, Val, R)) {\n      on_cpu(st, st.solver->why_not());\n      return true;\n    }"),
 ('dispatch: errors lose the rank', S, '    const std::string text = "[fsils_dev] " + process_name() + ": " + e.what();', '    const std::string text = e.what();'),
 ('solve.cpp: the CPU solver runs after the device solver', 'solve.cpp', "  if (!on_device) switch (ls.LS_type) {", "  switch (ls.LS_type) {"),
 ('solve.cpp: the device result is ignored (always CPU)', 'solve.cpp', "  const bool on_device = fsils_dev::solve(lhs, ls, dof, Val, R);", "  const bool on_device = false;"),
 ('lhs.cpp: fsils_lhs_free keeps the device copy', 'lhs.cpp', "  // The device solver keeps a copy of the structure of an lhs.\n  fsils_dev::invalidate(lhs);\n", ""),
 ('lhs.cpp: fsils_lhs_create keeps the device copy', 'lhs.cpp', "  // A device copy of what this lhs held before is stale from here on.\n  fsils_dev::invalidate(lhs);\n", ""),
]


def flags():
    txt = open(FM).read()
    get = lambda k: re.search(r'^%s = (.*)$' % k, txt, re.M).group(1)
    return get('CXX_FLAGS') + ' ' + get('CXX_DEFINES') + ' ' + get('CXX_INCLUDES')


def main():
    only = sys.argv[1:]
    fl = flags()
    res = []
    tobjs = ' '.join(f'{TOBJ}/{o}' for o in ['device/fsils_dev_test.cpp.o', '__/solver/Array.cpp.o', '__/solver/Array3.cpp.o',
                                             '__/solver/Vector.cpp.o', '__/solver/utils.cpp.o'])
    mpil = '-Wl,-rpath,/usr/lib/x86_64-linux-gnu/openmpi/lib /usr/lib/x86_64-linux-gnu/openmpi/lib/libmpi.so /usr/lib/x86_64-linux-gnu/openmpi/lib/libmpi_cxx.so'
    for i, (name, fn, old, new) in enumerate(M):
        if only and str(i) not in only:
            continue
        d = W + '/ls'
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(LS, d)
        p = os.path.join(d, fn)
        s = open(p).read()
        if old:
            if s.count(old) != 1:
                res.append((i, name, 'MUTATION DID NOT APPLY (%d matches)' % s.count(old), ''))
                print(res[-1], flush=True)
                continue
            s = s.replace(old, new)
            if 'nSolvesForMutant_' in new:
                s = s.replace('namespace fsils_dev {\n\nusing namespace fsi_linear_solver;', 'namespace fsils_dev {\n\nusing namespace fsi_linear_solver;\nstatic long nSolvesForMutant_ = 0;', 1)
            open(p, 'w').write(s)
        extra = '-ffp-contract=off' if fn.startswith('device/') else ''
        cmd = (f'cd {W} && c++ {fl} {extra} -I{d} -c {p} -o mut.o && '
               f'c++ -fpermissive -O3 -DNDEBUG {tobjs} mut.o {BLD}/lib/lib_simvascular_linear_solver.a {mpil} -o test_mut')
        b = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if b.returncode != 0:
            err = [l for l in b.stderr.strip().split('\n') if 'error' in l]
            res.append((i, name, 'does not compile', (err[0] if err else b.stderr.strip()[-200:])[:200]))
            print(res[-1], flush=True)
            continue
        verdict = None
        for np_ in (1, 2, 4):
            try:
                r = subprocess.run(f'mpirun --allow-run-as-root --oversubscribe -np {np_} {W}/test_mut --only solver', shell=True,
                                   capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired:
                subprocess.run('pkill -f test_mut', shell=True)
                verdict = (i, name, f'detected on {np_} process(es): the program hangs', '')
                break
            fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL') or l.startswith('ERROR')]
            if r.returncode != 0:
                how = 'the program died (status %d)' % r.returncode if (r.returncode < 0 or r.returncode > 2) and not fails else '%d checks fail' % len(fails)
                first = fails[0][:230] if fails else (r.stderr.strip().split('\n')[0][:230] if r.stderr.strip() else '')
                verdict = (i, name, f'detected on {np_} process(es): {how}', first)
                break
        res.append(verdict or (i, name, 'NOT DETECTED', ''))
        print(res[-1], flush=True)
    print()
    real = [r for r in res if not r[1].startswith('baseline')]
    nd = [r for r in real if 'detected on' not in r[2]]
    print(f'{len(real)} defects, {len(real) - len(nd)} detected, {len(nd)} not detected or not applied')
    for r in nd:
        print('  ', r)
    base = [r for r in res if r[1].startswith('baseline')]
    if base:
        print('baseline:', base[0][2])


main()
