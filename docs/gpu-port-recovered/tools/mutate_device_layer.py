#!/usr/bin/env python3
"""Mutation run for the device layer: one deliberate defect at a time in a
scratch copy of the sources, then build and run the host test. A defect is
'detected' when the test program fails (or crashes)."""
import os, shutil, subprocess, sys
SRC = '/home/user/svMultiPhysics/Code/Source/linear_solver/device'
W = '/path/to/scratch/gpu/mut'
MPII = '-isystem /usr/lib/x86_64-linux-gnu/openmpi/include -isystem /usr/lib/x86_64-linux-gnu/openmpi/include/openmpi'
MPIL = '-L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi_cxx -lmpi'
K, B, H = 'fsils_dev_kernels.h', 'fsils_dev_backend.h', 'fsils_dev_host.cpp'
M = [
 ('SpmvBsr4 stops one block early', K, "    for (int j = rp[2*i]; j <= last; j++) {\n      const double* k = K + 16", "    for (int j = rp[2*i]; j < last; j++) {\n      const double* k = K + 16"),
 ('SpmvBsr3 adds two products in the other order', K, "s0 = s0 + k[0] * x[0] + k[1] * x[1] + k[2] * x[2];", "s0 = s0 + k[0] * x[0] + (k[1] * x[1] + k[2] * x[2]);"),
 ('SpmvBsr4 block offset computed in 32 bits', K, "const double* k = K + 16 * static_cast<size_t>(j);", "const double* k = K + 16u * static_cast<unsigned>(j);"),
 ('Div multiplies with the reciprocal', K, "x[t] = x[t] / a;", "x[t] = x[t] * (1.0 / a);"),
 ('SubRev subtracts the other way round', K, "u[t] = r[t] - u[t];", "u[t] = u[t] - r[t];"),
 ('Maxpy adds the sum of the terms at once', K, "    double s = w[t];\n    for (size_t j = 0; j < count; j++) {\n      s = s + coef[j] * U[j * len + t];\n    }\n    w[t] = s;", "    double s = 0.0;\n    for (size_t j = 0; j < count; j++) {\n      s = s + coef[j] * U[j * len + t];\n    }\n    w[t] = w[t] + s;"),
 ('Maxpy index in 32 bits', K, "s = s + coef[j] * U[j * len + t];", "s = s + coef[j] * U[static_cast<unsigned>(j * len + t)];"),
 ('Dot reads one term too many', K, "    for (size_t t = first; t < n; t += stride) {\n      s = s + u[t] * v[t];", "    for (size_t t = first; t <= n; t += stride) {\n      s = s + u[t] * v[t];"),
 ('Mdot steps through the basis with the owned length', K, "const double* u = U + j * len;", "const double* u = U + j * n;"),
 ('BcGather ignores the limit of a shared face', K, "      if (partA && node[e] >= lim[f]) {\n        continue;\n      }\n", ""),
 ('BcGather applies the limit to the cap as well', K, "if (partA && node[e] >= lim[f]) {", "if (node[e] >= lim[f]) {"),
 ('BcScatter updates one entry too many', K, "if (e - off[f] >= static_cast<size_t>(nScat[f])) {", "if (e - off[f] > static_cast<size_t>(nScat[f])) {"),
 ('HaloPack copies the first unknown only', K, "buf[dof * p + l] = X[dof * k + l];", "buf[dof * p + l] = X[dof * k];"),
 ('HaloUnpackAdd adds the contributions in descending order', K, "    for (int q = off[h]; q < last; q++) {", "    for (int q = last - 1; q >= off[h]; q--) {"),
 ('for_thread does not stop at the end of the range', K, "  if (t < n) {\n    f(t);\n  }", "  if (t <= n) {\n    f(t);\n  }"),
 ('reduce_thread_sum: first term from the block number of the whole grid', K, "const size_t first = (block % segBlocks) * threads + thread;", "const size_t first = block * threads + thread;"),
 ('reduce_thread_sum: stride of one block only', K, "const size_t stride = segBlocks * threads;", "const size_t stride = threads;"),
 ('reduce_tree_step pairs with the wrong partner', K, "sums[thread] = sums[thread] + sums[thread + width];", "sums[thread] = sums[thread] + sums[width];"),
 ('combine_partials adds the blocks in descending order', B, "    double sum = partial[s * segBlocks];\n    for (size_t b = 1; b < segBlocks; b++) {\n      sum = sum + partial[s * segBlocks + b];\n    }", "    double sum = partial[s * segBlocks + segBlocks - 1];\n    for (size_t b = 1; b < segBlocks; b++) {\n      sum = sum + partial[s * segBlocks + segBlocks - 1 - b];\n    }"),
 ('at most 256 blocks per segment instead of 512', B, "REDUCE_MAX_SEG_BLOCKS = 512 };", "REDUCE_MAX_SEG_BLOCKS = 256 };"),
 ('launch_blocks drops the last, partial block', B, "const size_t blocks = n / BLOCK_THREADS + (n % BLOCK_THREADS != 0 ? 1 : 0);\n  if (blocks > MAX_GRID_BLOCKS) {\n    throw std::runtime_error(std::string(\"[fsils_dev] \") + what + \": a launch over \"", "const size_t blocks = n / BLOCK_THREADS;\n  if (blocks > MAX_GRID_BLOCKS) {\n    throw std::runtime_error(std::string(\"[fsils_dev] \") + what + \": a launch over \""),
 ('launch_blocks accepts any number of blocks', B, "  if (blocks > MAX_GRID_BLOCKS) {\n    throw std::runtime_error(std::string(\"[fsils_dev] \") + what + \": a launch over \"", "  if (false) {\n    throw std::runtime_error(std::string(\"[fsils_dev] \") + what + \": a launch over \""),
 ('dot covers the nodes of other processes too', B, "reduce_(what, 1, A->owned, Dot{du, dv, A->owned}, &result);", "reduce_(what, 1, A->len, Dot{du, dv, A->len}, &result);"),
 ('mdot covers the nodes of other processes too', B, "Mdot{dU, dw, A->len, A->owned}", "Mdot{dU, dw, A->len, A->len}"),
 ('vector length computed in int', B, "A->len = checked_mul(static_cast<size_t>(dof), static_cast<size_t>(nNo), what);", "A->len = static_cast<size_t>(dof * nNo);"),
 ('spmv accepts overlapping x and y', B, "      disjoint_(x, A->len, y, A->len, what);\n      const size_t nNo", "      const size_t nNo"),
 ('vectors of another length are accepted', B, "if (e->kind != MemKind::vectors || e->unit != A->len * sizeof(double)) {", "if (e->kind != MemKind::vectors) {"),
 ('handles are not checked for their length', B, "if (offset > it->second.bytes || bytes > it->second.bytes - offset) {", "if (offset > it->second.bytes) {"),
 ('halo_unpack_add does not send the buffer', B, "      upload_(A->haloBuf.p, buf_host, dof * A->nPack, what);\n", ""),
 ('bc_scatter does not send the face sums', B, "      upload_(A->fS.p, S_host, A->nFaces, what);\n", ""),
 ('maxpy does not send the coefficients', B, "      upload_(coef_.p, coef_host, n, what);\n", ""),
 ('matrix_set_values does not send the values', B, "      upload_(A->val.p, Val, static_cast<size_t>(A->dof) * static_cast<size_t>(A->dof) * static_cast<size_t>(A->nnz), what);\n", ""),
 ('the face of an entry is not sent', B, "      send_(A->fFace, face.data(), nE, what);", "      reserve_(A->fFace, nE, MemKind::matrices, what);"),
 ('two faces may update the same node', B, "  if (twice != target.end()) {", "  if (false) {"),
 ('a halo node may be listed twice', B, "    if (nodeSeen[k]) {", "    if (false) {"),
 ('no wait after a launch in the debugging mode', B, "      if (opt_.sync) {\n        rt_.sync(what);\n        cnt_.syncs++;\n      }", "      if (false) {\n        rt_.sync(what);\n        cnt_.syncs++;\n      }"),
 ('a buffer that grows is not released', B, "        a = DevArray<T>();\n        free_(old, what);\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);", "        a = DevArray<T>();\n        (void)old;\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);"),
 ('host: new memory is zero instead of NaN', H, "std::memset(block.addr, 0xFF, bytes);", "std::memset(block.addr, 0, bytes);"),
 ('host: handles are host addresses', H, "block.handle = reinterpret_cast<void*>(next_handle);", "block.handle = block.addr;"),
 ('host: blocks are adjacent', H, "next_handle += (bytes / HANDLE_PAGE + 2) * HANDLE_PAGE;", "next_handle += bytes;"),
 ('host: device memory aliases host memory on upload', H, "    void upload(void* dev, const void* host, const size_t bytes, const char*)\n    {\n      std::memcpy(dev, host, bytes);", "    void upload(void* dev, const void* host, const size_t bytes, const char*)\n    {\n      if (bytes > 1000000) return;\n      std::memcpy(dev, host, bytes);"),
 ('host: the tree starts at a quarter of the threads', H, "for (size_t width = grid.threads / 2; width > 0; width /= 2) {", "for (size_t width = grid.threads / 4; width > 0; width /= 2) {"),
 ('vec_zero clears one value too many', B, "rt_.zero(x, A->len * sizeof(double), what);", "rt_.zero(x, (A->len + 1) * sizeof(double), what);"),
 ('the halo buffer is made for one unknown per node', B, "reserve_(A->haloBuf, checked_mul(static_cast<size_t>(A->dof), static_cast<size_t>(nPack), what), MemKind::work, what);", "reserve_(A->haloBuf, static_cast<size_t>(nPack), MemKind::work, what);"),
 ('host: the last thread of every block does not run', H, "        for (size_t t = 0; t < BLOCK_THREADS; t++) {\n          const size_t thread = reverse_ ? BLOCK_THREADS - 1 - t : t;\n          for_thread", "        for (size_t t = 0; t + 1 < BLOCK_THREADS; t++) {\n          const size_t thread = reverse_ ? BLOCK_THREADS - 1 - t : t;\n          for_thread"),
 ('bc_gather: components and unknowns swapped', B, "BcGather{off, mid, lim, node, val, dx, A->nsd, static_cast<size_t>(A->dof)}", "BcGather{off, mid, lim, node, val, dx, static_cast<size_t>(A->dof), A->nsd}"),
 ('spmv uses the 3x3 product for 4 unknowns', B, "      if (A->dof == 4) {\n        launch_(what, nNo, SpmvBsr4{rp, cp, K, dx, dy});", "      if (A->dof == 5) {\n        launch_(what, nNo, SpmvBsr4{rp, cp, K, dx, dy});"),
 ('mdot checks the first basis vector only', B, "const double* dU = vec_(A, U, n, what, \"U\");\n      const double* dw = vec_(A, w, 1, what, \"w\");\n      reduce_", "const double* dU = vec_(A, U, 1, what, \"U\");\n      const double* dw = vec_(A, w, 1, what, \"w\");\n      reduce_"),
 ('the buffer of partial sums is made for one block per segment', B, "reserve_(partial_, blocks, MemKind::work, what);", "reserve_(partial_, nSeg, MemKind::work, what);"),
 ('host: partial sums stored in launch order, not by block', H, "partial[block] = sums[0];", "partial[b] = sums[0];"),
 ('halo_pack copies back one unknown per position', B, "download_(buf_host, const_ptr_(A->haloBuf.p), dof * A->nPack, what);", "download_(buf_host, const_ptr_(A->haloBuf.p), A->nPack, what);"),
 ('maxpy passes one vector less', B, "launch_(what, A->len, Maxpy{dU, coef, dw, A->len, n});", "launch_(what, A->len, Maxpy{dU, coef, dw, A->len, n - 1});"),
 ('copy runs over the owned values only', B, "launch_(what, A->len, Copy{dx, dy});", "launch_(what, A->owned, Copy{dx, dy});"),
 ('axpy runs over the owned values only', B, "launch_(what, A->len, Axpy{a, dx, dy});", "launch_(what, A->owned, Axpy{a, dx, dy});"),
 ('host: reductions always in FSILS order', H, "return grid_ ? device_reduce_grid(segLen) : ReduceGrid{1, 1};", "(void)segLen; return ReduceGrid{1, 1};"),
]
only = sys.argv[1:] 
res = []
for i, (name, fn, old, new) in enumerate(M):
    if only and str(i) not in only:
        continue
    d = os.path.join(W, 'src')
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(SRC, d)
    p = os.path.join(d, fn)
    s = open(p).read()
    if s.count(old) != 1:
        res.append((i, name, 'MUTATION DID NOT APPLY (%d matches)' % s.count(old), ''))
        continue
    open(p, 'w').write(s.replace(old, new))
    fl = '-std=c++17 -O2 -ffp-contract=off -w'
    cmd = f'cd {W} && g++ {fl} -c src/fsils_dev_host.cpp -o host.o && g++ {fl} {MPII} -c src/fsils_dev_test.cpp -o test.o && g++ test.o host.o {MPIL} -o test_mut'
    b = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if b.returncode != 0:
        res.append((i, name, 'does not compile', b.stderr.strip().split('\n')[0][:150]))
        continue
    try:
        r = subprocess.run(f'{W}/test_mut', shell=True, capture_output=True, text=True, timeout=600)
        out = r.stdout
        fails = [l for l in out.split('\n') if l.startswith('FAIL') or l.startswith('ERROR')]
        if r.returncode == 0:
            res.append((i, name, 'NOT DETECTED', ''))
        elif r.returncode < 0 or r.returncode > 2:
            res.append((i, name, 'detected: the program died (status %d)' % r.returncode, (fails[0][:200] if fails else '')))
        else:
            res.append((i, name, 'detected: %d checks fail' % len(fails), fails[0][:200] if fails else ''))
    except subprocess.TimeoutExpired:
        res.append((i, name, 'detected: the program hangs', ''))
    print(res[-1], flush=True)
print()
nd = [r for r in res if 'detected:' not in r[2]]
print(f'{len(res)} defects, {len(res) - len(nd)} detected, {len(nd)} not')
for r in nd:
    print('  ', r)
