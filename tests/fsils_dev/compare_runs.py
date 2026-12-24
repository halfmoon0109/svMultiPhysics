#!/usr/bin/env python3
"""Run the solver on FSI cases of this repository with and without the device
path of FSILS (Code/Source/linear_solver/device) and compare the runs.

usage: compare_runs.py REF_EXE NEW_EXE OUTDIR [case ...]

  REF_EXE   svmultiphysics built from sources without the device solver
  NEW_EXE   svmultiphysics built from this tree
  OUTDIR    where the runs are made (a copy of each case per run)
  case      directories below tests/cases; default: the four FSI pipe cases

Environment: NPS (default "1 2 4"), the numbers of MPI processes;
CONFIGS, a space-separated choice of the configurations below; CASES_DIR,
another directory with the cases (default: tests/cases of this tree).

For every case and number of processes:
  ref               REF_EXE
  off               NEW_EXE without any switch
  host_mgs_serial   NEW_EXE, SV_FSILS_DEVICE=host, orthogonalisation and
                    order of summation of FSILS
  host_cgs2_serial, host_mgs_grid, host_cgs2_grid
                    the other orthogonalisation, the order of summation of
                    a GPU, and both
Each run is compared with 'ref' at the same number of processes:
  - the last restart file, field by field (8 bytes each). Fields that hold a
    time are left out; they are found by value: the CPU time at bytes 40..47
    and doubles that are a wall-clock time of today.
  - the convergence history without its time columns, and the totals of the
    linear iterations per equation.
'IDENTICAL' means no field and no history row differs. For a run that
'differs' the numbers that follow say by how much.
"""
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES_DIR = os.environ.get('CASES_DIR') or os.path.join(HERE, '..', 'cases')
DEFAULT_CASES = ['fsi/pipe_3d', 'fsi/pipe_RCR_3d', 'fsi_ustruct/pipe_3d', 'fsi_ustruct/pipe_RCR_3d']


def dev(orth, reduce):
    return {'SV_FSILS_DEVICE': 'host', 'SV_FSILS_DEVICE_ORTH': orth, 'SV_FSILS_DEVICE_REDUCE': reduce}


CONFIGS = [
    ('ref', 'ref', {}),
    ('off', 'new', {}),
    ('host_mgs_serial', 'new', dev('mgs', 'serial')),
    ('host_cgs2_serial', 'new', dev('cgs2', 'serial')),
    ('host_mgs_grid', 'new', dev('mgs', 'grid')),
    ('host_cgs2_grid', 'new', dev('cgs2', 'grid')),
]


def run(case, name, exe, env, nprocs, out):
    d = os.path.join(out, '%s_%s_%d' % (case.replace('/', '-'), name, nprocs))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    src = os.path.join(CASES_DIR, case)
    os.symlink(os.path.join(src, 'mesh'), os.path.join(d, 'mesh'))
    for f in os.listdir(src):
        if f.endswith('.xml') or f.endswith('.dat') or f.endswith('.txt'):
            shutil.copy(os.path.join(src, f), d)
    e = {k: v for k, v in os.environ.items() if not k.startswith('SV_FSILS_')}
    e.update(env)
    cmd = ['mpirun']
    if os.geteuid() == 0:
        cmd.append('--allow-run-as-root')
    cmd += ['--oversubscribe', '-np', str(nprocs)]
    for k in env:
        cmd += ['-x', k]
    cmd += [exe, 'solver.xml']
    with open(os.path.join(d, 'run.log'), 'w') as lo, open(os.path.join(d, 'run.err'), 'w') as le:
        try:
            rc = subprocess.run(cmd, cwd=d, stdout=lo, stderr=le, env=e, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            rc = 'TIMEOUT'
    return d, rc


def rows(path):
    out = []
    for ln in open(path):
        m = re.match(r'\s*(\S+)\s+(\S+)\s+\S+\s+\[(.*?)\]\s+\[\s*(\S+)\s+(\S+)\s+\S+\s*\]', ln)
        if m:
            out.append((m.group(1), m.group(2), ' '.join(m.group(3).split()), m.group(4), m.group(5)))
    return out


def linear_iterations(history):
    total = {}
    for r in history:
        try:
            total[r[0]] = total.get(r[0], 0) + int(r[3].rstrip('!'))
        except ValueError:
            pass
    return total


def compare(ref, new, nprocs):
    try:
        a = open('%s/%d-procs/stFile_last.bin' % (ref, nprocs), 'rb').read()
        b = open('%s/%d-procs/stFile_last.bin' % (new, nprocs), 'rb').read()
        ha = rows('%s/%d-procs/histor.dat' % (ref, nprocs))
        hb = rows('%s/%d-procs/histor.dat' % (new, nprocs))
    except FileNotFoundError as ex:
        return 'NO OUTPUT (%s)' % ex.filename
    if len(a) != len(b) or len(a) % 8 or len(a) == 0:
        return 'restart files differ in size or are not made of 8-byte fields (%d, %d)' % (len(a), len(b))
    za, zb = np.frombuffer(a, dtype=np.float64), np.frombuffer(b, dtype=np.float64)
    ua, ub = np.frombuffer(a, dtype=np.uint64), np.frombuffer(b, dtype=np.uint64)
    now = time.time()
    with np.errstate(invalid='ignore'):
        timef = ((za > now - 3e5) & (za < now + 3e5)) | ((zb > now - 3e5) & (zb < now + 3e5))
    timef = timef.copy()
    timef[5] = True  # bytes 40..47: CPU time of the run
    nfield = int(np.count_nonzero((ua != ub) & ~timef))
    with np.errstate(invalid='ignore', over='ignore'):
        fin = np.isfinite(za) & np.isfinite(zb) & (np.abs(za) < 1e200) & (np.abs(zb) < 1e200) & ~timef
        big = np.abs(za[fin]).max() if fin.any() else 0.0
        rel = float(np.abs(za[fin] - zb[fin]).max() / big) if big > 0 else 0.0
    la, lb = linear_iterations(ha), linear_iterations(hb)
    at_limit = sum(1 for r in hb if r[3].endswith('!'))
    its = ' '.join('%s %s/%s' % (k, la.get(k), lb.get(k)) for k in sorted(set(la) | set(lb)))
    verdict = 'IDENTICAL' if (nfield == 0 and ha == hb) else 'differs'
    return ('%-9s fields differing %6d of %d (%d time fields left out)  max|diff|/max|value| %8.1e  '
            'history rows %d/%d identical %s  linear iterations ref/new: %s  rows at the iteration limit %d'
            % (verdict, nfield, len(za), int(timef.sum()), rel, len(ha), len(hb), ha == hb, its, at_limit))


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    exe = {'ref': os.path.abspath(sys.argv[1]), 'new': os.path.abspath(sys.argv[2])}
    out = os.path.abspath(sys.argv[3])
    cases = sys.argv[4:] or DEFAULT_CASES
    nps = [int(x) for x in os.environ.get('NPS', '1 2 4').split()]
    chosen = os.environ.get('CONFIGS', '').split()
    os.makedirs(out, exist_ok=True)
    for case in cases:
        for nprocs in nps:
            ref = None
            for name, which, env in CONFIGS:
                if chosen and name != 'ref' and name not in chosen:
                    continue
                d, rc = run(case, name, exe[which], env, nprocs, out)
                log = open(os.path.join(d, 'run.log')).read()
                summary = ''
                for ln in log.splitlines():
                    m = re.search(r'(\d+) solve\(s\) on the device \((\d+) GMRES, (\d+) CG\), (\d+) left to the CPU', ln)
                    if m:
                        summary = 'device solves %s (GMRES %s, CG %s), on the CPU %s' % m.groups()
                if name == 'ref':
                    ref = d
                    n = len(rows('%s/%d-procs/histor.dat' % (d, nprocs))) if rc == 0 else 0
                    print('%-24s np %d %-17s exit %s  history rows %d' % (case, nprocs, name, rc, n), flush=True)
                else:
                    print('%-24s np %d %-17s exit %s  %s  %s' % (case, nprocs, name, rc, compare(ref, d, nprocs), summary),
                          flush=True)
                err = open(os.path.join(d, 'run.err')).read().strip()
                if err:
                    print('      stderr: ' + err[:400].replace('\n', ' | '), flush=True)


main()
