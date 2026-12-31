#!/usr/bin/env python3
"""Run the solver on FSI cases of this repository with and without the device
path of FSILS (Code/Source/linear_solver/device) and compare the runs.

usage: compare_runs.py REF_EXE NEW_EXE OUTDIR [case ...]

  REF_EXE   svmultiphysics built from sources without the device solver
  NEW_EXE   svmultiphysics built from this tree
  OUTDIR    where the runs are made (a copy of each case per run: its
            files, and links to its folders)
  case      directories below tests/cases; default: the four FSI pipe cases

Environment:
  NPS         the numbers of MPI processes (default "1 2 4")
  CONFIGS     a space-separated choice of the configurations below (default:
              all but the two that need a GPU)
  CASES_DIR   another directory with the cases (default: tests/cases of
              this tree)
  LAUNCHER    the command that starts N processes when the number, the
              executable and the input file are put after it, for example
              "srun -n" (default: mpirun --oversubscribe -np, with
              --allow-run-as-root for root, and with -x for every switch
              of the configuration). It has to hand the environment it
              is started in on to every process: the switches reach the
              solver that way and no other
  DEVICE_ENV  space-separated NAME=VALUE pairs added to the environment of
              every run with a device, for example "SV_FSILS_DEVICE_SYNC=1"
  PAIRS       space-separated pairs A:B of configurations; a run of A is
              also compared with the run of B (default
              "cuda_mgs:host_mgs_grid cuda_cgs2:host_cgs2_grid"). When A
              is among CONFIGS and B is not, a line says that the pair
              was not compared

For every case and number of processes:
  ref               REF_EXE
  off               NEW_EXE without any switch
  host_mgs_serial   NEW_EXE, SV_FSILS_DEVICE=host, orthogonalisation and
                    order of summation of FSILS
  host_cgs2_serial, host_mgs_grid, host_cgs2_grid
                    the other orthogonalisation, the order of summation of
                    a GPU, and both
  cuda_mgs, cuda_cgs2
                    NEW_EXE, SV_FSILS_DEVICE=cuda (a build with
                    -DSV_USE_CUDA=ON on a machine with a GPU); only when
                    named in CONFIGS
REF_EXE may be NEW_EXE itself: 'ref' is then the CPU solver of this tree.
On a GPU node the comparison that says most is the one of the PAIRS: a GPU
sums in the order of the host back end with SV_FSILS_DEVICE_REDUCE=grid, so
that 'cuda_cgs2' is expected to give the bits of 'host_cgs2_grid', for
example
  CONFIGS="host_cgs2_grid cuda_cgs2" compare_runs.py EXE EXE OUTDIR

Each run is compared with 'ref' at the same number of processes:
  - the last restart file, field by field (8 bytes each). Fields that hold a
    time are left out; they are found by value: the CPU time at bytes 40..47
    and doubles that are a wall-clock time of today.
  - the convergence history without its time columns, and the totals of the
    linear iterations per equation.
'IDENTICAL' means no field and no history row differs. For a run that
'differs' the numbers that follow say by how much.

A comparison says something about the device solver only if the run used
it. The script reads that from the closing line of the device solver in
the output of each run ("N solve(s) on the device ..."):
  - a configuration with a device whose run has no such line, or 0 solves
    on the device, gets 'NO SOLVE RAN ON THE DEVICE' in place of a
    comparison (NEW_EXE is not the build with the device solver, the
    launcher did not hand the switches on, or the device solver left every
    solve of this case to the CPU solver), and its pairs are not compared;
  - 'ref' or 'off' with solves on a device gets 'RAN ON A DEVICE WITHOUT A
    SWITCH' (something outside this script sets the switches).

The exit status is 0 when every run ended with exit status 0, wrote its
output and used the device if and only if its configuration asks for one;
1 otherwise. Runs that differ from 'ref' do not change it: cgs2 and the
order of summation of a GPU differ from FSILS by rounding.

On a machine with fewer cores than processes, or one that other programs
use, set OMPI_MCA_mpi_yield_when_idle=1 for Open MPI (the launcher hands
it on): processes that wait for a message then give up the processor
instead of spinning. Two runs of the test program on 4 processes at the
same time on 4 cores took 125 s without it and 3 s with it. The results
do not depend on it.
"""
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES_DIR = os.path.abspath(os.environ.get('CASES_DIR') or os.path.join(HERE, '..', 'cases'))
DEFAULT_CASES = ['fsi/pipe_3d', 'fsi/pipe_RCR_3d', 'fsi_ustruct/pipe_3d', 'fsi_ustruct/pipe_RCR_3d']


def dev(orth, reduce):
    return {'SV_FSILS_DEVICE': 'host', 'SV_FSILS_DEVICE_ORTH': orth, 'SV_FSILS_DEVICE_REDUCE': reduce}


def cuda(orth):
    return {'SV_FSILS_DEVICE': 'cuda', 'SV_FSILS_DEVICE_ORTH': orth}


CONFIGS = [
    ('ref', 'ref', {}),
    ('off', 'new', {}),
    ('host_mgs_serial', 'new', dev('mgs', 'serial')),
    ('host_cgs2_serial', 'new', dev('cgs2', 'serial')),
    ('host_mgs_grid', 'new', dev('mgs', 'grid')),
    ('host_cgs2_grid', 'new', dev('cgs2', 'grid')),
    ('cuda_mgs', 'new', cuda('mgs')),
    ('cuda_cgs2', 'new', cuda('cgs2')),
]
NEED_GPU = ('cuda_mgs', 'cuda_cgs2')


def launcher():
    """The words of LAUNCHER, or None for the default (mpirun)."""
    return os.environ.get('LAUNCHER', '').split() or None


def device_env():
    """The NAME=VALUE pairs of DEVICE_ENV as a list of (name, value); None for a word that is not such a pair."""
    pairs = []
    for word in os.environ.get('DEVICE_ENV', '').split():
        name, eq, value = word.partition('=')
        if not name or not eq:
            return None
        pairs.append((name, value))
    return pairs


def run(case, name, exe, env, nprocs, out):
    d = os.path.join(out, '%s_%s_%d' % (case.replace('/', '-'), name, nprocs))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    # The run folder gets the files of the case, without its pictures, films
    # and stored results, and links to its folders (the mesh), without the
    # output folders of a run that was made in the case folder itself.
    src = os.path.join(CASES_DIR, case)
    for f in sorted(os.listdir(src)):
        path = os.path.join(src, f)
        if os.path.isdir(path):
            if not re.fullmatch(r'\d+-procs', f):
                os.symlink(path, os.path.join(d, f))
        elif not (f.startswith('result_') or f.lower().endswith(('.png', '.gif', '.jpg', '.jpeg', '.avi', '.mp4'))):
            shutil.copy(path, d)
    e = {k: v for k, v in os.environ.items() if not k.startswith('SV_FSILS_')}
    env = dict(env)
    if env:
        env.update(device_env())
    e.update(env)
    if launcher():
        cmd = launcher() + [str(nprocs)]
    else:
        cmd = ['mpirun']
        if os.geteuid() == 0:
            cmd.append('--allow-run-as-root')
        cmd += ['--oversubscribe']
        for k in env:
            cmd += ['-x', k]
        cmd += ['-np', str(nprocs)]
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


def device_summary(d):
    """What the closing line of the device solver in the output of the run in d says:
    (solves on the device, GMRES, CG, left to the CPU solver), or None without such a line."""
    found = None
    for ln in open(os.path.join(d, 'run.log'), errors='replace'):
        m = re.search(r'(\d+) solve\(s\) on the device \((\d+) GMRES, (\d+) CG\), (\d+) left to the CPU', ln)
        if m:
            found = tuple(int(x) for x in m.groups())
    return found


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
    known = [name for name, _, _ in CONFIGS]
    chosen = os.environ.get('CONFIGS', '').split() or [name for name in known if name not in NEED_GPU]
    pairs = [pair.split(':', 1) for pair in
             os.environ.get('PAIRS', 'cuda_mgs:host_mgs_grid cuda_cgs2:host_cgs2_grid').split()]
    unknown = [name for name in chosen + [x for pair in pairs for x in pair] if name not in known]
    if unknown or any(len(pair) != 2 for pair in pairs):
        sys.exit('CONFIGS and PAIRS take the names %s (PAIRS as A:B); not understood: %s'
                 % (' '.join(known), ' '.join(unknown) or os.environ.get('PAIRS')))

    # Everything else that can be wrong in what was given, before the first
    # run and not after some of them.
    try:
        nps = [int(x) for x in os.environ.get('NPS', '1 2 4').split()]
    except ValueError:
        nps = []
    if not nps or min(nps) < 1:
        sys.exit('NPS takes numbers of processes, for example "1 2 4"; not understood: ' + os.environ.get('NPS', ''))
    if device_env() is None:
        sys.exit('DEVICE_ENV takes NAME=VALUE pairs, for example "SV_FSILS_DEVICE_SYNC=1"; not understood: '
                 + os.environ['DEVICE_ENV'])
    first = (launcher() or ['mpirun'])[0]
    if shutil.which(first) is None:
        sys.exit("the launcher '%s' is not found (%s)"
                 % (first, 'LAUNCHER' if launcher() else 'the default; LAUNCHER names another, for example "srun -n"'))
    for which, what in (('ref', 'REF_EXE'), ('new', 'NEW_EXE')):
        if not (os.path.isfile(exe[which]) and os.access(exe[which], os.X_OK)):
            sys.exit('%s is not a program that can be run: %s' % (what, exe[which]))
    for case in cases:
        src = os.path.join(CASES_DIR, case)
        if not (os.path.isfile(os.path.join(src, 'solver.xml')) and os.path.isdir(os.path.join(src, 'mesh'))):
            sys.exit('no solver.xml and mesh folder in %s: the name of the case or CASES_DIR is not right' % src)

    os.makedirs(out, exist_ok=True)
    failed = 0
    for case in cases:
        for nprocs in nps:
            ref = None
            made = {}
            not_on_device = set()
            for name, which, env in CONFIGS:
                if name != 'ref' and name not in chosen:
                    continue
                d, rc = run(case, name, exe[which], env, nprocs, out)
                made[name] = d
                dev = device_summary(d)
                summary = 'device solves %d (GMRES %d, CG %d), on the CPU %d' % dev if dev else ''
                where = '%-24s np %d %-17s exit %s' % (case, nprocs, name, rc)
                if name == 'ref':
                    ref = d
                if rc != 0:
                    failed += 1
                if rc == 0 and env and (dev is None or dev[0] == 0):
                    # The run says nothing about the device solver, whatever its numbers are.
                    failed += 1
                    not_on_device.add(name)
                    if dev is None:
                        why = ('its output has no line of the device solver: is NEW_EXE the build with the device solver, '
                               'and does the launcher hand SV_FSILS_DEVICE on to the processes?')
                    else:
                        why = ("the device solver left all %d solve(s) to the CPU solver: see the lines 'not on the device' "
                               'in %s' % (dev[3], os.path.join(d, 'run.log')))
                    print('%s  NO SOLVE RAN ON THE DEVICE: %s' % (where, why), flush=True)
                elif rc == 0 and not env and dev is not None and dev[0] > 0:
                    failed += 1
                    print('%s  RAN ON A DEVICE WITHOUT A SWITCH (%s): something outside this script sets SV_FSILS_DEVICE '
                          'for the processes' % (where, summary), flush=True)
                elif name == 'ref':
                    n = len(rows('%s/%d-procs/histor.dat' % (d, nprocs))) if rc == 0 else 0
                    print('%s  history rows %d' % (where, n), flush=True)
                else:
                    verdict = compare(ref, d, nprocs)
                    if rc == 0 and verdict.startswith('NO OUTPUT'):
                        failed += 1
                    print('%s  %s  %s' % (where, verdict, summary), flush=True)
                err = open(os.path.join(d, 'run.err'), errors='replace').read().strip()
                if err:
                    print('      stderr: ' + err[:400].replace('\n', ' | '), flush=True)
            for a, b in pairs:
                if a not in made:
                    continue
                where = '%-24s np %d %-17s against %s:' % (case, nprocs, a, b)
                if b not in made:
                    print('%s  not compared: %s is not among CONFIGS' % (where, b), flush=True)
                elif a in not_on_device or b in not_on_device:
                    print('%s  not compared: %s did not run on a device'
                          % (where, ' and '.join(x for x in (a, b) if x in not_on_device)), flush=True)
                else:
                    print('%s  %s' % (where, compare(made[b], made[a], nprocs)), flush=True)
    if failed:
        print('%d run(s) failed, wrote no output, or did not use the device as their configuration asks (see above)'
              % failed, flush=True)
        sys.exit(1)


main()
