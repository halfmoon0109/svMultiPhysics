#!/usr/bin/env python3
"""Run the real solver on two small FSI cases with and without the device path and compare.

usage: verify_runs.py OUTDIR [case ...]        cases: small tube (default: both)

For every case and every number of MPI processes (1, 2, 4):
  ref               executable built from the unchanged sources
  off               new executable, no switch set
  host_*            new executable, SV_FSILS_DEVICE=host with mgs|cgs2 and serial|grid
Each run is compared with 'ref' at the same number of processes:
  - bytes of the last restart file outside the 8-byte CPU-time field of each record
  - the same file read as doubles: largest difference relative to the largest value
  - the convergence history (all columns but the times), and the linear iteration counts
"""
import os
import re
import subprocess
import sys

import numpy as np

SP = '/path/to/scratch'
REF = SP + '/build-cpu/svMultiPhysics-build/bin/svmultiphysics'
NEW = os.environ.get('NEW_EXE', SP + '/gpu/build-host/svMultiPhysics-build/bin/svmultiphysics')
CASES = {
    'small': dict(files=[SP + '/bench/small/solver.xml'], mesh=SP + '/bench/small/mesh'),
    'tube': dict(files=[SP + '/wf2/fsiinput2/r/tpl_3steps/solver.xml', SP + '/wf2/fsiinput2/r/tpl_3steps/wall_common.xml'],
                 mesh=SP + '/wf2/fsiinput2/tube/t12'),
}


def dev(orth, reduce):
    return {'SV_FSILS_DEVICE': 'host', 'SV_FSILS_DEVICE_ORTH': orth, 'SV_FSILS_DEVICE_REDUCE': reduce}


CONFIGS = [
    ('ref', REF, {}),
    ('off', NEW, {}),
    ('host_mgs_serial', NEW, dev('mgs', 'serial')),
    ('host_cgs2_serial', NEW, dev('cgs2', 'serial')),
    ('host_mgs_grid', NEW, dev('mgs', 'grid')),
    ('host_cgs2_grid', NEW, dev('cgs2', 'grid')),
]
NPS = [int(x) for x in os.environ.get('NPS', '1 2 4').split()]


def run(case, name, exe, env, np_, out):
    d = os.path.join(out, f'{case}_{name}_{np_}')
    subprocess.run(['rm', '-rf', d], check=True)
    os.makedirs(d)
    os.symlink(CASES[case]['mesh'], os.path.join(d, 'mesh'))
    for f in CASES[case]['files']:
        subprocess.run(['cp', f, d], check=True)
    e = {k: v for k, v in os.environ.items() if not k.startswith('SV_FSILS_')}
    e.update(env)
    cmd = ['mpirun', '--allow-run-as-root', '--oversubscribe', '-np', str(np_)]
    for k in env:
        cmd += ['-x', k]
    cmd += [exe, 'solver.xml']
    with open(os.path.join(d, 'run.log'), 'w') as lo, open(os.path.join(d, 'run.err'), 'w') as le:
        try:
            rc = subprocess.run(cmd, cwd=d, stdout=lo, stderr=le, env=e, timeout=1800).returncode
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


def lin_its(h):
    tot = {}
    for r in h:
        try:
            tot[r[0]] = tot.get(r[0], 0) + int(r[3].rstrip('!'))
        except ValueError:
            pass
    return tot


def compare(ref, new, np_):
    try:
        a = open(f'{ref}/{np_}-procs/stFile_last.bin', 'rb').read()
        b = open(f'{new}/{np_}-procs/stFile_last.bin', 'rb').read()
        ha, hb = rows(f'{ref}/{np_}-procs/histor.dat'), rows(f'{new}/{np_}-procs/histor.dat')
    except FileNotFoundError as ex:
        return f'NO OUTPUT ({ex.filename})'
    if len(a) != len(b) or len(a) == 0:
        return f'restart files differ in size ({len(a)}, {len(b)})'
    rec = len(a) // np_
    mask = np.ones(len(a), dtype=bool)
    for r in range(np_):
        mask[r * rec + 40: r * rec + 48] = False
    x, y = np.frombuffer(a, dtype=np.uint8), np.frombuffer(b, dtype=np.uint8)
    nbytes = int(np.count_nonzero((x != y) & mask))
    rel = float('nan')
    if len(a) % 8 == 0:
        za = np.frombuffer(a, dtype=np.float64).copy()
        zb = np.frombuffer(b, dtype=np.float64).copy()
        m8 = mask.reshape(-1, 8).all(axis=1)
        za, zb = za[m8], zb[m8]
        fin = np.isfinite(za) & np.isfinite(zb) & (np.abs(za) < 1e200) & (np.abs(zb) < 1e200)
        big = np.abs(za[fin]).max() if fin.any() else 0.0
        rel = float(np.abs(za[fin] - zb[fin]).max() / big) if big > 0 else 0.0
    same_hist = ha == hb
    la, lb = lin_its(ha), lin_its(hb)
    flagged = sum(1 for r in hb if r[3].endswith('!'))
    its = ' '.join(f'{k} {la.get(k)}/{lb.get(k)}' for k in sorted(set(la) | set(lb)))
    verdict = 'IDENTICAL' if (nbytes == 0 and same_hist) else 'differs'
    return (f'{verdict:9s} bytes differing {nbytes:8d}  max rel diff {rel:9.2e}  history rows {len(ha)}/{len(hb)} '
            f'same {same_hist}  linear iterations ref/new: {its}  rows at the iteration limit: {flagged}')


def main():
    out = sys.argv[1]
    cases = sys.argv[2:] or ['small', 'tube']
    os.makedirs(out, exist_ok=True)
    for case in cases:
        for np_ in NPS:
            ref = None
            for name, exe, env in CONFIGS:
                d, rc = run(case, name, exe, env, np_, out)
                log = open(os.path.join(d, 'run.log')).read()
                devlines = [ln for ln in log.splitlines() if ln.startswith('[fsils_dev]')]
                summ = ''
                for ln in devlines:
                    m = re.search(r'(\d+) solve\(s\) on the device \((\d+) GMRES, (\d+) CG\), (\d+) left to the CPU', ln)
                    if m:
                        summ = f'device solves {m.group(1)} (GMRES {m.group(2)}, CG {m.group(3)}), on CPU {m.group(4)}'
                if name == 'ref':
                    ref = d
                    print(f'{case:5s} np {np_} {name:17s} exit {rc}  rows {len(rows(d + f"/{np_}-procs/histor.dat"))}', flush=True)
                else:
                    print(f'{case:5s} np {np_} {name:17s} exit {rc}  {compare(ref, d, np_)}  {summ}', flush=True)
                err = open(os.path.join(d, 'run.err')).read().strip()
                if err:
                    print('      stderr: ' + err[:300].replace('\n', ' | '), flush=True)


main()
