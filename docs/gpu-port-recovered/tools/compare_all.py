#!/usr/bin/env python3
"""Compare finished runs of verify_runs.py with their reference.

usage: compare_all.py RUNSDIR
Left out of the comparison of the restart file: every 8-byte field that holds a time in either file.
These are found by value, not by position: the CPU time at offset 40 of the first record, and
doubles that are a wall-clock time of today (seconds since 1970).
"""
import os, re, sys, time
import numpy as np

def rows(path):
    out = []
    for ln in open(path):
        m = re.match(r'\s*(\S+)\s+(\S+)\s+\S+\s+\[(.*?)\]\s+\[\s*(\S+)\s+(\S+)\s+\S+\s*\]', ln)
        if m:
            out.append((m.group(1), m.group(2), ' '.join(m.group(3).split()), m.group(4), m.group(5)))
    return out

def lin(h):
    tot = {}
    for r in h:
        try: tot[r[0]] = tot.get(r[0], 0) + int(r[3].rstrip('!'))
        except ValueError: pass
    return tot

def compare(ref, new, np_):
    a = open(f'{ref}/{np_}-procs/stFile_last.bin', 'rb').read()
    b = open(f'{new}/{np_}-procs/stFile_last.bin', 'rb').read()
    ha, hb = rows(f'{ref}/{np_}-procs/histor.dat'), rows(f'{new}/{np_}-procs/histor.dat')
    if len(a) != len(b) or len(a) % 8:
        return f'restart files differ in size or are not made of 8-byte fields ({len(a)}, {len(b)})'
    za, zb = np.frombuffer(a, dtype=np.float64), np.frombuffer(b, dtype=np.float64)
    ua, ub = np.frombuffer(a, dtype=np.uint64), np.frombuffer(b, dtype=np.uint64)
    now = time.time()
    with np.errstate(invalid='ignore'):
        wall = ((za > now - 3e5) & (za < now + 3e5)) | ((zb > now - 3e5) & (zb < now + 3e5))
    timef = wall.copy()
    timef[5] = True  # bytes 40..47: CPU time of the run
    nfield = int(np.count_nonzero((ua != ub) & ~timef))
    ntime = int(np.count_nonzero((ua != ub) & timef))
    with np.errstate(invalid='ignore', over='ignore'):
        fin = np.isfinite(za) & np.isfinite(zb) & (np.abs(za) < 1e200) & (np.abs(zb) < 1e200) & ~timef
        big = np.abs(za[fin]).max() if fin.any() else 0.0
        rel = float(np.abs(za[fin] - zb[fin]).max() / big) if big > 0 else 0.0
    la, lb = lin(ha), lin(hb)
    flagged = sum(1 for r in hb if r[3].endswith('!'))
    its = ' '.join(f'{k} {la.get(k)}/{lb.get(k)}' for k in sorted(set(la) | set(lb)))
    verdict = 'IDENTICAL' if (nfield == 0 and ha == hb) else ('same-iter ' if la == lb and len(ha) == len(hb) else 'DIFFERENT')
    return (f'{verdict:10s} fields differing {nfield:6d} of {len(za)} (time fields left out: {int(timef.sum())}, {ntime} differ)  '
            f'max|diff|/max|value| {rel:8.1e}  rows {len(ha)}/{len(hb)} hist-identical {ha == hb}  lin.its ref/new: {its}  at-limit {flagged}')

out = sys.argv[1]
names = sorted(os.listdir(out))
for case in ['small', 'tube']:
    for np_ in [1, 2, 4]:
        ref = f'{out}/{case}_ref_{np_}'
        if not os.path.isdir(ref): continue
        for cfg in ['off', 'host_mgs_serial', 'host_cgs2_serial', 'host_mgs_grid', 'host_cgs2_grid']:
            new = f'{out}/{case}_{cfg}_{np_}'
            if not os.path.exists(f'{new}/{np_}-procs/stFile_last.bin'): continue
            try: print(f'{case:5s} np {np_} {cfg:17s} {compare(ref, new, np_)}')
            except Exception as ex: print(f'{case:5s} np {np_} {cfg:17s} ERROR {ex}')
