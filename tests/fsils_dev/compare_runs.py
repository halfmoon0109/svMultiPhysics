#!/usr/bin/env python3
"""Run the solver on FSI cases of this repository with and without the device
path of FSILS (Code/Source/linear_solver/device) and compare the runs.

usage: compare_runs.py REF_EXE NEW_EXE OUTDIR [case ...]

  REF_EXE   svmultiphysics built from sources without the device solver
  NEW_EXE   svmultiphysics built from this tree
  OUTDIR    where the runs are made (a copy of each case per run: its
            files, and links to its folders, but to none the solver writes
            its results to)
  case      directories below tests/cases, each with a solver.xml; default:
            the four FSI pipe cases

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
              solver that way and no other. Its first word may be a path
              from the directory this script is started in
  RUN_TIMEOUT the seconds one run may take (default 3600; 0 for no limit).
              A run that takes longer is stopped by this script (its
              launcher is asked to end, and killed 30 s later if it has
              not), its line says 'STOPPED BY THIS SCRIPT', and it counts
              as a run that failed. The reference run on 1 process is the
              one that takes longest
  DEVICE_ENV  space-separated NAME=VALUE pairs added to the environment of
              every run with a device, for example "SV_FSILS_DEVICE_SYNC=1".
              Not the three switches that make a configuration what it is
              (SV_FSILS_DEVICE, SV_FSILS_DEVICE_ORTH, SV_FSILS_DEVICE_REDUCE).
              SV_FSILS_DEVICE_ID, which the host back end refuses, is given
              to the cuda configurations only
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
    and doubles that are a wall-clock time of today. Bytes after the last
    whole field (the restart file of a case with RIS or URIS surfaces ends
    with some) are compared as bytes, and the line says so.
  - the convergence history without its time columns, and the totals of the
    linear iterations per equation.
'IDENTICAL' means no field, no byte after the last field and no history row
differs. For a run that 'differs' the numbers that follow say by how much.
Restart files of two sizes are 'NOT COMPARED': that is no difference of
rounding. The files are looked for where the solver.xml of the case puts
them (Save_results_in_folder, Restart_file_name; by default <N>-procs and
stFile).

A comparison says something about the device solver only if the run used
it, and used it as its configuration says. The script reads that from two
lines of the device solver in the output of each run, the one of its first
solve ("GMRES and CG of FSILS run on a device ...") and its closing line
("N solve(s) on the device ..."):
  - a configuration with a device whose run has no closing line, or 0 solves
    on the device, gets 'NO SOLVE RAN ON THE DEVICE' in place of a
    comparison (NEW_EXE is not the build with the device solver, the
    launcher did not hand the switches on, or the device solver left every
    solve of this case to the CPU solver);
  - one whose first line names another back end, orthogonalisation or order
    of summation than the configuration gets 'DID NOT RUN AS ITS
    CONFIGURATION' (something outside this script sets the switches);
  - 'ref' or 'off' with solves on a device gets 'RAN ON A DEVICE WITHOUT A
    SWITCH' (the same).
The pairs of such a run, and those of a run that did not end with exit
status 0, are not compared; when 'ref' is such a run, no run is compared
with it.

The exit status is 0 when every run ended with exit status 0, wrote output
that could be compared and used the device if and only if, and as, its
configuration asks; 1 otherwise. Runs that differ from 'ref' do not change
it: cgs2 and the order of summation of a GPU differ from FSILS by rounding.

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
import xml.etree.ElementTree as ET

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
# The switches that make a configuration what it is, and the one that only
# the CUDA back end takes.
CONFIG_SWITCHES = ('SV_FSILS_DEVICE', 'SV_FSILS_DEVICE_ORTH', 'SV_FSILS_DEVICE_REDUCE')
CUDA_ONLY = ('SV_FSILS_DEVICE_ID',)


def launcher():
    """The words of LAUNCHER, or None for the default (mpirun). A first word
    with a directory in it is taken from the directory this script was
    started in: the runs are started in their run folders."""
    words = os.environ.get('LAUNCHER', '').split()
    if words and os.sep in words[0]:
        words[0] = os.path.abspath(words[0])
    return words or None


def run_timeout():
    """The seconds a run may take (RUN_TIMEOUT, default 3600), 0 for no limit;
    None when RUN_TIMEOUT is not such a number."""
    try:
        limit = float(os.environ.get('RUN_TIMEOUT') or 3600)
    except ValueError:
        return None
    return limit if 0 <= limit < float('inf') else None


def device_env():
    """The NAME=VALUE pairs of DEVICE_ENV as a list of (name, value); None for a word that is not such a pair."""
    pairs = []
    for word in os.environ.get('DEVICE_ENV', '').split():
        name, eq, value = word.partition('=')
        if not name or not eq:
            return None
        pairs.append((name, value))
    return pairs


def output_names(case):
    """Where a run of the case puts what is compared, as its solver.xml says:
    the folder of the results (None for the default, <N>-procs) and the
    name of the restart file without '_last.bin'. ValueError says what of
    it this script cannot work with."""
    path = os.path.join(CASES_DIR, case, 'solver.xml')
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as ex:
        raise ValueError('%s cannot be read as XML (%s)' % (path, ex))

    def text(tag):
        found = next(root.iter(tag), None)
        return (found.text or '').strip(' \t\r\n') if found is not None else ''

    folder = text('Save_results_in_folder') or None
    if folder is not None:
        parts = os.path.normpath(folder).split(os.sep)
        if os.path.isabs(folder) or parts[0] in ('..', '.'):
            raise ValueError('%s sets Save_results_in_folder to %s: every run would write to the same folder. '
                             'A folder inside the run folder can be compared' % (path, folder))
    return folder, text('Restart_file_name') or 'stFile'


def output_dir(d, names, nprocs):
    return os.path.join(d, names[0] or '%d-procs' % nprocs)


def link_case(src, d, own, top=True):
    """Fills the run folder d from the case folder src. 'own' is the path of
    the folder the solver.xml of the case names for its results, word by
    word. The run folder gets no link to it, and none to a folder above it:
    such a folder is made anew, with links to what else the case keeps in
    it, so that a result folder inside the folder of the mesh leaves the
    mesh where the run looks for it."""
    for f in sorted(os.listdir(src)):
        path = os.path.join(src, f)
        if own and f == own[0]:
            if len(own) > 1 and os.path.isdir(path):
                os.makedirs(os.path.join(d, f))
                link_case(path, os.path.join(d, f), own[1:], False)
        elif os.path.isdir(path):
            if not (top and re.fullmatch(r'\d+-procs', f)):
                os.symlink(path, os.path.join(d, f))
        elif not top:
            os.symlink(path, os.path.join(d, f))
        elif not (f.startswith('result_') or f.lower().endswith(('.png', '.gif', '.jpg', '.jpeg', '.avi', '.mp4'))):
            shutil.copy(path, d)


def run(case, name, exe, env, nprocs, out, names):
    """Makes one run in a folder of its own. Returns the folder and the exit
    status of the launcher, None for a run that this script stopped."""
    d = os.path.join(out, '%s_%s_%d' % (case.replace('/', '-'), name, nprocs))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    # The run folder gets the files of the case, without its pictures, films
    # and stored results, and links to its folders (the mesh), without the
    # output folders of a run that was made in the case folder itself: a run
    # would write through such a link, every run to the same folder.
    link_case(os.path.join(CASES_DIR, case), d, os.path.normpath(names[0]).split(os.sep) if names[0] else [])
    e = {k: v for k, v in os.environ.items() if not k.startswith('SV_FSILS_')}
    env = dict(env)
    if env:
        env.update((k, v) for k, v in device_env() if name in NEED_GPU or k not in CUDA_ONLY)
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
        process = subprocess.Popen(cmd, cwd=d, stdout=lo, stderr=le, env=e)
        try:
            rc = process.wait(timeout=run_timeout() or None)
        except subprocess.TimeoutExpired:
            # The launcher is asked to end, so that it can end the processes
            # it started, on other nodes too; only one that does not is
            # killed, which may leave them behind.
            rc = None
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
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


def device_start(d):
    """What the line of the first solve on a device in the output of the run in d names, as the switches that
    ask for it: {'SV_FSILS_DEVICE': ..., 'SV_FSILS_DEVICE_ORTH': ..., 'SV_FSILS_DEVICE_REDUCE': ...}, with '?'
    for what the line does not say; None without such a line."""
    for ln in open(os.path.join(d, 'run.log'), errors='replace'):
        if 'GMRES and CG of FSILS run on a device' not in ln:
            continue
        orth = re.search(r'; orthogonalisation (\w+)', ln)
        said = {'SV_FSILS_DEVICE': 'cuda' if 'CUDA device' in ln else 'host' if 'host back end' in ln else '?',
                'SV_FSILS_DEVICE_ORTH': orth.group(1) if orth else '?'}
        if said['SV_FSILS_DEVICE'] == 'host':
            said['SV_FSILS_DEVICE_REDUCE'] = ('grid' if 'in the order of a CUDA grid' in ln
                                              else 'serial' if 'in the order of FSILS' in ln else '?')
        return said
    return None


def compare(ref, new):
    """Compares the output of two runs, each given by the folder of its results and the name of its restart file."""
    try:
        a = open(os.path.join(ref[0], ref[1] + '_last.bin'), 'rb').read()
        b = open(os.path.join(new[0], new[1] + '_last.bin'), 'rb').read()
        ha = rows(os.path.join(ref[0], 'histor.dat'))
        hb = rows(os.path.join(new[0], 'histor.dat'))
    except FileNotFoundError as ex:
        return 'NO OUTPUT (%s)' % ex.filename
    for data, of in ((a, ref), (b, new)):
        if len(data) < 48:
            return 'NO OUTPUT (%s has %d bytes)' % (os.path.join(of[0], of[1] + '_last.bin'), len(data))
    la, lb = linear_iterations(ha), linear_iterations(hb)
    at_limit = sum(1 for r in hb if r[3].endswith('!'))
    its = ' '.join('%s %s/%s' % (k, la.get(k), lb.get(k)) for k in sorted(set(la) | set(lb)))
    history = ('history rows %d/%d identical %s  linear iterations ref/new: %s  rows at the iteration limit %d'
               % (len(ha), len(hb), ha == hb, its, at_limit))
    if len(a) != len(b):
        return 'NOT COMPARED: the restart files have %d and %d bytes  %s' % (len(a), len(b), history)
    whole = len(a) - len(a) % 8
    za, zb = np.frombuffer(a[:whole], dtype=np.float64), np.frombuffer(b[:whole], dtype=np.float64)
    ua, ub = np.frombuffer(a[:whole], dtype=np.uint64), np.frombuffer(b[:whole], dtype=np.uint64)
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
    # What follows the last whole field: a case with RIS or URIS surfaces
    # ends its restart file with flags of one byte each.
    rest = ''
    if whole < len(a):
        rest = '  the %d byte(s) after the last field %s' % (len(a) - whole, 'equal' if a[whole:] == b[whole:] else 'DIFFER')
    verdict = 'IDENTICAL' if (nfield == 0 and a[whole:] == b[whole:] and ha == hb) else 'differs'
    return ('%-9s fields differing %6d of %d (%d time fields left out)%s  max|diff|/max|value| %8.1e  %s'
            % (verdict, nfield, len(za), int(timef.sum()), rest, rel, history))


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
    taken = [k for k, _ in device_env() if k in CONFIG_SWITCHES]
    if taken:
        sys.exit('DEVICE_ENV cannot set %s: the configurations do (CONFIGS chooses among them), and a run would '
                 'be reported under the name of a configuration it did not have' % ' and '.join(taken))
    if run_timeout() is None:
        sys.exit('RUN_TIMEOUT takes the seconds a run may take, 0 for no limit; not understood: '
                 + os.environ['RUN_TIMEOUT'])
    first = (launcher() or ['mpirun'])[0]
    if shutil.which(first) is None:
        sys.exit("the launcher '%s' is not found (%s)"
                 % (first, 'LAUNCHER' if launcher() else 'the default; LAUNCHER names another, for example "srun -n"'))
    for which, what in (('ref', 'REF_EXE'), ('new', 'NEW_EXE')):
        if not (os.path.isfile(exe[which]) and os.access(exe[which], os.X_OK)):
            sys.exit('%s is not a program that can be run: %s' % (what, exe[which]))
    names = {}
    for case in cases:
        src = os.path.join(CASES_DIR, case)
        if not os.path.isfile(os.path.join(src, 'solver.xml')):
            sys.exit('no solver.xml in %s: the name of the case or CASES_DIR is not right' % src)
        try:
            names[case] = output_names(case)
        except ValueError as ex:
            sys.exit(str(ex))

    os.makedirs(out, exist_ok=True)
    failed = 0
    for case in cases:
        for nprocs in nps:
            ref = None
            made = {}
            bad = set()    # runs that count for the exit status
            unusable = {}  # why the pairs of a run are not compared
            for name, which, env in CONFIGS:
                if name != 'ref' and name not in chosen:
                    continue
                d, rc = run(case, name, exe[which], env, nprocs, out, names[case])
                result = (output_dir(d, names[case], nprocs), names[case][1])
                made[name] = result
                dev = device_summary(d)
                summary = 'device solves %d (GMRES %d, CG %d), on the CPU %d' % dev if dev else ''
                if rc is None:
                    ended = 'STOPPED BY THIS SCRIPT after %g s (RUN_TIMEOUT)' % run_timeout()
                else:
                    ended = 'exit %d' % rc
                where = '%-24s np %d %-17s %s' % (case, nprocs, name, ended)
                if name == 'ref':
                    ref = result
                if rc is None:
                    bad.add(name)
                    unusable[name] = 'was stopped by this script after %g s (RUN_TIMEOUT)' % run_timeout()
                elif rc != 0:
                    bad.add(name)
                    unusable[name] = 'ended with exit status %d' % rc

                # Did the run use the device as its configuration says? A run
                # that failed may have ended before its closing line.
                short = why = None
                if env and dev is None and rc == 0:
                    short = 'did not run on a device'
                    why = ('NO SOLVE RAN ON THE DEVICE: its output has no line of the device solver: is NEW_EXE the build '
                           'with the device solver, and does the launcher hand SV_FSILS_DEVICE on to the processes?')
                elif env and dev is not None and dev[0] == 0:
                    short = 'did not run on a device'
                    why = ("NO SOLVE RAN ON THE DEVICE: the device solver left all %d solve(s) to the CPU solver: see the "
                           "lines 'not on the device' in %s" % (dev[3], os.path.join(d, 'run.log')))
                elif env and dev is not None:
                    said = device_start(d) or {}
                    asked = dict(env)
                    asked.setdefault('SV_FSILS_DEVICE_REDUCE', said.get('SV_FSILS_DEVICE_REDUCE'))
                    other = ['%s=%s' % (k, said.get(k, '?')) for k in CONFIG_SWITCHES if said.get(k) != asked[k]]
                    if other:
                        short = 'did not run as its configuration'
                        why = ('DID NOT RUN AS ITS CONFIGURATION (%s): the line of its first solve on a device in %s names '
                               '%s: something outside this script sets the switches of the device solver for the processes'
                               % (summary, os.path.join(d, 'run.log'), ' '.join(other)))
                elif not env and dev is not None and dev[0] > 0:
                    short = 'ran on a device'
                    why = ('RAN ON A DEVICE WITHOUT A SWITCH (%s): something outside this script sets SV_FSILS_DEVICE '
                           'for the processes' % summary)
                if why:
                    bad.add(name)
                    unusable.setdefault(name, short)
                    print('%s  %s' % (where, why), flush=True)
                elif name == 'ref' and rc is None:
                    print(where, flush=True)
                elif name == 'ref':
                    try:
                        print('%s  history rows %d' % (where, len(rows(os.path.join(result[0], 'histor.dat')))), flush=True)
                    except FileNotFoundError as ex:
                        bad.add(name)
                        print('%s  NO OUTPUT (%s)' % (where, ex.filename), flush=True)
                else:
                    if 'ref' in unusable:
                        verdict = 'not compared: ref ' + unusable['ref']
                    else:
                        verdict = compare(ref, result)
                    if verdict.startswith(('NO OUTPUT', 'NOT COMPARED')):
                        bad.add(name)
                    if env and dev is None:
                        summary = 'no line of the device solver in its output'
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
                elif a in unusable or b in unusable:
                    print('%s  not compared: %s' % (where, '; '.join('%s %s' % (x, unusable[x]) for x in (a, b)
                                                                    if x in unusable)), flush=True)
                else:
                    verdict = compare(made[b], made[a])
                    if verdict.startswith(('NO OUTPUT', 'NOT COMPARED')):
                        bad.update((a, b))
                    print('%s  %s' % (where, verdict), flush=True)
            failed += len(bad)
    if failed:
        print('%d run(s) failed, wrote no output that could be compared, or did not use the device as their '
              'configuration asks (see above)' % failed, flush=True)
        sys.exit(1)

main()
