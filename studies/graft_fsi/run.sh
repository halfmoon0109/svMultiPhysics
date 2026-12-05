#!/bin/bash
# usage: run.sh RUNDIR [nproc]   -- runs svmultiphysics in RUNDIR, log to RUNDIR/log.txt
SVMP=${SVMP:-/tmp/claude-0/s/240662636185/scratchpad/build_petsc/svMultiPhysics-build/bin/svmultiphysics}
cd "$1" && rm -rf ${2:-4}-procs && mpirun --allow-run-as-root -np ${2:-4} $SVMP solver.xml > log.txt 2>&1
