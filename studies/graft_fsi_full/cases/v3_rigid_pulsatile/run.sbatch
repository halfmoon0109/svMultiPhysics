#!/bin/sh

#SBATCH --job-name=graft_v3

#SBATCH --output=%x.out

#SBATCH --export=ALL,ENSH_HOME=/engrid/ensh,LOGPATH=qe.out.log,GCMULTIJOB=0,JOB_SCRIPT=SBATCH

#SBATCH --nodes=1

#SBATCH --ntasks=64

#SBATCH --partition=all.q

#SBATCH --nodelist=node01

# v3: 강체 벽 맥동 유동 + RCR, 3000 step (3주기)
# 이 폴더에서 제출한다:  cd cases/v3_rigid_pulsatile && sbatch run.sbatch
# 솔버 출력은 log.txt, 결과는 <코어 수>-procs/ (64코어면 64-procs/). 이 파일의 출력(graft_v3.out)에는 실행 후 확인 값이 남는다.

# MULF Prestrain(upstream #785, 2026-11-24)이 들어간 빌드여야 한다. 2026-09 빌드는 그 이전이라 없을 가능성이 크다
SVMP_VERSION=2026-12
. $HOME/build/svmultiphysics_env_${SVMP_VERSION}.sh
echo "svMultiPhysics $SVMP_VERSION : $SVMP_HOME"
[ -x "$SVMP_HOME/bin/svmultiphysics" ] || { echo "svmultiphysics 실행 파일 없음: $SVMP_HOME/bin"; exit 1; }
echo "run dir: $(pwd)"

# solver.xml이 읽는 파일(mesh, 면, inflow, prestrain)이 모두 있는지 먼저 본다
[ -f solver.xml ] || { echo "solver.xml 없음: run.sbatch가 있는 폴더에서 sbatch를 실행할 것"; exit 1; }
missing=0
for f in $(sed -n 's#.*<[A-Za-z_]*_file_path> *\([^ <]*\) *</.*#\1#p' solver.xml); do
  [ -f "$f" ] || { echo "없는 파일: $f"; missing=1; }
done
[ $missing -eq 0 ] || exit 1

R=${SLURM_NTASKS}-procs
mpiexec -np $SLURM_NTASKS $SVMP_HOME/bin/svmultiphysics solver.xml > log.txt 2>&1
echo "svmultiphysics exit $?"

# 솔버는 NaN이나 선형 풀이 실패에서도 멈추지 않는다
nnan=$(grep -Eci '(^|[^a-z])-?nan([^a-z]|$)' log.txt)
[ "$nnan" -eq 0 ] || echo "경고: log.txt에 NaN이 든 줄 $nnan개"
nnc=$(grep -c "has not converged" log.txt)
[ "$nnc" -eq 0 ] || echo "경고: log.txt에 'has not converged' $nnc줄 (선형 풀이 미수렴)"

# 면 적분 출력에서 면 이름(10줄)으로 열을 찾아 "step 값 면적"을 뽑는다(9줄이 면적)
col() {
  awk -v face="$2" 'NR == 9 {split($0, A)} NR == 10 {for (i = 1; i <= NF; i++) if ($i == face) c = i}
    NR > 10 && c && $1 ~ /^[0-9]+$/ {print $1, $c, A[c]}' "$1"
}

# 3주기째(2001-3000 step) 관 중간 압력 최저/최고. 이 값으로 RCR이 맞는지 본다
col $R/B_NS_Pressure_average.txt lumen_wall | awk '$1 > 2000 {p = $2 / 133.322; if (n++ == 0 || p < lo) lo = p; if (p > hi) hi = p}
  END {if (n) printf "3주기 lumen_wall 압력 최저/최고: %.1f / %.1f mmHg (%d step)\n", lo, hi, n; else print "3주기 압력 자료 없음"}'
