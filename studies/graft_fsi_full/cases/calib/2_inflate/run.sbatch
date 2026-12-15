#!/bin/sh

#SBATCH --job-name=graft_calib_2

#SBATCH --output=%x.out

#SBATCH --export=ALL,ENSH_HOME=/engrid/ensh,LOGPATH=qe.out.log,GCMULTIJOB=0,JOB_SCRIPT=SBATCH

#SBATCH --nodes=1

#SBATCH --ntasks=64

#SBATCH --partition=all.q

#SBATCH --nodelist=node01

# calib: 109 -> 156 mmHg 팽창, 5 step. ../1_prestrain/prestrain.vtu가 있어야 한다
# 이 폴더에서 제출한다:  cd cases/calib/2_inflate && sbatch run.sbatch
# 솔버 출력은 log.txt, 결과는 <코어 수>-procs/ (64코어면 64-procs/). 이 파일의 출력(graft_calib_2.out)에는 실행 후 확인 값이 남는다.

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

grep -q "The file has no points" log.txt && \
  echo "../1_prestrain/prestrain.vtu를 못 읽음: python+VTK가 있는 곳에서 scripts/resave.py로 다시 저장해 덮어쓰고 다시 제출"

# 빠른 확인: 내면 평균 반경 변위(um). 목표 host 39.6, CM 36.7, ST 4.6.
# 관 끝 영향 때문에 calib_dr.py의 중앙부 값보다 조금 작다(coarse에서 0.985배). 최종 E*는 calib_dr.py로 정한다.
col $R/B_ST_Displacement_flux.txt wall_lumen | awk '{r = -1000 * $2 / $3} END {printf "내면 평균 반경 변위 (마지막 step): %.2f um\n", r}'
echo "calib_dr.py용 파일: $R/result_$(printf %03d $(sed -n 's#.*<Number_of_time_steps> *\([0-9]*\) *<.*#\1#p' solver.xml)).vtu"
