#!/bin/sh

#SBATCH --job-name=graft_B_cm_1

#SBATCH --output=%x.out

#SBATCH --export=ALL,ENSH_HOME=/engrid/ensh,LOGPATH=qe.out.log,GCMULTIJOB=0,JOB_SCRIPT=SBATCH

#SBATCH --nodes=1

#SBATCH --ntasks=64

#SBATCH --partition=all.q

#SBATCH --nodelist=node01

# B_cm (compliance-matched graft) Step A: MULF prestrain, 109 mmHg, 15 step
# 이 폴더에서 제출한다:  cd cases/B_cm/1_prestrain && sbatch run.sbatch
# 솔버 출력은 log.txt, 결과는 <코어 수>-procs/ (64코어면 64-procs/). 이 파일의 출력(graft_B_cm_1.out)에는 실행 후 확인 값이 남는다.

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

rm -f prestrain.vtu    # 이전 Step A의 prestrain.vtu가 남지 않게 한다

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

# Step A 잔차: 마지막/첫 값이 1e-6 이하면 통과
awk -F, 'NR == 2 {r0 = $2} NR > 1 {r = $2; n = $1}
  END {q = (r0 > 0) ? r / r0 : -1; printf "prestrain 잔차: step %s, 처음 %g, 마지막 %g, 비 %g %s\n", n, r0, r, q,
       (q >= 0 && q <= 1e-6) ? "(통과)" : "(확인 필요: 1e-6 초과)"}' $R/prestrain_residual.csv

# 마지막 결과를 Step B가 읽는 prestrain.vtu로 복사한다.
# 클러스터 VTK가 못 읽으면 Step B가 'The file has no points'로 바로 멈춘다. 그때는 이 파일을 resave.py로 다시 저장해 덮어쓴다.
N=$(sed -n 's#.*<Number_of_time_steps> *\([0-9]*\) *<.*#\1#p' solver.xml)
LAST=$R/result_$(printf %03d $N).vtu
if [ -f $LAST ]; then
  cp -f $LAST prestrain.vtu && echo "prestrain.vtu <- $LAST"
  echo "다음: cd ../2_fsi && sbatch run.sbatch"
else
  echo "$LAST 없음: Step A가 끝나지 않았다. log.txt 확인"
fi
