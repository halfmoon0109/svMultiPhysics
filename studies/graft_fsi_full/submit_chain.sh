#!/bin/bash
# 케이스를 SLURM 의존성으로 이어서 제출한다. graft_fsi_full 폴더에서 실행한다.
#
#   ./submit_chain.sh calib v3_rigid_pulsatile        # 보정·검증 먼저
#   ./submit_chain.sh A_host B_cm C_st                # 본 계산
#   AFTER=12345 ./submit_chain.sh calib ...           # 작업 12345(예: v1)가 정상 종료한 뒤에 시작
#   ./submit_chain.sh A_host/2_fsi B_cm/2_fsi         # Step A가 이미 끝났을 때 Step B만
#
# 인자는 cases/ 아래 폴더 이름이다.
#   1_prestrain이 있는 폴더(A_host, B_cm, C_st, calib, 복사한 calib_st 등): Step A → Step B(2_fsi 또는 2_inflate)
#   그 밖의 폴더(v1_poiseuille, v3_rigid_pulsatile): 그 폴더의 sbatch 하나
#   <케이스>/2_fsi처럼 Step B 폴더를 주면 Step B만 제출한다(시작할 때 prestrain.vtu 복사는 같다).
#   AFTER가 없으면 Step A 결과(1_prestrain/$NP-procs/result_$LAST.vtu)가 이미 있어야 한다
# 각 폴더의 svmultiphysics.sbatch를 그대로 쓰고, --chdir만 이 폴더 기준으로 넘긴다(폴더를 복사해도 맞게 돈다).
# Step B는 Step A가 정상 종료했을 때만 시작하고, Step A가 실패하면 함께 취소된다.
# Step B는 시작할 때 Step A 마지막 결과를 ../1_prestrain/prestrain.vtu로 복사한다.
# 이미 더 새 prestrain.vtu가 있으면(예: resave.py로 다시 저장해 올린 파일) 덮어쓰지 않는다.
set -eu
cd "$(dirname "$0")"
ROOT=$(pwd)
NP=64        # svmultiphysics.sbatch의 mpiexec -np와 같게
LAST=015     # Step A 마지막 step (Number_of_time_steps 15)

dep0=""
[ -n "${AFTER:-}" ] && dep0="--dependency=afterok:$AFTER --kill-on-invalid-dep=yes"

submit() {   # submit DIR [sbatch 옵션...]  (스크립트는 표준입력)
  local dir=$1; shift
  local j
  j=$(sbatch --parsable --chdir="$dir" "$@")
  echo "${j%%;*}"
}

[ $# -gt 0 ] || { sed -n '2,8p' "$0"; exit 1; }
for c in "$@"; do
  d=$ROOT/cases/$c
  if [ -f "$d/../1_prestrain/svmultiphysics.sbatch" ] && [ -f "$d/svmultiphysics.sbatch" ]; then
    b=$(cd "$d" && pwd)
    [ -n "$dep0" ] || [ -f "$b/../1_prestrain/$NP-procs/result_$LAST.vtu" ] \
      || { echo "$c: Step A 결과 ../1_prestrain/$NP-procs/result_$LAST.vtu 없음" >&2; exit 1; }
    copy="[ ../1_prestrain/prestrain.vtu -nt ../1_prestrain/$NP-procs/result_$LAST.vtu ] || cp ../1_prestrain/$NP-procs/result_$LAST.vtu ../1_prestrain/prestrain.vtu"
    s=$(sed "/^mpiexec/i $copy" "$b/svmultiphysics.sbatch" | submit "$b" $dep0)
    echo "$c: $s"
  elif [ -f "$d/1_prestrain/svmultiphysics.sbatch" ]; then
    b=$(ls -d "$d"/2_*/ | head -1); b=${b%/}
    a=$(submit "$d/1_prestrain" $dep0 < "$d/1_prestrain/svmultiphysics.sbatch")
    copy="[ ../1_prestrain/prestrain.vtu -nt ../1_prestrain/$NP-procs/result_$LAST.vtu ] || cp ../1_prestrain/$NP-procs/result_$LAST.vtu ../1_prestrain/prestrain.vtu"
    s=$(sed "/^mpiexec/i $copy" "$b/svmultiphysics.sbatch" \
        | submit "$b" --dependency=afterok:$a --kill-on-invalid-dep=yes)
    echo "$c: 1_prestrain $a -> $(basename "$b") $s"
  elif [ -f "$d/svmultiphysics.sbatch" ]; then
    s=$(submit "$d" $dep0 < "$d/svmultiphysics.sbatch")
    echo "$c: $s"
  else
    echo "$c: cases/$c에 svmultiphysics.sbatch 없음" >&2; exit 1
  fi
done
