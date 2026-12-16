#!/bin/bash
# PETSc 3.26.1(MUMPS, ScaLAPACK, METIS, ParMETIS, OpenBLAS 포함)과, 그 PETSc를 쓰는 svMultiPhysics를 빌드한다.
#
# 기존 빌드(svmultiphysics_env_2026-12.sh, trilinos 구성)는 건드리지 않는다. 같은 소스·컴파일러·VTK 설정으로
# 기존 build 폴더 옆(build-petsc)에 PETSc 구성(Trilinos 없이, upstream Docker의 build-petsc와 같은 방식)을 새로 만든다.
# PETSc configure가 패키지를 인터넷에서 내려받으므로 인터넷이 되는 로그인 노드에서 돌린다(전체 약 1시간):
#
#   nohup bash build_petsc.sh > build_petsc.log 2>&1 &
#   tail -f build_petsc.log
#
# 끝나면 $HOME/build/svmultiphysics_env_2026-12-petsc.sh가 생긴다. sbatch에서 SVMP_VERSION=2026-12-petsc로 쓴다.
# 다시 돌리면 이미 끝난 단계(PETSc 설치, svMultiPhysics 빌드)는 건너뛴다.
# 실패하면 build_petsc.log 끝부분(PETSc configure 단계면 그 안내에 나오는 configure.log 끝부분도)을 보낸다.

OLD_VER=${OLD_VER:-2026-12}                 # 기존 env 스크립트 이름의 버전
NEW_VER=${NEW_VER:-${OLD_VER}-petsc}        # 새 env 스크립트 이름의 버전
ENV_DIR=${ENV_DIR:-$HOME/build}             # env 스크립트가 있는 폴더
PETSC_TAG=v3.26.1                           # upstream Docker와 같은 버전
PETSC_SRC=${PETSC_SRC:-$HOME/build/petsc-src-${PETSC_TAG#v}}
PETSC_PREFIX=${PETSC_PREFIX:-$HOME/build/petsc-${PETSC_TAG#v}}
PETSC_ARCH=arch-opt
NP=${NP:-16}                                # make 병렬 수

step() { echo; echo "===== $(date '+%F %T') $*"; }
die()  { echo; echo "!! $*" >&2; exit 1; }

step "0. 환경 확인"
SVMP_VERSION=$OLD_VER
ENV_OLD=$ENV_DIR/svmultiphysics_env_${OLD_VER}.sh
[ -f "$ENV_OLD" ] || die "$ENV_OLD 없음"
source "$ENV_OLD"
set -eo pipefail
OLD_BUILD=$(cd "$SVMP_HOME/.." && pwd)      # 기존 상위 build 폴더(svMultiPhysics-build의 부모)
[ -f "$OLD_BUILD/CMakeCache.txt" ] || die "$OLD_BUILD/CMakeCache.txt 없음"
cache() { sed -n "/^$1:[A-Z]*=/{s/^[^=]*=//p;q;}" "$OLD_BUILD/CMakeCache.txt"; }
SRC=$(cache CMAKE_HOME_DIRECTORY)
NEW_BUILD=$(dirname "$OLD_BUILD")/build-petsc
SVMP_BIN=$NEW_BUILD/svMultiPhysics-build/bin/svmultiphysics

echo "기존 SVMP_HOME : $SVMP_HOME"
echo "소스           : $SRC"
echo "새 빌드        : $NEW_BUILD"
echo "PETSc          : $PETSC_SRC -> $PETSC_PREFIX"
for t in mpicc mpicxx mpif90 mpiexec cmake git python3 make curl; do
  printf '  %-8s %s\n' "$t" "$(command -v $t || echo '없음')"
done
for t in mpicc mpicxx mpif90 cmake git python3 make; do command -v $t >/dev/null || die "$t 없음"; done
echo "  mpicc : $(mpicc --version | head -1)   [$(mpicc --showme 2>/dev/null || mpicc -show)]"
echo "  mpicxx: $(mpicxx --version | head -1)"
echo "  mpif90: $(mpif90 --version | head -1)   [$(mpif90 --showme 2>/dev/null || mpif90 -show)]"
echo "  $(cmake --version | head -1), $(python3 --version)"
echo "기존 빌드 설정:"
for v in CMAKE_GENERATOR CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_C_FLAGS CMAKE_CXX_FLAGS CMAKE_BUILD_TYPE \
         CMAKE_PREFIX_PATH SV_LOCAL_VTK_PATH SV_ADDITIONAL_CMAKE_ARGS SV_EXTERNALS_ADDITIONAL_CMAKE_ARGS SV_USE_TRILINOS; do
  echo "  $v=$(cache $v)"
done

echo "내려받을 곳 접속 확인(000이면 접속 안 됨):"
for u in https://gitlab.com https://github.com https://bitbucket.org https://mumps-solver.org https://web.cels.anl.gov; do
  echo "  $u -> $(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -I "$u" || true)"
done

# PETSc가 내려받아 빌드하는 ScaLAPACK은 cmake 3.26 이상이 필요하다. 낮으면 PETSc가 cmake도 내려받아 쓴다.
CMV=$(cmake --version | awk 'NR==1{print $3}')
EXTRA=""
if [ "$(printf '%s\n' 3.26.0 "$CMV" | sort -V | head -1)" != 3.26.0 ]; then
  EXTRA="--download-cmake"; echo "cmake $CMV < 3.26: --download-cmake 추가"
fi

if [ -f "$PETSC_PREFIX/lib/petsc/conf/petscvariables" ]; then
  step "1–3. PETSc 이미 설치됨: $PETSC_PREFIX (건너뜀)"
else
  step "1. PETSc 소스 받기"
  [ -d "$PETSC_SRC" ] || git clone --depth 1 --branch $PETSC_TAG https://gitlab.com/petsc/petsc.git "$PETSC_SRC"
  cd "$PETSC_SRC"

  step "2. PETSc configure (패키지 내려받기·빌드 포함, 20–40분)"
  # --with-fortran-bindings=0: PETSc의 Fortran 인터페이스는 쓰지 않는다(MUMPS·ScaLAPACK은 Fortran으로 빌드된다).
  # OpenBLAS TARGET=ZEN: 빌드하는 로그인 노드와 상관없이 node01(AMD EPYC)에 맞는 AVX2 커널로 만든다.
  python3 ./configure PETSC_ARCH=$PETSC_ARCH --prefix="$PETSC_PREFIX" \
    --with-cc=mpicc --with-cxx=mpicxx --with-fc=mpif90 \
    --with-debugging=0 COPTFLAGS=-O2 CXXOPTFLAGS=-O2 FOPTFLAGS=-O2 \
    --with-shared-libraries=1 --with-x=0 --with-fortran-bindings=0 \
    --download-openblas --download-openblas-make-options="TARGET=ZEN" \
    --download-scalapack --download-mumps --download-metis --download-parmetis \
    --with-make-np=$NP $EXTRA \
    || die "PETSc configure 실패: $PETSC_SRC/$PETSC_ARCH/lib/petsc/conf/configure.log (없으면 $PETSC_SRC/configure.log) 끝 100줄을 보내 주세요"

  step "3. PETSc make / install"
  make PETSC_DIR="$PETSC_SRC" PETSC_ARCH=$PETSC_ARCH all || die "PETSc make 실패: $PETSC_SRC/$PETSC_ARCH/lib/petsc/conf/make.log 끝 100줄을 보내 주세요"
  make PETSC_DIR="$PETSC_SRC" PETSC_ARCH=$PETSC_ARCH install
  make PETSC_DIR="$PETSC_PREFIX" PETSC_ARCH= check \
    || echo "!! PETSc make check 실패(로그인 노드에서 mpiexec가 막혀 있어도 생긴다). svMultiPhysics 빌드는 계속한다"
fi

if [ -x "$SVMP_BIN" ]; then
  step "4. svMultiPhysics(PETSc 구성) 이미 빌드됨 (건너뜀)"
else
  step "4. svMultiPhysics(PETSc 구성) 빌드 (20–40분)"
  G=$(cache CMAKE_GENERATOR)
  cmake -S "$SRC" -B "$NEW_BUILD" ${G:+-G "$G"} \
    -DCMAKE_C_COMPILER="$(cache CMAKE_C_COMPILER)" -DCMAKE_CXX_COMPILER="$(cache CMAKE_CXX_COMPILER)" \
    -DCMAKE_C_FLAGS="$(cache CMAKE_C_FLAGS)" -DCMAKE_CXX_FLAGS="$(cache CMAKE_CXX_FLAGS)" \
    -DCMAKE_BUILD_TYPE="$(cache CMAKE_BUILD_TYPE)" -DCMAKE_PREFIX_PATH="$(cache CMAKE_PREFIX_PATH)" \
    -DSV_LOCAL_VTK_PATH="$(cache SV_LOCAL_VTK_PATH)" \
    -DSV_ADDITIONAL_CMAKE_ARGS="$(cache SV_ADDITIONAL_CMAKE_ARGS)" \
    -DSV_EXTERNALS_ADDITIONAL_CMAKE_ARGS="$(cache SV_EXTERNALS_ADDITIONAL_CMAKE_ARGS)" \
    -DSV_USE_TRILINOS=OFF -DSV_PETSC_DIR="$PETSC_PREFIX"
  cmake --build "$NEW_BUILD" -j "$NP" || die "svMultiPhysics 빌드 실패: build_petsc.log 끝 100줄을 보내 주세요"
fi
"$SVMP_BIN" --version

step "5. env 스크립트"
ENV_NEW=$ENV_DIR/svmultiphysics_env_${NEW_VER}.sh
cat > "$ENV_NEW" <<EOF
# PETSc 구성 svMultiPhysics (build_petsc.sh가 만듦). 환경은 ${OLD_VER}와 같고 실행 파일만 다르다.
SVMP_VERSION=${OLD_VER}
source "$ENV_OLD"
SVMP_VERSION=${NEW_VER}
export SVMP_HOME="$NEW_BUILD/svMultiPhysics-build"
EOF
echo "$ENV_NEW:"; cat "$ENV_NEW"
step "완료. 위 --version의 configuration이 petsc인지 확인한다"
