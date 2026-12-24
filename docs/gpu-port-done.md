# GPU 포팅: 끝난 일과 실측 기록

끝난 일을 적는다. 목적, 제약, 폐기한 시도, 열린 문제는 `docs/gpu-port-purpose.md`에 있다.

표기: **실측** = 이 저장소 코드로 실제로 실행해 본 것, **추정** = 계산이나 모델.
모든 실행은 GPU가 없는 x86-64 컨테이너에서 했다. **GPU에서 실행한 것은 없다.**

> **2026-12-24 현재 이 문서가 설명하는 구현은 저장소에 없다.**
> 2026-11-22에 만들어 CPU에서 검증했지만 푸시하기 전에 작업 컨테이너가 교체되어 없어졌다.
> 대화 기록에서 꺼낸 일부가 `docs/gpu-port-recovered/`에 있고 빌드에 연결되어 있지 않다.
> 1~5절은 그날 만든 구조의 기록이며 다시 세울 때의 목표다. 6절의 숫자는 없어진 빌드에서 잰 것이다.

## 1. 한눈에 (2026-11-22에 만든 것)

- FSILS의 GMRES와 CG를 GPU에서 돌리는 "장치 솔버"를 `Code/Source/linear_solver/device/`에 두었다.
- 기본값은 꺼짐이다. 환경변수 `SV_FSILS_DEVICE`로 켠다. 입력 XML은 바꾸지 않는다.
- 계산식과 솔버 로직은 CPU에서 실행해 FSILS와 비교했다. GPU에서만 실행되는 코드는 `fsils_dev_cuda.cu` 한 파일이고, 이 파일은 컴파일만 확인했다.
- 기준 커밋은 `8acd5a9`였다. 그 뒤 포크 `main`이 `5977d9d`로 가면서 FSILS의 결합 경계면 자료구조가 바뀌었다. 아래 2절의 "결합 경계면" 항목은 옛 구조의 설명이다.

## 2. 구조

```
fsils_solve (solve.cpp)             전처리(호스트) 뒤에 fsils_dev::solve()를 먼저 부른다
   └─ fsils_dev_solver.{h,cpp}      솔버 계층: GMRES, CG, 공유 노드 값 교환, 결합 경계면, MPI 합산,
        │                           장치 복사본 캐시, 환경변수. 호스트 컴파일러로 컴파일
        └─ fsils_dev.h              장치 인터페이스(추상 클래스 Backend). CUDA·MPI·솔버 헤더 없음
             └─ fsils_dev_backend.h BackendImpl<RT>: 두 런타임이 함께 쓰는 로직 전부
                  ├─ fsils_dev_host.cpp   HostRuntime: GPU를 흉내 내는 CPU 런타임
                  └─ fsils_dev_cuda.cu    CudaRuntime: 실제 GPU (SV_USE_CUDA=ON일 때만)
fsils_dev_kernels.h                 루프 본문(함수 객체). 두 런타임이 같은 본문을 실행한다
fsils_dev_test.cpp                  MPI 시험 프로그램 (타깃 fsils_dev_test, 기본 빌드에 없음)
```

- **런타임이 제공하는 것**은 장치 메모리(할당, 해제, 복사, 0 채우기), 원소별 실행, 블록별 부분합, 대기뿐이다. 크기 계산, 핸들 검증, 실행 격자, 부분합을 더하는 순서는 `BackendImpl`에 있어서 CPU에서 실행된다.
- **호스트 런타임**은 메모리를 따로 잡고 주소가 아닌 핸들을 돌려준다. 호스트 코드가 장치 포인터를 읽으면 CPU에서도 바로 죽는다. 합산 순서는 FSILS 순서(`serial`)와 GPU 격자 순서(`grid`) 중 고른다.
- **솔버 계층**은 `gmres::gmres_v`와 `cgrad::cgrad_v`를 문장 단위로 옮겼다. 벡터 전체에 하는 연산만 백엔드 호출로 바뀌었고, Hessenberg 행렬, Givens 회전, 허용오차 판정, MPI 호출은 호스트에 그대로 있다.
- **공유 노드 값 교환**(`fsils_commuv`)은 장치가 보낼 값을 버퍼 하나에 모으고, 호스트가 기존과 같은 MPI 호출로 주고받은 뒤, 받은 값을 장치에서 더한다. GPU-aware MPI가 필요 없다.
- **결합 경계면**(RCR·저항 출구, `add_bc_mul`)은 면마다 두 구간으로 펴서 한 번의 실행으로 모든 면의 합을 구한다. 공유 면의 MPI 합산은 FSILS와 같은 횟수, 같은 순서로 한다. (옛 구조 `valM`, `cap_valM`, `cap_glob` 기준. `5977d9d`의 FSILS에는 맞지 않는다.)
- **GMRES 직교화**는 두 가지다. `mgs`는 FSILS와 같은 순서(수정 Gram-Schmidt)이고, `cgs2`(기본)는 고전 Gram-Schmidt를 두 번 적용해 Krylov 벡터당 실행 횟수가 차원과 무관하게 일정하다.
- **장치 복사본**: 행렬 구조와 교환 목록은 lhs마다 한 번 보내고, 행렬 값과 결합 경계면 값은 풀이마다 보낸다. `fsils_lhs_create`와 `fsils_lhs_free`가 복사본을 버리게 한다.
- **적용 범위**: GMRES와 CG, 노드당 미지수 3 또는 4. 그 밖(NS, BICGS, 미지수 1·2, 한 노드가 결합 경계면 두 개에 속하는 경우)은 CPU 솔버가 풀고, 프로세스 0이 이유를 한 번 출력한다.

## 3. 환경변수

| 변수 | 값 | 뜻 |
|---|---|---|
| `SV_FSILS_DEVICE` | `off`(기본), `host`, `cuda` | `host`는 CPU 대역 백엔드, `cuda`는 GPU |
| `SV_FSILS_DEVICE_ORTH` | `cgs2`(기본), `mgs` | GMRES 직교화 |
| `SV_FSILS_DEVICE_REDUCE` | `serial`, `grid` | 호스트 백엔드의 합산 순서. `host`의 기본은 `serial`, `cuda`는 `grid`만 가능 |
| `SV_FSILS_DEVICE_SYNC` | `1` | 실행마다 장치를 기다린다. 커널 오류가 난 자리에서 보고된다 |
| `SV_FSILS_DEVICE_ID` | 정수 | 모든 프로세스가 쓸 CUDA 장치. 없으면 노드 안 순번으로 나눠 쓴다 |
| `SV_FSILS_DEVICE_PROFILE` | `1` | 종료 때 연산 종류별 호출 수와 시간을 출력한다 (SYNC 포함) |

모르는 값, 들어줄 수 없는 조합(CUDA 없이 빌드했는데 `cuda`, `cuda`인데 `serial` 등)은 오류로 끝난다.

로그에 나오는 줄:

- 첫 장치 풀이 때: `[fsils_dev] GMRES and CG of FSILS run on a device. Process 0 of N: ...`
- 종료 때: `[fsils_dev] N solve(s) on the device (N GMRES, N CG), N left to the CPU solver; ...`
- CPU로 넘긴 풀이: `[fsils_dev] not on the device: <이유>. Such solves use the CPU solver of FSILS (said once).`

## 4. 빌드

CPU 전용(기존과 같음):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
make -C build -j4
```

CUDA 백엔드 포함:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSV_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
```

```bash
make -C build-cuda -j4
```

- `CMAKE_CUDA_COMPILER`, `CMAKE_CUDA_HOST_COMPILER`, `CMAKE_CUDA_ARCHITECTURES`, `CMAKE_CUDA_FLAGS`는 지정하면 안쪽 프로젝트로 전달된다. 이 컨테이너의 nvcc 12.0은 g++ 13을 받지 않아 `-DCMAKE_CUDA_HOST_COMPILER=g++-12`가 필요했다.
- `.cu`는 `--fmad=false`, 장치 쪽 호스트 소스는 `-ffp-contract=off`로 컴파일한다. 곱셈과 덧셈을 FMA로 합치지 않게 해서, CPU의 격자 순서 합산과 GPU 결과를 비트 단위로 비교하려는 것이다.

시험 프로그램:

```bash
cmake --build build/svMultiPhysics-build --target fsils_dev_test
```

```bash
mpirun -np 4 build/svMultiPhysics-build/bin/fsils_dev_test
```

옵션: `--backend host|cuda`, `--only backend|solver`, `--verbose`, `--fail-rank R`(지정한 프로세스에 장치 오류를 일부러 일으켜 종료 과정을 본다).

## 5. 실행 예

```bash
SV_FSILS_DEVICE=cuda mpirun -np 4 build-cuda/svMultiPhysics-build/bin/svmultiphysics solver.xml
```

Open MPI로 여러 노드에 띄울 때는 환경변수가 모든 프로세스에 전달되어야 한다(`mpirun -x SV_FSILS_DEVICE ...`).

## 6. 실측 기록

### 2026-11-22 (x86-64 컨테이너, 4코어, GPU 없음, 기준 커밋 `8acd5a9`)

도구: g++ 13.3, Open MPI, CMake 3.28, nvcc 12.0.140(호스트 컴파일러 g++-12). 이 빌드와 실행 결과 파일은 남아 있지 않다. 아래는 그날 본 숫자의 기록이다.

시험 프로그램 `fsils_dev_test` (호스트 백엔드):

| MPI 프로세스 | 검사 | 실패 | 실행 못 함 |
|---|---|---|---|
| 1 | 3,215 | 0 | 0 |
| 2 | 7,841 | 0 | 0 |
| 4 | 11,213 | 0 | 0 |

CUDA 빌드 (`-DSV_USE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DCMAKE_CUDA_ARCHITECTURES=90`):

- `fsils_dev_cuda.cu`가 nvcc로 컴파일되고 솔버 실행 파일과 시험 프로그램이 링크됐다.
- 그 빌드의 시험 프로그램을 호스트 백엔드로 2프로세스에서 실행: 검사 7,841개, 실패 0.
- GPU가 없어 CUDA 백엔드 자체는 실행하지 못했다.

실제 솔버, 원본 소스로 만든 기준 빌드와 비교 (재시작 파일은 시간 필드를 빼고 8바이트 단위로 비교):

| 케이스 | 프로세스 | 설정 | 결과 |
|---|---|---|---|
| `small` (ALE-FSI + RCR, 노드 7,696개, 3스텝) | 1, 2, 4 | 꺼짐 | 기준과 같음 |
| | 1, 2, 4 | `host`, `mgs`, `serial` | 기준과 비트 단위로 같음 |
| | 1, 2, 4 | `host`에 `cgs2`+`serial`, `mgs`+`grid`, `cgs2`+`grid` | 선형 반복 합계 같음(FSI 2,067, 메시 830), 이력 24행, 최대 상대 차이 1.1e-14 ~ 1.8e-14 |
| `tube` (ustruct FSI + RCR + Robin, 벽 영역 2개) | 1, 2 | 꺼짐 | 기준과 같음 |
| | 1, 2 | `host`, `mgs`, `serial` | 기준과 비트 단위로 같음 |
| | 1, 2 | 나머지 세 설정 | 선형 반복 합계 같음(FSI 5,463, 메시 849), 최대 상대 차이 3.2e-14 ~ 3.7e-14 |
| | 4 | 전부 | 실행은 끝났지만 비교 결과를 읽지 못했다 |

- 장치 설정의 `small` 실행은 모두 장치 풀이 24회(GMRES 12, CG 12), CPU 솔버로 넘긴 풀이 0회를 보고했다.
- 잘못된 설정으로 한 실행 8번은 전부 종료 코드 1, 이력 0행, 프로세스 번호가 든 오류 메시지로 끝났다. 설정은 6가지다: CUDA 없이 빌드했는데 `cuda`(1, 2프로세스), CUDA 빌드인데 GPU 없음(1, 2프로세스), 모르는 값 `SV_FSILS_DEVICE=gpu`, `host`에 `SV_FSILS_DEVICE_ID`, `cuda`에 `serial`, 모르는 직교화 이름.

장치 계층을 쓴 쪽이 보고했고 다시 실행해 확인하지는 않은 것:

- 장치 계층에 일부러 넣은 결함 55개를 시험 프로그램이 모두 잡았다.
- 백엔드, 커널, 호스트 런타임의 줄 커버리지 100 %. ASan, UBSan 경고 없음. g++ 13, g++-12, clang 18에서 `-Wall -Wextra -Werror`. nvcc `-Werror all-warnings`.
- 호스트 백엔드를 AArch64로 교차 컴파일해 qemu로 실행하면 `-ffp-contract=off`에서 x86-64와 같은 값이 나왔다.
- 장치 메모리 (추정): 대상 문제 전체를 한 프로세스에 두면 행렬 9.74 GiB, 벡터 24.95 GiB(벡터 253 + 4개). 192개 프로세스 중 하나는 행렬 58.7 MiB, 벡터 149.7 MiB.

끝내지 못한 것은 `docs/gpu-port-purpose.md` 4.1절에 있다.

### 2026-12-24 (새 컨테이너, 기준 커밋 `5977d9d`)

- 컨테이너가 교체되어 2026-11-22의 커밋 두 개(푸시 전), 커밋하지 않은 연결부 수정, 임시 폴더가 없어진 것을 확인했다.
- 대화 기록에서 소스 5개 전체, 백엔드 헤더 앞 420줄, 빌드·연결 패치, 보조 스크립트 4개, 보고서 일부를 꺼내 `docs/gpu-port-recovered/`에 두었다. 전체를 꺼낸 소스 5개는 바이트 수가 2026-11-22의 기록과 같다 (실측).
- 패치는 `git apply --check --ignore-whitespace`로 `8acd5a9`와 `5977d9d` 양쪽에서 통과했다 (실측). 적용해서 빌드해 보지는 않았다.
- 이 컨테이너에는 MPI와 nvcc가 없다. **이날은 아무것도 빌드하거나 실행하지 않았다.**
