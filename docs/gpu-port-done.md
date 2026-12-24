# GPU 포팅: 끝난 일과 실측 기록

끝난 일을 적는다. 목적, 제약, 폐기한 시도, 열린 문제는 `docs/gpu-port-purpose.md`에 있다.

표기: **실측** = 이 저장소 코드로 실제로 실행해 본 것, **추정** = 계산이나 모델.
모든 실행은 GPU가 없는 x86-64 컨테이너에서 했다. **GPU에서 실행한 것은 없다.**

> **2026-12-24: 없어졌던 구현을 현재 `main`(`5977d9d`) 위에 다시 세우는 중이다.**
> 2026-11-22에 만든 것은 푸시 전에 작업 컨테이너가 교체되어 없어졌다. 대화 기록에서 꺼낸 소스를 `Code/Source/linear_solver/device/`로 옮기고,
> 없어진 `BackendImpl` 본체와 호스트 런타임을 다시 썼고, 결합 경계면 경로를 새 FSILS 구조에 맞춰 다시 설계했다.
> 시험 프로그램(`fsils_dev_test`)은 아직 다시 쓰지 않았다. 남은 것은 `docs/gpu-port-purpose.md` 4.0절에 있다.
> 6절의 2026-11-22 숫자는 없어진 빌드에서 잰 것이다.

## 1. 한눈에

- FSILS의 GMRES와 CG를 GPU에서 돌리는 "장치 솔버"가 `Code/Source/linear_solver/device/`에 있다.
- 기본값은 꺼짐이다. 환경변수 `SV_FSILS_DEVICE`로 켠다. 입력 XML은 바꾸지 않는다.
- 계산식과 솔버 로직은 CPU에서 실행해 FSILS와 비교했다. GPU에서만 실행되는 코드는 `fsils_dev_cuda.cu` 한 파일이다.
- 기준 커밋은 `5977d9d`다 (2026-11-22의 첫 구현은 `8acd5a9` 기준이었다).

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
fsils_dev_test.cpp                  MPI 시험 프로그램. 2026-12-24 현재 없다 (다시 써야 한다)
```

- **런타임이 제공하는 것**은 장치 메모리(할당, 해제, 복사, 0 채우기), 원소별 실행, 블록별 부분합, 대기뿐이다. 크기 계산, 핸들 검증, 실행 격자, 부분합을 더하는 순서는 `BackendImpl`에 있어서 CPU에서 실행된다.
- **호스트 런타임**은 메모리를 따로 잡고 주소가 아닌 핸들을 돌려준다. 호스트 코드가 장치 포인터를 읽으면 CPU에서도 바로 죽는다. 합산 순서는 FSILS 순서(`serial`)와 GPU 격자 순서(`grid`) 중 고른다.
- **솔버 계층**은 `gmres::gmres_v`와 `cgrad::cgrad_v`를 문장 단위로 옮겼다. 벡터 전체에 하는 연산만 백엔드 호출로 바뀌었고, Hessenberg 행렬, Givens 회전, 허용오차 판정, MPI 호출은 호스트에 그대로 있다.
- **공유 노드 값 교환**(`fsils_commuv`)은 장치가 보낼 값을 버퍼 하나에 모으고, 호스트가 기존과 같은 MPI 호출로 주고받은 뒤, 받은 값을 장치에서 더한다. GPU-aware MPI가 필요 없다.
- **결합 경계면**(RCR·저항 출구, `add_bc_mul`)은 면마다 목록 두 개로 편다. 모으기 목록은 면의 유량 미분 벡터(`flowrate_derivative_node_indices`, `scaled_flowrate_derivative`: 이 프로세스가 가진 노드만, 같은 노드가 여러 번 나올 수 있다)이고, 뿌리기 목록은 단위 압력 하중 벡터(`glob`, `scaled_unit_pressure_load`)다. 한 번의 실행으로 모든 면의 합을 구하고, 호스트가 FSILS와 같은 `MPI_Allreduce` 한 번으로 프로세스 합을 낸 뒤, 한 번의 실행으로 면 노드를 갱신한다. 계수(`res`)는 따로 넘겨 FSILS와 같은 순서 `(하중 × 계수) × 합`으로 곱한다. `face.nS`는 FSILS의 `compute_coupled_face_norms`를 같은 자리에서 불러 CPU 솔버와 같은 상태로 둔다.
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

스위치는 프로세스마다 자기 환경에서 읽는다. 첫 풀이 때 모든 프로세스의 값을 `MPI_Allreduce` 한 번으로 비교하고(`SV_FSILS_DEVICE_ID` 제외), 다르면 모든 프로세스가 어느 변수인지 적은 오류로 끝난다. 프로세스가 둘 이상이면 장치를 쓰지 않는 실행에서도 첫 풀이에 이 호출이 한 번 들어간다.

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

시험 프로그램(`fsils_dev_test`)은 2026-12-24 현재 없다. 다시 쓰면 이 자리에 빌드·실행 방법을 적는다.

실제 솔버 비교 (기준 실행 파일은 장치 솔버가 없는 소스로 빌드한 것):

```bash
python3 tests/fsils_dev/compare_runs.py <기준 svmultiphysics> <새 svmultiphysics> <실행 폴더>
```

저장소의 FSI 케이스 네 개(`fsi/pipe_3d`, `fsi/pipe_RCR_3d`, `fsi_ustruct/pipe_3d`, `fsi_ustruct/pipe_RCR_3d`)를 프로세스 1, 2, 4개로, 설정 여섯 가지(기준, 끔, 호스트 백엔드의 직교화 2 × 합산 순서 2)로 실행해 재시작 파일과 수렴 이력을 기준과 비교한다. 메시는 Git LFS에 있다(`git lfs pull`).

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

이때 끝내지 못한 것(프로세스 간 스위치 비교, 독립 검토, 솔버 계층 결함 주입, `tube` 케이스의 4프로세스 비교)은 구현과 함께 없어졌고, 2026-12-24에 다시 세우면서 다시 한다. `tube` 합성 케이스는 다시 만들지 않고 저장소의 FSI 케이스 4개로 비교한다.

### 2026-12-24 (새 컨테이너, x86-64, 4코어, GPU 없음, 기준 커밋 `5977d9d`)

복구:

- 컨테이너가 교체되어 2026-11-22의 커밋 두 개(푸시 전), 커밋하지 않은 연결부 수정, 임시 폴더가 없어진 것을 확인했다.
- 대화 기록에서 소스 5개 전체, 백엔드 헤더 앞 420줄, 빌드·연결 패치, 보조 스크립트 4개, 보고서 일부를 꺼냈다. 전체를 꺼낸 소스 5개는 바이트 수가 2026-11-22의 기록과 같다 (실측). 커밋 `29dc159`.

다시 세운 것:

- 복구한 소스를 `Code/Source/linear_solver/device/`로 옮겼다. 다시 쓴 것은 `fsils_dev_backend.h`의 421번째 줄부터(목록 검사 두 개와 `BackendImpl`)와 `fsils_dev_host.cpp` 전체다. 결합 경계면은 인터페이스(`matrix_set_faces`, `bc_gather`, `bc_scatter`), 커널(`BcGather`, `BcScatter`), 솔버 계층(`FaceLists`, `flatten_faces`, `System::set_faces`, `System::add_bc`)을 새 FSILS 구조에 맞춰 다시 적었다. 나머지 솔버 계층과 `fsils_dev_cuda.cu`는 2026-11-22의 내용이다.
- 새로 넣은 것: 첫 풀이 때 프로세스 간 스위치 비교(`agree`), 종료 때 정적 소멸을 타지 않는 전역 상태.
- 연결부와 CMake는 기록된 패치를 적용했다. 시험 프로그램 타깃은 뺐다(파일이 아직 없다).

빌드와 실행 (모두 실측, Ubuntu 24.04, g++ 13.3, Open MPI 4.1.6, VTK 9.1):

- CPU 전용 빌드(`-DCMAKE_BUILD_TYPE=Release`)가 컴파일·링크됐다. `fsils_dev_host.cpp`는 따로 `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`으로 컴파일해 경고가 없었다.
- 기준 실행 파일은 `5977d9d`를 그대로 빌드한 것이다. `tests/fsils_dev/compare_runs.py`로 케이스 4개 × 프로세스 1, 2, 4개 × 설정 6가지 = 72회 실행했고 모두 종료 코드 0이었다. 케이스는 시간 스텝 5개, FSI는 GMRES(Krylov 차원 50), 메시는 CG다. RCR 케이스 두 개는 결합 경계면이 있다.

| 설정 | 결과 (12회 각각: 케이스 4 × 프로세스 1, 2, 4) |
|---|---|
| 끔 (`SV_FSILS_DEVICE` 없음) | 12회 모두 재시작 파일의 모든 필드와 수렴 이력이 기준과 같다 |
| `host` + `mgs` + `serial` | 12회 모두 재시작 파일의 모든 필드와 수렴 이력이 기준과 같다. 풀이 58~62회가 전부 장치 경로로 갔다 (CPU 0회) |
| `host` + `cgs2` + `serial` | 필드 최대 차이 5.5e-14 ~ 7.3e-13 (최대값 대비). 선형 반복 합계 차이: FSI 최대 4회(약 2,100~4,200회 중), 메시 최대 2회(약 1,300회 중) |
| `host` + `mgs` + `grid` | 필드 최대 차이 5.5e-14 ~ 6.8e-13. 반복 합계 차이: FSI 최대 3회, 메시 최대 2회 |
| `host` + `cgs2` + `grid` | 필드 최대 차이 7.2e-14 ~ 6.1e-13. 반복 합계 차이: FSI 최대 4회, 메시 최대 2회 |

- 비교에서 뺀 것은 재시작 파일의 시간 필드뿐이다(프로세스당 1개, 값으로 찾는다). 반복 한계에 닿은 행은 없었다.
- 이 컨테이너의 VTK 9.1은 `AppendedData` 형식의 메시를 읽지 못해(시스템 expat 2.6과 맞지 않는다. 기준 실행 파일도 같은 오류로 끝났다), 케이스의 `.vtu`/`.vtp`를 값은 그대로 두고 인라인 형식으로 다시 써서 썼다. 기준과 새 실행 파일이 같은 메시를 읽었다. 다시 쓰는 스크립트는 `tests/fsils_dev/reencode_cases.py`다(pip의 `vtk`가 필요하다. 다시 쓴 파일을 읽어 값이 비트까지 같은지 확인하고 끝낸다).

저장소의 회귀 시험 (실측, `tests/test_fsi.py`, `tests/test_fsi_ustruct.py`의 `pipe_3d`, `pipe_RCR_3d`, 프로세스 1, 3, 4개 = 12개. 저장된 기준 결과 `result_005.vtu`와 필드별 허용 오차로 비교한다):

| 실행 파일과 설정 | 결과 |
|---|---|
| 원래 `main`(5977d9d) | 12 passed |
| 새 실행 파일, 끔 | 12 passed |
| 새 실행 파일, `host` + `mgs` + `serial` | 12 passed |
| 새 실행 파일, `host` + `cgs2` + `grid` | 12 passed |

- 장치 경로가 실제로 쓰였는지는 출력으로 확인했다(프로세스 1, 3, 4개 모두 `58 solve(s) on the device (29 GMRES, 29 CG), 0 left to the CPU solver`).
- 이 컨테이너의 meshio 5.3.5가 저장된 기준 결과(base64 `AppendedData`)를 읽지 못해(`Incorrect padding`), 위 스크립트로 기준 결과도 값은 그대로 두고 솔버가 쓰는 형식으로 다시 쓴 사본에서 돌렸다. 저장소의 `tests/cases`는 건드리지 않았다. PETSc·Trilinos 시험은 이 빌드에 없어 뺐다.

Krylov 차원을 바꾼 실행 (실측. `fsi/pipe_RCR_3d`, `fsi_ustruct/pipe_RCR_3d`의 `Krylov_space_dimension`을 50에서 150과 5로 바꾼 사본, 프로세스 1, 4개, 기준·끔·`host`+`mgs`+`serial`·`host`+`cgs2`+`grid` = 32회, 모두 종료 코드 0):

- 끔과 `host`+`mgs`+`serial`은 8회씩 모두 기준과 같다(재시작 파일의 모든 필드, 이력 58행).
- `host`+`cgs2`+`grid`는 필드 최대 차이 5.7e-14 ~ 4.1e-13, 선형 반복 합계 차이는 FSI 최대 6회(5,312회 중), 메시 최대 5회(1,283회 중).
- 차원 150에서는 한 풀이가 181회(1프로세스), 194회(4프로세스)까지 갔으므로 Krylov 벡터 150개를 다 채우고 재시작도 했다. 차원 5에서는 한 풀이가 534회까지 갔다(재시작 100번 이상).

CUDA 빌드 (실측. GPU가 없으므로 컴파일·링크까지다):

- `-DSV_USE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DCMAKE_CUDA_ARCHITECTURES=90`으로 전체가 컴파일·링크됐다 (nvcc 12.0.140. 이 nvcc는 g++ 13을 받지 않는다). `fsils_dev_cuda.cu`는 2026-11-22의 파일 그대로다.
- 목적 파일에 커널 14개가 들어 있다: `for_kernel` 11개(`SpmvBsr3`, `SpmvBsr4`, `Axpy`, `Scal`, `Div`, `Copy`, `SubRev`, `Maxpy`, `HaloPack`, `HaloUnpackAdd`, `BcScatter`), `reduce_kernel` 3개(`Dot`, `Mdot`, `BcGather`).
- 장치 코드(sm_90)를 역어셈블해서 세면 FMA 명령(`DFMA`)은 `Div`에만 20개 있고(나눗셈 전개) 나머지 13개 커널에는 없다. `--fmad=false`가 적용된 것이다.
- 이 실행 파일을 호스트 백엔드로 돌린 결과: 케이스 4개 × 프로세스 1, 2, 4개 × 설정 4가지(기준, 끔, `host`+`mgs`+`serial`, `host`+`cgs2`+`grid`) = 48회 모두 종료 코드 0. 끔과 `host`+`mgs`+`serial`은 12회씩 모두 기준과 같고, `host`+`cgs2`+`grid`는 필드 최대 차이 7.2e-14 ~ 6.1e-13.
- 이 실행 파일에 `SV_FSILS_DEVICE=cuda`를 주면(GPU 없음, 프로세스 2개) 종료 코드 1, 메시지 `[fsils_dev] rank 0 of 2 on vm: [fsils_dev cuda] no CUDA device can be used (local rank 0 of 2): cudaGetDeviceCount(&ndev) failed at fsils_dev_cuda.cu:94: cudaErrorNoDevice, ...`. 실행 파일은 CUDA 공유 라이브러리에 의존하지 않는다(`ldd`에 없음. 정적 런타임).

잘못된 설정 (실측, 실제 솔버, 프로세스 2개, `fsi/pipe_RCR_3d` 1스텝). 11가지 모두 종료 코드 1이고 멈춰 있지 않았으며, 메시지에 프로세스 번호가 있다:

- 모르는 값: `SV_FSILS_DEVICE=gpu`, `_ORTH=qr`, `_REDUCE=tree`, `_SYNC=yes`.
- 들어줄 수 없는 조합: CUDA 없이 빌드한 실행 파일에 `cuda`, 호스트 백엔드에 `SV_FSILS_DEVICE_ID`, `cuda`에 `serial`, GPU 없는 기계에서 `cuda`.
- 프로세스마다 다른 스위치(`mpirun -np 1 -x ... : -np 1 ...`): 한쪽만 `host`인 경우, 한쪽만 `mgs`인 경우는 두 프로세스 모두 `SV_FSILS_DEVICE... is not the same on every process`로 끝났다. 한쪽 값이 틀린 경우는 그 프로세스가 자기 오류를, 다른 프로세스가 `another process could not read its SV_FSILS_DEVICE switches`를 냈다.

- 실행된 적이 없는 것: CUDA 커널과 CUDA 런타임 호출(GPU 필요), 시험 프로그램이 맡을 경로(거부 검사, CPU 전환, 노드 없는 프로세스, 큰 크기).
