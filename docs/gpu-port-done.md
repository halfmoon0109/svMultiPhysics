# GPU 포팅: 끝난 일과 실측 기록

끝난 일을 적는다. 목적, 제약, 폐기한 시도, 열린 문제는 `docs/gpu-port-purpose.md`에 있다.

표기: **실측** = 이 저장소 코드로 실제로 실행해 본 것, **추정** = 계산이나 모델, **에이전트 보고** = 시험이나 검토를 맡은 보조 에이전트가 실행했다고 보고했고 내가 같은 것을 다시 실행하지는 않은 것.
모든 실행은 GPU가 없는 x86-64 컨테이너에서 했다. **GPU에서 실행한 것은 없다.**

## 1. 한눈에

- FSILS의 GMRES와 CG를 GPU에서 돌리는 "장치 솔버"가 `Code/Source/linear_solver/device/`에 있다. 기준 커밋은 `5977d9d`다.
- 기본값은 꺼짐이다. 환경변수 `SV_FSILS_DEVICE`로 켠다. 입력 XML은 바꾸지 않는다.
- 계산식과 솔버 로직은 CPU에서 실행해 FSILS와 비교했다. GPU에서만 실행되는 코드는 `fsils_dev_cuda.cu` 한 파일(약 200줄)이고, 이 파일은 컴파일·링크만 했다.
- 시험 프로그램 `fsils_dev_test`(1부 백엔드, 2부 솔버 계층), 결함 주입 스크립트 두 개, 실제 솔버 비교 스크립트가 있다.
- 독립 검토를 받았고(관점 넷, 지적마다 반증 시도) 확인된 지적은 모두 고쳤다(6.6절).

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

fsils_dev_test.{h,cpp}              MPI 시험 프로그램의 뼈대(검사 집계, 옵션)
fsils_dev_test_backend.cpp          1부: Backend의 연산 하나하나 (약 5,100줄)
fsils_dev_test_solver.cpp           2부: 솔버 계층과 FSILS 연결부 (약 3,900줄)
tests/fsils_dev/
   mutate_device_layer.py           장치 계층에 결함을 하나씩 넣고 1부가 잡는지 본다 (257개)
   mutate_solver.py                 솔버 계층과 연결부에 결함을 하나씩 넣고 2부가 잡는지 본다 (227개)
   compare_runs.py                  실제 솔버를 기준 실행 파일과 비교한다
   reencode_cases.py                이 컨테이너의 VTK가 못 읽는 메시 형식을 값 그대로 다시 쓴다
```

- **런타임이 제공하는 것**은 장치 메모리(할당, 해제, 복사, 0 채우기), 원소별 실행, 블록별 부분합, 대기뿐이다. 크기 계산, 핸들 검증, 실행 격자, 부분합을 더하는 순서는 `BackendImpl`에 있어서 CPU에서 실행된다.
- **호스트 런타임**은 메모리를 따로 잡고 주소가 아닌 핸들을 돌려준다. 호스트 코드가 장치 포인터를 읽으면 CPU에서도 바로 죽는다. 핸들은 프로세스 전체에서 한 번만 나가므로 한 백엔드가 만든 벡터를 다른 백엔드가 받지 않는다. 합산 순서는 FSILS 순서(`serial`)와 GPU 격자 순서(`grid`) 중 고른다.
- **솔버 계층**은 `gmres::gmres_v`와 `cgrad::cgrad_v`를 문장 단위로 옮겼다. 벡터 전체에 하는 연산만 백엔드 호출로 바뀌었고, Hessenberg 행렬, Givens 회전, 허용오차 판정, MPI 호출은 호스트에 그대로 있다.
- **공유 노드 값 교환**(`fsils_commuv`)은 장치가 보낼 값을 버퍼 하나에 모으고, 호스트가 기존과 같은 MPI 호출로 주고받은 뒤, 받은 값을 장치에서 더한다. GPU-aware MPI가 필요 없다.
- **결합 경계면**(RCR·저항 출구, `add_bc_mul`)은 면마다 목록 두 개로 편다. 모으기 목록은 면의 유량 미분 벡터(`flowrate_derivative_node_indices`, `scaled_flowrate_derivative`: 이 프로세스가 가진 노드만, 같은 노드가 여러 번 나올 수 있다)이고, 뿌리기 목록은 단위 압력 하중 벡터(`glob`, `scaled_unit_pressure_load`)다. 한 번의 실행으로 모든 면의 합을 구하고, 호스트가 FSILS와 같은 `MPI_Allreduce` 한 번으로 프로세스 합을 낸 뒤, 한 번의 실행으로 면 노드를 갱신한다. 계수(`res`)는 따로 넘겨 FSILS와 같은 순서 `(하중 × 계수) × 합`으로 곱한다. `face.nS`는 FSILS의 `compute_coupled_face_norms`를 같은 자리에서 불러 CPU 솔버와 같은 상태로 둔다.
- **GMRES 직교화**는 두 가지다. `mgs`는 FSILS와 같은 순서(수정 Gram-Schmidt)이고, `cgs2`(기본)는 고전 Gram-Schmidt를 두 번 적용해 Krylov 벡터당 실행 횟수가 차원과 무관하게 일정하다.
- **장치 복사본**: 행렬 구조와 교환 목록은 lhs마다 한 번 보내고, 행렬 값과 결합 경계면 값은 풀이마다 보낸다. `fsils_lhs_create`와 `fsils_lhs_free`가 복사본을 버리게 한다.
- **적용 범위**: GMRES와 CG, 노드당 미지수 3 또는 4. 그 밖은 CPU 솔버가 풀고 프로세스 0이 이유를 한 번 출력한다: NS와 BICGS 솔버, 미지수가 3이나 4가 아닌 경우, Krylov 차원이 1보다 작은 GMRES, 장치에 올릴 수 없는 결합 경계면(한 노드를 두 면이 갱신, 면마다 성분 수가 다름, 성분이 없는 면, 배열 크기가 FSILS가 만드는 것과 다름). 면 문제는 모든 프로세스가 `MPI_Allreduce(MAX)` 한 번으로 같은 결정을 내린다.
- **오류**: 장치 계층의 오류문은 `[fsils_dev <백엔드>] <연산>: `으로 시작하고, 솔버 계층이 `[fsils_dev] rank R of N on <노드>: `를 앞에 붙여 stderr에 쓴 뒤 다시 던진다. 선형계 자체의 오류(0 노름)는 CPU 솔버와 같은 글로 던진다.

## 3. 환경변수

| 변수 | 값 | 뜻 |
|---|---|---|
| `SV_FSILS_DEVICE` | `off`(기본), `host`, `cuda` | `host`는 CPU 대역 백엔드, `cuda`는 GPU |
| `SV_FSILS_DEVICE_ORTH` | `cgs2`(기본), `mgs` | GMRES 직교화 |
| `SV_FSILS_DEVICE_REDUCE` | `serial`, `grid` | 호스트 백엔드의 합산 순서. `host`의 기본은 `serial`, `cuda`는 `grid`만 가능 |
| `SV_FSILS_DEVICE_SYNC` | `1` | 실행마다 장치를 기다린다. 커널 오류가 난 자리에서 보고된다 |
| `SV_FSILS_DEVICE_ID` | 정수 | 이 프로세스가 쓸 CUDA 장치(보통 모든 프로세스에 같은 값). 없으면 노드 안 순번으로 나눠 쓴다 |
| `SV_FSILS_DEVICE_PROFILE` | `1` | 종료 때 연산 종류별 호출 수와 시간을 출력한다 (SYNC 포함) |

모르는 값, 들어줄 수 없는 조합(CUDA 없이 빌드했는데 `cuda`, `cuda`인데 `serial` 등)은 오류로 끝난다.

스위치는 프로세스마다 자기 환경에서 읽는다. 첫 풀이 때 모든 프로세스의 값을 `MPI_Allreduce` 한 번으로 비교하고(`SV_FSILS_DEVICE_ID` 제외), 다르면 모든 프로세스가 어느 변수인지 적은 오류로 끝난다. 프로세스가 둘 이상이면 장치를 쓰지 않는 실행에서도 첫 풀이에 이 호출이 한 번 들어간다. `finalize()` 뒤의 풀이는 스위치를 다시 읽는다.

로그에 나오는 줄:

- 첫 장치 풀이 때: `[fsils_dev] GMRES and CG of FSILS run on a device. Process 0 of N: ...`
- 종료 때: `[fsils_dev] N solve(s) on the device (N GMRES, N CG), N left to the CPU solver; ...`
- CPU로 넘긴 풀이: `[fsils_dev] not on the device: <이유>. Such solves use the CPU solver of FSILS (said once).`

장치 경로가 FSILS와 다르게 하는 MPI 호출은 다섯 곳이다(시험 프로그램 2부가 호출 순서를 기록해 비교한다): 첫 풀이의 스위치 비교(`MPI_Allreduce`, `MPI_INT` 12개, `MPI_MIN`. 장치를 끈 실행에도 있다), 시작할 때 노드 안 순번을 얻는 `MPI_Comm_split_type`과 `MPI_Comm_free`, 결합 경계면이 있는 GMRES 풀이의 면 문제 합의(`MPI_Allreduce`, `MPI_INT` 1개, `MPI_MAX`), `cgs2`의 묶음 내적(벡터마다가 아니라 묶음마다 `MPI_Allreduce` 한 번), `SV_FSILS_DEVICE_PROFILE=1`일 때 종료 요약의 `MPI_Reduce`.

## 4. 빌드와 시험

CPU 전용(기존과 같음):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
make -C build -j4
```

CUDA 백엔드 포함. **`CMAKE_CUDA_ARCHITECTURES`가 필수다**(H100·GH200은 90, A100은 80). 주지 않으면 설정 단계에서 멈춘다. 환경변수 `CUDAARCHS`로 줘도 된다:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSV_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
```

```bash
make -C build-cuda -j4
```

- 지정이 없으면 nvcc는 가장 낮은 아키텍처(nvcc 12.0에서는 sm_52)용 코드만 만든다. 새 GPU는 그런 커널을 드라이버의 JIT 컴파일로만 돌리거나 아예 돌리지 못한다. 그래서 필수로 했다. 설정 로그에 `FSILS device solver: CUDA back end for the compute capabilities 90`이 나온다.
- `CMAKE_CUDA_COMPILER`, `CMAKE_CUDA_HOST_COMPILER`, `CMAKE_CUDA_ARCHITECTURES`, `CMAKE_CUDA_FLAGS`는 지정하면 안쪽 프로젝트로 전달된다. 이 컨테이너의 nvcc 12.0은 g++ 13을 받지 않아 `-DCMAKE_CUDA_HOST_COMPILER=g++-12`가 필요했다.
- `.cu`는 `--fmad=false`로, 장치 쪽 호스트 소스 5개(`fsils_dev_host.cpp`, `fsils_dev_solver.cpp`, 시험 프로그램 3개)는 곱셈과 덧셈을 FMA로 합치지 않는 옵션으로 컴파일한다. CPU의 격자 순서 합산과 GPU 결과를 비트 단위로 비교하려는 것이다. 옵션은 컴파일러마다 다르다: GCC·Clang은 `-ffp-contract=off`(실측), NVIDIA 컴파일러(`nvc++`)는 `-Mnofma`(실행해 보지 못했다), Intel은 저장소의 전역 설정이 이미 한다. 그 밖의 컴파일러에서는 설정 단계에 알림이 나온다.

시험 프로그램(기본 빌드에 들어가지 않는다):

```bash
cmake --build build/svMultiPhysics-build --target fsils_dev_test -j4
```

```bash
mpirun -np 4 build/svMultiPhysics-build/bin/fsils_dev_test
```

- 옵션: `--backend host|cuda`(기본 `host`), `--only backend|solver`, `--verbose`(검사마다 한 줄), `--fail-rank R`(그 프로세스에서 일부러 오류를 내 끝나는 모양을 본다).
- 출력: 실패한 검사마다 `FAIL [rank R] ...` 한 줄, 끝에 `N checks passed, N failed, N not run (...)`. 종료 코드는 실패가 없으면 0이다.
- 프로세스 3개 이상에서는 2부가 연산 비교는 모든 메시에서 하고 풀이는 짧은 목록만 돌린다(전체 목록은 1, 2프로세스에서).
- 2부는 MPI 함수 10개를 프로그램 안에서 다시 정의해 호출을 기록한다(PMPI). MPI-3의 `const` 서명과 프로파일링 인터페이스가 있는 MPI가 필요하다.

결함 주입(시험이 결함을 잡는지 재는 도구. 소스의 사본에만 쓴다):

```bash
python3 tests/fsils_dev/mutate_device_layer.py Code/Source/linear_solver/device <작업 폴더> --jobs 4
```

```bash
python3 tests/fsils_dev/mutate_solver.py Code/Source build/svMultiPhysics-build <작업 폴더>
```

- 첫 번째는 손으로 빌드해 1부를 프로세스 1개로 돌린다. 두 번째는 CUDA 없이 만든 CMake 빌드 트리(`fsils_dev_test` 타깃까지 빌드된 것, 소스와 같은 시점)를 읽어 2부를 1, 2, 4프로세스로 돌린다. 멈춘 실행은 출력이 일정 시간 없는 것으로 판정하므로 다른 작업이 CPU를 쓰지 않을 때 돌린다.
- 소스가 바뀌어 항목의 글이 더는 한 번만 나오지 않으면 `MUTATION DID NOT APPLY`로 알려 준다. `--list`(첫 번째), `--check`(두 번째)로 미리 볼 수 있다.

실제 솔버 비교(기준 실행 파일은 장치 솔버가 없는 소스로 빌드한 것):

```bash
python3 tests/fsils_dev/compare_runs.py <기준 svmultiphysics> <새 svmultiphysics> <실행 폴더>
```

저장소의 FSI 케이스 네 개(`fsi/pipe_3d`, `fsi/pipe_RCR_3d`, `fsi_ustruct/pipe_3d`, `fsi_ustruct/pipe_RCR_3d`)를 프로세스 1, 2, 4개로, 설정 여섯 가지(기준, 끔, 호스트 백엔드의 직교화 2 × 합산 순서 2)로 실행해 재시작 파일과 수렴 이력을 기준과 비교한다. 메시는 Git LFS에 있다(`git lfs pull`).

`tests/fsils_dev/reencode_cases.py`는 이 컨테이너에서만 필요했다. 시스템 VTK 9.1이 `AppendedData` 형식의 `.vtu`/`.vtp`를 읽지 못해, 케이스 사본의 파일을 값은 그대로 두고 인라인 형식으로 다시 쓴다(pip의 `vtk` 필요. 다시 쓴 파일을 읽어 값이 비트까지 같은지 확인하고 끝낸다).

## 5. 실행 예

```bash
SV_FSILS_DEVICE=cuda mpirun -np 4 build-cuda/svMultiPhysics-build/bin/svmultiphysics solver.xml
```

Open MPI로 여러 노드에 띄울 때는 환경변수가 모든 프로세스에 전달되어야 한다(`mpirun -x SV_FSILS_DEVICE ...`).

## 6. 실측 기록

### 6.1 2026-11-22 (x86-64 컨테이너, 4코어, GPU 없음, 기준 커밋 `8acd5a9`)

이날의 구현은 푸시 전에 작업 컨테이너가 교체되어 없어졌다. 빌드와 실행 결과 파일도 남아 있지 않다. 아래는 그날 본 숫자의 기록이고, 지금 코드의 숫자는 6.2절부터다.

도구: g++ 13.3, Open MPI, CMake 3.28, nvcc 12.0.140(호스트 컴파일러 g++-12).

- 시험 프로그램(호스트 백엔드): 프로세스 1, 2, 4개에서 검사 3,215 / 7,841 / 11,213개, 실패 0.
- CUDA 빌드가 컴파일·링크됐다. GPU가 없어 CUDA 백엔드는 실행하지 못했다.
- 실제 솔버를 기준 빌드와 비교: 합성 케이스 `small`(ALE-FSI + RCR, 노드 7,696개, 3스텝)과 `tube`(ustruct FSI + RCR + Robin)에서 끔과 `host`+`mgs`+`serial`은 기준과 비트 단위로 같았고, 나머지 세 설정은 선형 반복 합계가 같고 최대 상대 차이 1.1e-14 ~ 3.7e-14였다. `tube`의 4프로세스 비교는 결과를 읽지 못했다.
- 장치 메모리 (추정): 대상 문제 전체를 한 프로세스에 두면 행렬 9.74 GiB, 벡터 24.95 GiB(벡터 253 + 4개). 192개 프로세스 중 하나는 행렬 58.7 MiB, 벡터 149.7 MiB.
- 호스트 백엔드를 AArch64로 교차 컴파일해 qemu로 실행하면 `-ffp-contract=off`에서 x86-64와 같은 값이 나왔다(에이전트 보고).

### 6.2 2026-12-24 다시 세우기 (새 컨테이너, x86-64, 4코어, GPU 없음, 기준 커밋 `5977d9d`)

도구: Ubuntu 24.04, g++ 13.3, g++-12, clang 18, Open MPI 4.1.6, CMake 3.28.3, VTK 9.1, nvcc 12.0.140.

복구:

- 대화 기록에서 소스 5개 전체, 백엔드 헤더 앞 420줄, 빌드·연결 패치, 보조 스크립트 4개, 보고서 일부를 꺼냈다. 전체를 꺼낸 소스 5개는 바이트 수가 2026-11-22의 기록과 같다 (실측). 커밋 `29dc159`. 경위와 기준 커밋이 바뀌어 고친 것은 `docs/gpu-port-recovered/README.md`에 있다.

다시 세운 것:

- 복구한 소스를 `Code/Source/linear_solver/device/`로 옮겼다. 다시 쓴 것은 `fsils_dev_backend.h`의 목록 검사 두 개와 `BackendImpl`, `fsils_dev_host.cpp` 전체, 시험 프로그램 전체, 결함 주입 스크립트 두 개다. 결합 경계면은 인터페이스(`matrix_set_faces`, `bc_gather`, `bc_scatter`), 커널(`BcGather`, `BcScatter`), 솔버 계층(`FaceLists`, `flatten_faces`, `System::set_faces`, `System::add_bc`)을 새 FSILS 구조에 맞춰 다시 적었다.
- 새로 넣은 것: 첫 풀이 때 프로세스 간 스위치 비교(`agree`), 종료 때 정적 소멸을 타지 않는 전역 상태.

### 6.3 실제 솔버 비교 (실측, 2026-12-24, 수정 전 소스 `370542f`의 실행 파일. 제품 소스는 `6462752`까지 같다)

기준 실행 파일은 `5977d9d`를 그대로 빌드한 것이다. `tests/fsils_dev/compare_runs.py`로 케이스 4개 × 프로세스 1, 2, 4개 × 설정 6가지 = 72회 실행했고 모두 종료 코드 0이었다. 케이스는 시간 스텝 5개, FSI는 GMRES(Krylov 차원 50), 메시는 CG다. RCR 케이스 두 개는 결합 경계면이 있다.

| 설정 | 결과 (12회 각각: 케이스 4 × 프로세스 1, 2, 4) |
|---|---|
| 끔 (`SV_FSILS_DEVICE` 없음) | 12회 모두 재시작 파일의 모든 필드와 수렴 이력이 기준과 같다 |
| `host` + `mgs` + `serial` | 12회 모두 재시작 파일의 모든 필드와 수렴 이력이 기준과 같다. 풀이 58~62회가 전부 장치 경로로 갔다 (CPU 0회) |
| `host` + `cgs2` + `serial` | 필드 최대 차이 5.5e-14 ~ 7.3e-13 (최대값 대비). 선형 반복 합계 차이: FSI 최대 4회(약 2,100~4,200회 중), 메시 최대 2회(약 1,300회 중) |
| `host` + `mgs` + `grid` | 필드 최대 차이 5.5e-14 ~ 6.8e-13. 반복 합계 차이: FSI 최대 3회, 메시 최대 2회 |
| `host` + `cgs2` + `grid` | 필드 최대 차이 7.2e-14 ~ 6.1e-13. 반복 합계 차이: FSI 최대 4회, 메시 최대 2회 |

- 비교에서 뺀 것은 재시작 파일의 시간 필드뿐이다(프로세스당 1개, 값으로 찾는다). 반복 한계에 닿은 행은 없었다.
- 케이스의 메시는 `reencode_cases.py`로 다시 쓴 사본이다(4절). 기준과 새 실행 파일이 같은 메시를 읽었다.

저장소의 회귀 시험 중 FSI 12개(`tests/test_fsi.py`, `tests/test_fsi_ustruct.py`의 `pipe_3d`, `pipe_RCR_3d`, 프로세스 1, 3, 4개. 저장된 기준 결과 `result_005.vtu`와 필드별 허용 오차로 비교한다):

| 실행 파일과 설정 | 결과 |
|---|---|
| 원래 `main`(5977d9d) | 12 passed |
| 새 실행 파일, 끔 | 12 passed |
| 새 실행 파일, `host` + `mgs` + `serial` | 12 passed |
| 새 실행 파일, `host` + `cgs2` + `grid` | 12 passed |

- 장치 경로가 실제로 쓰였는지는 출력으로 확인했다(프로세스 1, 3, 4개 모두 `58 solve(s) on the device (29 GMRES, 29 CG), 0 left to the CPU solver`).
- 이 컨테이너의 meshio 5.3.5가 저장된 기준 결과(base64 `AppendedData`)를 읽지 못해(`Incorrect padding`), 기준 결과도 값은 그대로 두고 다시 쓴 사본에서 돌렸다. 저장소의 `tests/cases`는 건드리지 않았다. PETSc·Trilinos 시험은 이 빌드에 없어 뺐다.

Krylov 차원을 바꾼 실행(`fsi/pipe_RCR_3d`, `fsi_ustruct/pipe_RCR_3d`의 `Krylov_space_dimension`을 50에서 150과 5로 바꾼 사본, 프로세스 1, 4개, 기준·끔·`host`+`mgs`+`serial`·`host`+`cgs2`+`grid` = 32회, 모두 종료 코드 0):

- 끔과 `host`+`mgs`+`serial`은 8회씩 모두 기준과 같다(재시작 파일의 모든 필드, 이력 58행).
- `host`+`cgs2`+`grid`는 필드 최대 차이 5.7e-14 ~ 4.1e-13, 선형 반복 합계 차이는 FSI 최대 6회(5,312회 중), 메시 최대 5회(1,283회 중).
- 차원 150에서는 한 풀이가 181회(1프로세스), 194회(4프로세스)까지 갔으므로 Krylov 벡터 150개를 다 채우고 재시작도 했다. 차원 5에서는 한 풀이가 534회까지 갔다(재시작 100번 이상).

잘못된 설정(실제 솔버, 프로세스 2개, `fsi/pipe_RCR_3d` 1스텝). 11가지 모두 종료 코드 1이고 멈춰 있지 않았으며, 메시지에 프로세스 번호가 있다:

- 모르는 값: `SV_FSILS_DEVICE=gpu`, `_ORTH=qr`, `_REDUCE=tree`, `_SYNC=yes`.
- 들어줄 수 없는 조합: CUDA 없이 빌드한 실행 파일에 `cuda`, 호스트 백엔드에 `SV_FSILS_DEVICE_ID`, `cuda`에 `serial`, GPU 없는 기계에서 `cuda`.
- 프로세스마다 다른 스위치(`mpirun -np 1 -x ... : -np 1 ...`): 한쪽만 `host`인 경우, 한쪽만 `mgs`인 경우는 두 프로세스 모두 `SV_FSILS_DEVICE... is not the same on every process`로 끝났다. 한쪽 값이 틀린 경우는 그 프로세스가 자기 오류를, 다른 프로세스가 `another process could not read its SV_FSILS_DEVICE switches`를 냈다.

### 6.4 CUDA 빌드 (실측. GPU가 없으므로 컴파일·링크까지다)

- `-DSV_USE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DCMAKE_CUDA_ARCHITECTURES=90`으로 전체가 컴파일·링크됐다 (nvcc 12.0.140, 커밋 `f4f3925`).
- 아키텍처 검사: 최상위 프로젝트와 `Code/` 단독 모두, 지정이 없으면 설정이 오류로 멈추고, `-DCMAKE_CUDA_ARCHITECTURES=90`이나 환경변수 `CUDAARCHS=90`이면 통과한다(다섯 가지 설정 실행).
- 목적 파일에 커널 14개가 들어 있다: `for_kernel` 11개(`SpmvBsr3`, `SpmvBsr4`, `Axpy`, `Scal`, `Div`, `Copy`, `SubRev`, `Maxpy`, `HaloPack`, `HaloUnpackAdd`, `BcScatter`), `reduce_kernel` 3개(`Dot`, `Mdot`, `BcGather`) (수정 전 소스 `370542f`에서 셌다. 그 뒤 커널은 바뀌지 않았다).
- 장치 코드(sm_90)를 역어셈블해서 세면 FMA 명령(`DFMA`)은 `Div`에만 20개 있고(나눗셈 전개) 나머지 13개 커널에는 없다. `--fmad=false`가 적용된 것이다.
- CUDA 빌드의 실행 파일을 호스트 백엔드로 돌린 결과(수정 전 소스 `370542f`): 케이스 4개 × 프로세스 1, 2, 4개 × 설정 4가지 = 48회 모두 종료 코드 0. 끔과 `host`+`mgs`+`serial`은 12회씩 모두 기준과 같고, `host`+`cgs2`+`grid`는 필드 최대 차이 7.2e-14 ~ 6.1e-13.
- 이 실행 파일에 `SV_FSILS_DEVICE=cuda`를 주면(GPU 없음, 프로세스 2개) 종료 코드 1, 메시지 `[fsils_dev] rank 0 of 2 on vm: [fsils_dev cuda] no CUDA device can be used (local rank 0 of 2): cudaGetDeviceCount(&ndev) failed at fsils_dev_cuda.cu:...: cudaErrorNoDevice, ...`. 실행 파일은 CUDA 공유 라이브러리에 의존하지 않는다(`ldd`에 없음. 정적 런타임).
- CUDA 빌드의 시험 프로그램(커밋 `f4f3925`): 호스트 백엔드로 프로세스 1개 22,045개 통과·실패 0·실행 못 함 2, 프로세스 4개 63,259개 통과·실패 0·실행 못 함 1. `--backend cuda`는 GPU가 없어 백엔드를 만들지 못한다는 FAIL 두 줄과 종료 코드 1로 끝났다(멈추지 않았다).

### 6.5 시험 프로그램 (실측, 2026-12-24, 커밋 `f4f3925`, CPU 빌드, 호스트 백엔드)

| MPI 프로세스 | 통과 | 실패 | 실행 못 함 | 걸린 시간 |
|---|---|---|---|---|
| 1 | 22,070 | 0 | 1 | 10초 |
| 2 | 44,503 | 0 | 0 | 11초 |
| 3 | 47,515 | 0 | 0 | 12초 |
| 4 | 63,353 | 0 | 0 | 14초 |

- 실행 못 한 1개는 "프로세스마다 다른 스위치"로, 프로세스가 하나면 만들 수 없다. CUDA 빌드에서는 "CUDA 없이 빌드한 프로그램에 `cuda`"가 하나 더 빠진다.
- 1부는 프로세스당 11,823개다. `Backend`의 연산마다 시험 안에 따로 적은 루프와 비교한다(미지수 3과 4, 합산 순서 두 가지, 스레드 역순). 비트 단위 비교가 대부분이다. 그 밖에 거부되어야 하는 요청(겹치는 벡터, 길이가 다른 벡터, 벡터 경계에 맞지 않는 핸들, 다른 백엔드의 행렬과 벡터, 틀린 목록), 실패하는 런타임 위에서의 상태(할당·복사·해제가 k번째에 실패), 기록 런타임으로 본 호출 수와 2^31을 넘는 크기, 호스트 코드가 장치 핸들을 읽으면 운영체제가 막는지, `shutdown` 전후의 동작을 본다.
- 2부는 프로세스 1, 2, 3, 4개에서 10,247 / 20,857 / 12,046 / 16,061개다. 사면체 메시를 프로세스에 나누는 배치 6가지(한 프로세스, 판 모양, 네 조각이 한 선에서 만남, 한 층이 마지막 또는 첫 프로세스에, 떨어진 덩어리)에서 연산(`mul`, `commu`, `add_bc`, `dot`, `norm`)과 전체 풀이(GMRES, CG, 재시작, 반복 한도, 연속 풀이)를 FSILS 루틴과 비교한다. `host`+`mgs`+`serial`은 비트 단위로, 나머지는 허용 오차로 본다(비트를 기대하지 않는 곳의 최대 상대 차이 3.7e-15, 허용 1e-9). MPI 호출 순서 비교, 장치 복사본 캐시, CPU로 넘기는 경우 전부, `fsils_solve`를 통한 호출과 환경변수, 출력되는 줄, 장치 사본을 해제하지 못할 때의 메시지도 본다.
- `--fail-rank 0`과 `1`(프로세스 2개)은 종료 코드 3으로 멈추지 않고 끝났고, 오류 줄에 그 프로세스의 번호가 있다.

### 6.6 시험과 검토가 찾아 고친 것

독립 검토(2026-12-24, 커밋 `6462752` 대상): 관점 넷(FSILS와의 동등성·크릴로프, MPI·캐시·연결부, 백엔드 메모리 안전, CUDA 파일과 빌드)을 각각 한 에이전트가 맡고, 지적마다 다른 에이전트가 반증을 시도했다. 대부분 직접 프로그램을 만들어 실행해 확인했다. **치명·중대 결함은 없었고**, 경미한 지적 6건이 모두 확인되어 고쳤다.

| 출처 | 내용 | 수정 커밋 |
|---|---|---|
| 시험 1부 | 값 없는 벡터(노드 없는 프로세스)의 블록에서 다음 값 위치도 핸들로 받았다 | `609a914` |
| 시험 1부 | 크기 검사 함수 세 개의 거부문이 어느 백엔드인지 말하지 않았다 | `609a914` |
| 시험 작성 중 | `shutdown` 뒤 `vec_len`의 거부문, 인터페이스·솔버 헤더 주석이 구현과 다른 곳 여럿 | `609a914` |
| 검토(백엔드) | `matrix_set_values`가 두 번째 호출에서 실패해도 값이 있는 것으로 남아 `spmv`가 받아들여졌다 | `07ae41d` |
| 검토(백엔드) | 한 프로세스의 호스트 백엔드 둘이 같은 핸들을 내주었다 | `07ae41d` |
| 검토(MPI) | 장치 사본 해제 실패를 알리는 소멸자의 줄에 MPI 순위가 없었다 | `0482c7d` |
| 검토(크릴로프, CUDA) | FMA 금지 옵션이 GCC·Clang에만 걸려 있었고 다른 컴파일러에서는 말없이 빠졌다 | `f4f3925` |
| 검토(CUDA) | CUDA 아키텍처를 주지 않으면 sm_52용 코드만 만들어졌고, 읽을 수 없는 커널 이미지는 첫 해석에서야 드러났다 | `f4f3925` |
| 검토의 관찰 | `cudaFree`가 앞선 커널을 기다린다는 보장 없이 버퍼를 해제했다. 오류 덧붙임 글이 사용자가 모르는 이름(`Options::sync`)을 말했고 메모리 부족에도 붙었다 | `f4f3925` |

고친 것마다 검사와 결함 주입 항목을 붙였다(CUDA 파일과 CMake 분기는 CPU에서 실행할 수 없어 제외. CMake의 아키텍처 검사는 설정 실행으로 확인했다).

검토자가 실행해서 맞다고 본 것 가운데 중요한 것(에이전트 보고):

- `Solver::gmres_v`, `Solver::cgrad_v`가 FSILS의 `gmres_v`, `cgrad_v`와 문장 단위로 같다. 모서리 경우 40여 개(재시작, 반복 한도 0·1·2, 허용오차 0, 항등·영 행렬, 노드 1·2개, 노드 없는 프로세스, 결합 경계면)에서 `mgs`+`serial`이 프로세스 1~4개 모두 FSILS와 비트 단위로 같았다.
- `cgs2`는 Krylov 차원 150과 200에서 기저의 직교성을 5e-17 ~ 8e-16으로 유지했다(`mgs`는 1e-14 ~ 2e-11).
- `fsils_solve` 전체를 거친 실행(경계 조건을 `fsils_bc_create`로 만든 면, 대각·RCS 전처리)에서 장치를 끈 것과 `host`+`mgs`+`serial`이 같았다. 세 프로세스 이상이 공유하는 노드가 있는 분할에서도 값 교환과 풀이가 비트 단위로 같았다.
- 솔버 아래의 백엔드가 모든 연산의 첫·둘째·셋째·가운데·마지막 호출에서 오류를 던지게 한 실행(주입 178~238개)에서 멈춤이나 메모리 오류 없이 프로세스 번호가 붙은 오류로 끝났다.
- 백엔드에 무작위 요청 4만 건(받음 469,434, 거부 185,453)을 ASan + UBSan 아래에서 넣었을 때, 독립적으로 적은 판정이 안전하지 않다고 본 구조·목록이 받아들여진 경우는 없었다.
- 가짜 CUDA 런타임(`cudaMalloc` 등과 실행 구문을 CPU에서 받는 것)으로 `fsils_dev_cuda.cu`를 돌렸을 때 실행 격자, 0바이트 호출 없음, 장치 선택(장치 4개에 프로세스 2/3/4/8/9개)이 맞았다. 이것은 GPU 실행이 아니다.

### 6.7 결함 주입

| 대상 | 스크립트 | 결함 수 | 잡음 | 실행 |
|---|---|---|---|---|
| 장치 계층(수정 전 `6462752`) | `mutate_device_layer.py` | 245 | 245 | 에이전트 보고. 실패한 검사 209, 프로그램을 멈춘 오류 19, 세그멘테이션 오류 11, abort 5, 시간 한도 1 |
| 솔버 계층(수정 전 `6462752`) | `mutate_solver.py` | 224 | 224 | 에이전트 보고. 1프로세스에서 182, 2프로세스에서 38, 4프로세스에서만 4. 멈춤으로 잡힌 6개는 모두 스위치 비교의 결함 |

수정 뒤 코드(`f4f3925`)에서 다시 돌린 결과는 6.8절에 있다.

### 6.8 수정 뒤 재확인 (실측, 2026-12-24, 커밋 `f4f3925`)

장치 계층 결함 주입(`mutate_device_layer.py`, 1부를 프로세스 1개로, 동시에 4개씩, 58분):

- 결함 없는 사본: 11,823개 통과, 실패 0.
- 258개를 넣어 257개를 잡았다. 실패한 검사로 221, 시험 프로그램을 멈춘 오류로 19, 세그멘테이션 오류로 11, abort로 5, 시간 한도(600초)로 1.
- 잡지 못한 1개는 결함이 아니었다: `shutdown`이 행렬 목록을 비우지 않게 하는 항목인데, 모든 연산이 그 목록을 보기 전에 백엔드가 살아 있는지부터 묻게 된 뒤로는(`609a914`에서 `vec_len`까지) 종료 뒤에 그 목록을 읽는 곳이 없다(목록을 쓰는 26곳을 기계적으로 확인). 이 항목은 이유를 주석으로 남기고 목록에서 뺐다. 스크립트의 항목은 257개다.

솔버 계층 결함 주입(`mutate_solver.py`, 2부를 프로세스 1, 2, 4개로. 항목을 세 묶음으로 나눠 동시에 실행, 약 30분):

- 결함 없는 사본: 1, 2, 4프로세스 모두 통과.
- 227개를 넣어 227개를 잡았다. 1프로세스에서 185, 2프로세스에서 38, 4프로세스에서만 4. 실패한 검사로 203, 시험 프로그램을 멈춘 오류로 15, 멈춤(120초 동안 출력 없음)으로 6, 비정상 종료로 3.
- 멈춤 6개는 모두 스위치 비교(`agree`)의 결함이다. 프로세스마다 설정이 달라 MPI 호출 수가 어긋나고 서로 기다리게 된다. 5개는 멈추기 전에 실패한 검사도 있었다. 멈춤만으로 잡힌 1개(직교화 방식을 비교에서 뺌)는 혼자 다시 돌려도 2프로세스에서 같은 식으로 멈췄다.
- 이 실행은 검토 에이전트의 컴파일·실행과 CPU를 나눠 썼다. 결함 없는 사본의 최장 무출력 시간은 12초였다.

메모리 검사기(AddressSanitizer + UndefinedBehaviorSanitizer, `-D_GLIBCXX_ASSERTIONS`, `-O1`):

- 장치 솔버의 호스트 소스 둘, FSILS 쪽 연결부 둘(`solve.cpp`, `lhs.cpp`), 시험 소스 셋을 검사기와 함께 컴파일해 기존 FSILS 라이브러리 앞에 링크하고 시험 프로그램 전체를 돌렸다.
- 프로세스 1, 2, 3, 4개에서 22,066 / 44,495 / 47,503 / 63,337개 통과, 실패 0. 실행 못 함 5 / 8 / 12 / 16개 가운데 프로세스당 4개는 "어떤 메모리에도 안 들어가는 요청을 거부하는가"로, 검사기가 실패하는 할당에서 프로그램을 끝내기 때문에 시험이 스스로 뺀다. `ASAN_OPTIONS=allocator_may_return_null=1`로 넣어 돌리면(1프로세스) 22,070개 통과, 실패 0이다.
- 검사기 오류(범위 밖 접근, 해제 뒤 사용, 정의되지 않은 동작)는 다섯 실행 모두 0건이다.
- 누수 보고는 있었지만(프로세스 1개에서 36 KB) 모두 `MPI_Init`과 `MPI_Finalize` 안에서 Open MPI가 잡은 메모리이고, 우리 소스를 거쳐 잡힌 것은 없다(보고마다 호출 경로를 기계적으로 분류).

다른 컴파일러: clang 18의 `-fsyntax-only -Wall -Wextra -Wshadow -Wconversion`(부호 변환 경고 제외)으로 호스트 소스 둘과 시험 소스 셋을 검사했을 때 오류가 없고, `device/` 파일을 가리키는 경고도 없다.

### 6.9 FSILS 자체에서 본 것 (장치 솔버와 무관, 기준 `5977d9d`)

시험과 검토 중에 장치를 끈 상태에서도 같은 동작이 확인된 것이다. **upstream에 알리지 않는다**(사용자 결정: upstream에 영향을 주지 않는다). 장치 경로는 이 경우들에서 CPU 솔버와 같은 결과를 냈다.

- `rcs` 전처리(`precond_rcs`)는 노드가 없는 프로세스에서 세그멘테이션 오류로 끝난다(에이전트 보고, 실행).
- `precond_rcs`는 결합 경계면의 스케일된 벡터를 계산하지 않는다(`precond_diag`만 한다). `rcs`와 결합 경계면을 함께 쓰는 GMRES 풀이는 앞선 풀이가 남긴 값을 쓴다. 풀이 순서만 바꾼 두 실행의 해가 1.9e-5 ~ 1.4e-3 달랐다(에이전트 보고, 실행). 저장소의 RCR 케이스를 `rcs`로 바꾸면 첫 풀이에서 NaN이 나왔다.
- `compute_coupled_face_norms(lhs, dof - 1)`는 성분 2개짜리 면이 미지수 4의 풀이를 만나면 2행 배열의 셋째 성분을 읽는다(에이전트 보고, 읽기와 실행). 실제 솔버는 이 조합을 만들지 않는다.
