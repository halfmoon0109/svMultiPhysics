# 복구본: 2026-11-22 구현 중 대화 기록에 남아 있던 부분

이 폴더의 파일은 **빌드에 연결되어 있지 않다.** 무엇을 다시 세워야 하는지는 `docs/gpu-port-purpose.md` 4.0절에 있다.

## 무슨 일이 있었나

- 2026-11-22에 FSILS 장치 솔버(GMRES, CG)를 구현하고 CPU에서 검증했다. 기준 커밋은 `8acd5a9`였다.
- 커밋 두 개를 푸시하기 전에 작업 컨테이너가 교체됐다. 푸시하지 않은 커밋, 커밋하지 않은 파일, 임시 폴더(빌드, 시험 케이스, 스크립트), 손으로 설치한 도구가 모두 없어졌다.
- 2026-12-24에 대화 기록에서 아래 파일을 꺼냈다. 그날 파일을 읽은 출력이 기록에 남아 있었다. **다시 쓴 것이 아니라 당시 내용 그대로다.**

## 이 폴더에 있는 것

| 파일 | 범위 | 확인 |
|---|---|---|
| `device/fsils_dev.h` | 전체, 218줄 | 9,179바이트. 2026-11-22의 `ls -l` 기록과 같다 |
| `device/fsils_dev_kernels.h` | 전체, 444줄 | 10,988바이트. 같다 |
| `device/fsils_dev_solver.h` | 전체, 360줄 | 12,964바이트. 같다 |
| `device/fsils_dev_solver.cpp` | 전체, 1,333줄 | 37,126바이트. 같다. 두 번에 나눠 읽은 것을 이었고, 겹치는 700번째 줄이 일치한다 |
| `device/fsils_dev_cuda.cu` | 전체, 185줄 | 6,168바이트. 같다 |
| `device/fsils_dev_backend.h.lines-1-420.txt` | **1,280줄 중 앞 420줄** | 헤더 설명, 상수, 실행 격자 계산, 부분합 결합, 장치 선택, 메모리 등록부(`Registry`), `Matrix` 클래스, 행렬 구조 검사까지. `BackendImpl` 클래스 본체가 빠져 있다 |
| `build-and-hooks.patch` | 전체 | 파일 6개의 변경: 최상위 `CMakeLists.txt`, `Code/CMakeLists.txt`, `Code/Source/linear_solver/CMakeLists.txt`, `lhs.cpp`, `solve.cpp`, `FsilsLinearAlgebra.cpp` |
| `tools/mutate_device_layer.py` | 전체 | 장치 계층에 일부러 넣는 결함 55개. 잃어버린 두 파일의 원문 줄이 들어 있다 |
| `tools/mutate_solver.py` | 전체 | 솔버 계층과 연결부에 넣는 결함 77개 |
| `tools/verify_runs.py`, `tools/compare_all.py` | 전체 | 실제 솔버를 설정별로 실행하고 재시작 파일, 이력, 반복 수를 비교한다 |
| `notes/device-layer-report.md` | 세 절 | 장치 계층을 쓴 쪽의 보고서 중 남은 부분: 설계와 달라진 점, 하지 않은 것, GPU 노드에서의 위험 |

`tools/`의 스크립트는 없어진 컨테이너의 경로를 쓰던 것이다. 임시 폴더 경로만 `/path/to/scratch`로 바꿨고 나머지는 그대로다. 지금은 대상 파일이 없어서 실행할 수 없다.

패치는 `git apply --ignore-whitespace`로 적용해야 한다. `Code/CMakeLists.txt`의 줄 끝이 CRLF인데 기록에는 LF로 남았다. 이 옵션으로 `8acd5a9`와 `5977d9d` 양쪽에서 `git apply --check`가 통과했다 (실측, 2026-12-24). 실제로 적용해 빌드해 보지는 않았다.

## 복구하지 못한 것

| 없어진 것 | 크기 | 다시 쓸 때의 단서 |
|---|---|---|
| `fsils_dev_backend.h` 421~1,280줄 | 약 29 KB | `BackendImpl<RT>` 클래스 본체: 모든 연산, 교환 목록과 면 목록의 검사. 구현할 연산은 `fsils_dev.h`에, 런타임이 제공하는 함수는 이 헤더 앞부분 주석에, 호출 방식은 `fsils_dev_solver.cpp`에 있다. 원문 줄 일부는 `tools/mutate_device_layer.py`의 `B` 항목 |
| `fsils_dev_host.cpp` | 190줄, 6,654바이트 | CPU 대역 런타임. `fsils_dev_cuda.cu`와 같은 함수를 갖는다. 원문 줄 일부는 같은 스크립트의 `H` 항목 |
| `fsils_dev_test.cpp` | 4,840줄, 193,396바이트 | 아래 "시험 프로그램의 구성" |
| 설계 노트 | | 구조는 `docs/gpu-port-done.md` 2절, 달라진 점은 `notes/device-layer-report.md` |
| 시험 케이스 2개와 생성 도구 | | `small`: ALE-FSI + RCR, 노드 7,696개, 3스텝. `tube`: ustruct FSI + RCR + Robin, 벽 영역 2개 |
| 가짜 CUDA 런타임, 빌드 디렉터리, 설치했던 도구 | | Open MPI, nvcc 12.0.140, g++-12, qemu-aarch64 |

### 시험 프로그램의 구성 (기록과 남은 출력에서 정리)

- 1부, 백엔드: `Backend`의 연산마다 시험 안에 적은 루프와 비교한다. 미지수 3과 4, 합산 순서 두 가지(FSILS 순서, GPU 격자 순서), 스레드 역순 실행. 겹치는 입출력 벡터, 길이가 다른 벡터, 벡터 경계에 맞지 않는 핸들을 거절하는지. 크기 한계는 메모리를 쓰지 않고 주소 공간만 잡아서 시험한다. 호스트 코드가 장치 핸들을 읽으면 운영체제가 막는지.
- 2부와 3부, 솔버 계층: 사면체 메시를 프로세스에 나누는 배치 여러 개(한 프로세스, 반반, 네 조각이 한 선에서 만남, 한 층이 다른 프로세스 안에 있음, 전부 프로세스 1에 있음, 떨어진 두 덩어리)에서 연산(`mul`, `commu`, `add_bc`, `dot`, `norm`)과 전체 풀이(GMRES, CG, 재시작, 반복 한도, 두 번째와 세 번째 풀이)를 FSILS 루틴과 비교한다. 장치 복사본 캐시(같은 주소에 다시 만든 lhs), `fsils_solve`를 통한 호출, 일부러 틀리게 한 경우를 알아채는지(면 갱신 끔, 틀린 교환 목록).
- 옵션: `--backend host|cuda`, `--only backend|solver`, `--verbose`, `--fail-rank R`.
- 출력: 검사마다 `PASS`/`FAIL` 한 줄, 끝에 `N checks passed, N failed, N not run`.

## 그대로는 쓸 수 없다: 기준 커밋이 바뀌었다

포크의 `main`이 `8acd5a9`에서 `5977d9d`로 갔다 (upstream 커밋 18개). FSILS에서 달라진 것:

- `FSILS_faceType`에서 `val`, `valM`, `cap_val`, `cap_valM`, `cap_glob`, `has_cap`가 없어지고 `free_component_mask`, `unit_pressure_load`, `scaled_unit_pressure_load`, `flowrate_derivative_node_indices`, `flowrate_derivative`, `scaled_flowrate_derivative`가 생겼다.
- `add_bc_mul(lhs, op, X, Y)`: 모으기는 `flowrate_derivative_node_indices`와 `scaled_flowrate_derivative`로 한다. 이 목록에는 프로세스가 소유한 노드만 있고 같은 노드가 여러 번 나올 수 있다. MPI 합산은 모든 면을 한 번에 한다. 뿌리기는 `glob`과 `scaled_unit_pressure_load`로 한다. 공유 면과 캡을 따로 다루던 갈래가 없어졌다.
- `gmres_v`: `bc_pre`가 `add_bc_mul::compute_coupled_face_norms(lhs, dof - 1)`로 바뀌었고, Krylov 기저를 `ls.u`에 두고 풀이 사이에 재사용한다.
- `lhs.transPtr` 추가, `FSILS_lsType`에 NS 솔버 작업 배열 추가, `Array`/`Vector`의 크기 0 처리 변경.

영향:

- **다시 설계해야 하는 곳**: `fsils_dev_solver.cpp`의 `flatten_faces`(141~174줄), `fsils_dev.h`의 `matrix_set_faces`·`bc_gather`·`bc_scatter`, `fsils_dev_kernels.h`의 `BcGather`·`BcScatter`. 모두 옛 구조(구간 A/B, `lim`, `mid`, `nScat`)를 전제로 한다. 새 구조에서는 모으는 목록과 뿌리는 목록이 서로 다른 배열이다.
- **그대로 쓸 수 있을 것으로 보는 곳** (추정): SpMV, 벡터 연산, 공유 노드 값 교환, 내적과 노름, GMRES와 CG의 본체. 대응하는 FSILS 파일(`spar_mul.cpp`, `commu.cpp`, `dot.cpp`, `norm.cpp`, `omp_la.cpp`, `solve.cpp`)과 `cgrad_v`는 두 커밋 사이에 바뀌지 않았다 (실측: `git diff --stat`). 새 기준에서 컴파일해 보지는 않았다.

## 2026-11-22에 이 코드로 잰 것

`docs/gpu-port-done.md` 6절에 있다. 그 숫자는 없어진 빌드와 옛 기준 커밋의 것이다.
