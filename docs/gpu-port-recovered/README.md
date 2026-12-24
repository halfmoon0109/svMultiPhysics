# 복구본: 2026-11-22 구현 중 대화 기록에 남아 있던 부분

2026-11-22의 구현은 푸시 전에 없어졌고, 2026-12-24에 현재 `main` 위에 다시 세웠다. 다시 세운 코드는 `Code/Source/linear_solver/device/`와 `tests/fsils_dev/`에 있고, 그 기록은 `docs/gpu-port-done.md`에 있다. 이 폴더에는 그때의 보고서 하나와 경위만 남긴다.

## 무슨 일이 있었나

- 2026-11-22에 FSILS 장치 솔버(GMRES, CG)를 구현하고 CPU에서 검증했다. 기준 커밋은 `8acd5a9`였다.
- 커밋 두 개를 푸시하기 전에 작업 컨테이너가 교체됐다. 푸시하지 않은 커밋, 커밋하지 않은 파일, 임시 폴더(빌드, 시험 케이스, 스크립트), 손으로 설치한 도구가 모두 없어졌다.
- 2026-12-24에 대화 기록에서 남은 부분을 꺼냈다. 그날 파일을 읽은 출력이 기록에 남아 있었다.

## 꺼낸 것과 그 뒤

꺼낸 원문은 모두 커밋 `29dc159`에 그대로 있다(`git show 29dc159 --stat`).

| 꺼낸 것 | 그 뒤 |
|---|---|
| `fsils_dev.h`, `fsils_dev_kernels.h`, `fsils_dev_solver.h`, `fsils_dev_solver.cpp`, `fsils_dev_cuda.cu` 전체 (바이트 수가 2026-11-22의 기록과 같았다) | `Code/Source/linear_solver/device/`로 옮겨 새 기준에 맞게 고쳤다 (아래) |
| `fsils_dev_backend.h` 1,280줄 중 앞 420줄 | 같은 곳으로 옮겼고, 뒤쪽(`BackendImpl` 본체)은 다시 썼다 |
| 빌드·연결 패치 | 적용했다 |
| 보조 스크립트 4개(결함 주입 2, 실제 솔버 비교 2) | 옛 파일의 줄을 찾는 것이라 그대로는 쓸 수 없었다. `tests/fsils_dev/`의 스크립트로 다시 썼고 이 폴더에서는 지웠다 |
| `notes/device-layer-report.md` | 장치 계층을 쓴 쪽의 보고서 중 남은 세 절(설계와 달라진 점, 하지 않은 것, GPU 노드에서의 위험). 당시 글 그대로 둔다. 지금 코드의 열린 문제는 `docs/gpu-port-purpose.md` 4절이 기준이다 |

## 복구하지 못해 다시 만든 것

| 없어진 것 | 2026-12-24에 한 것 |
|---|---|
| `fsils_dev_backend.h` 421~1,280줄 (`BackendImpl<RT>` 본체) | 같은 인터페이스에 맞춰 새로 썼다. 원문과 같은 글이 아니다 |
| `fsils_dev_host.cpp` (190줄) | 새로 썼다 |
| `fsils_dev_test.cpp` (4,840줄) | 파일 넷으로 새로 썼다(`fsils_dev_test.{h,cpp}`, `fsils_dev_test_backend.cpp`, `fsils_dev_test_solver.cpp`) |
| 설계 노트 | 다시 쓰지 않았다. 구조는 `docs/gpu-port-done.md` 2절에 있다 |
| 합성 시험 케이스 2개(`small`, `tube`)와 생성 도구 | 다시 만들지 않았다. 실제 솔버 비교는 저장소의 FSI 케이스 4개로 한다 |
| 가짜 CUDA 런타임 | 다시 만들지 않았다. 검토자 한 명이 자기 것을 만들어 썼고 저장소에는 없다 |
| 빌드 디렉터리, 설치했던 도구 | 새 컨테이너에 다시 갖췄다(Open MPI, nvcc 12.0.140, g++-12). qemu-aarch64는 다시 설치하지 않았다 |

## 기준 커밋이 바뀌어 고친 것

포크의 `main`이 `8acd5a9`에서 `5977d9d`로 갔다 (upstream 커밋 18개). FSILS에서 달라진 것:

- `FSILS_faceType`에서 `val`, `valM`, `cap_val`, `cap_valM`, `cap_glob`, `has_cap`가 없어지고 `free_component_mask`, `unit_pressure_load`, `scaled_unit_pressure_load`, `flowrate_derivative_node_indices`, `flowrate_derivative`, `scaled_flowrate_derivative`가 생겼다.
- `add_bc_mul(lhs, op, X, Y)`: 모으기는 `flowrate_derivative_node_indices`와 `scaled_flowrate_derivative`로 한다. 이 목록에는 프로세스가 소유한 노드만 있고 같은 노드가 여러 번 나올 수 있다. MPI 합산은 모든 면을 한 번에 한다. 뿌리기는 `glob`과 `scaled_unit_pressure_load`로 한다. 공유 면과 캡을 따로 다루던 갈래가 없어졌다.
- `gmres_v`: `bc_pre`가 `add_bc_mul::compute_coupled_face_norms(lhs, dof - 1)`로 바뀌었고, Krylov 기저를 `ls.u`에 두고 풀이 사이에 재사용한다.
- `lhs.transPtr` 추가, `FSILS_lsType`에 NS 솔버 작업 배열 추가, `Array`/`Vector`의 크기 0 처리 변경.

2026-12-24에 한 것:

- **다시 설계한 곳**: `fsils_dev_solver.cpp`의 `flatten_faces`·`System::set_faces`·`System::add_bc`, `fsils_dev.h`의 `matrix_set_faces`·`bc_gather`·`bc_scatter`, `fsils_dev_kernels.h`의 `BcGather`·`BcScatter`. 옛 구조(구간 A/B, `lim`, `mid`, `nScat`) 대신 면마다 모으기 목록과 뿌리기 목록을 따로 둔다.
- **그대로 쓴 곳**: SpMV, 벡터 연산, 공유 노드 값 교환, 내적과 노름, GMRES와 CG의 본체. 대응하는 FSILS 파일(`spar_mul.cpp`, `commu.cpp`, `dot.cpp`, `norm.cpp`, `omp_la.cpp`)과 `cgrad_v`는 두 커밋 사이에 바뀌지 않았다 (실측: `git diff --stat`). 새 기준에서 컴파일했고, 실제 솔버 실행에서 FSILS 순서 모드가 기준과 비트 단위로 같았다 (실측, `docs/gpu-port-done.md` 6절).

## 2026-11-22에 이 코드로 잰 것

`docs/gpu-port-done.md` 6.1절에 있다. 그 숫자는 없어진 빌드와 옛 기준 커밋의 것이다.
