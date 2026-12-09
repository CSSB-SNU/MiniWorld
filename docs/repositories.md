# MiniWorld 저장소와 개발 상태

> 2026-12-09: 엔진은 **foldjet-engine**(PyPI `foldjet-engine==1.0.1`, import `foldjet_engine`; miniworld-engine 3.0.12를 1.0.0으로 이름만 바꾼 것)이고, diffusion 코드는 **FoldJet**(`foldjet.diffusion`, GitHub `CSSB-SNU/foldjet` 커밋 pin; 예전 FoldForge)에서 온다. `libs/FoldForge` 서브모듈과 비상업 라이선스(CC BY-NC-SA)인 AlphaFold 3 코드가 든 `foldforge-af3-data` 의존성은 없앴다. 아래의 miniworld-engine / FoldForge 항목은 당시 이름 그대로 둔 이력이다.

> 2026-10-13: team-gm은 MiniWorld에 흡수됐고, 저장소는 **MiniWorld와 miniworld-engine 둘뿐**이다. `libs/team-gm`·`libs/structcooker` 서브모듈은 없다(코드 위치는 [docs/README.md](README.md)). 아래 team-gm 항목과 2026-09~10월 표는 이력이다.


2026-09-27: MiniWorld, miniworld-engine, team-gm의 로컬·원격 작업 브랜치를 **main으로 통합**했다.
main에 포함된 로컬 브랜치 63개와 원격 브랜치 7개를 삭제했다.
정리 대상 7개 저장소는 `main`을 사용하며, engine에는 `mpnn`과
`backup/mpnn-pre-rebase-20260913`도 로컬·원격에 유지했다.
삭제한 브랜치의 커밋은 main 이력에 남아 있고, 이름과 SHA는
[브랜치 정리 기록](archive/repository-audit-20260927/branch-cleanup.json)에 보존했다.

## 현재 작업 경로

| 저장소 | 개발 경로 | 브랜치 |
|---|---|---|
| MiniWorld | `/home/psk6950/MiniWorld` | `main` |
| foldjet-engine (예전 miniworld-engine) | `/home/psk6950/foldjet-engine` (`miniworld-engine`은 이 경로의 symlink) | `main` |
| FoldJet (예전 FoldForge) | `/home/psk6950/foldjet` | `main` |
| team-gm | (MiniWorld에 흡수, 2026-10-13) | - |

`MiniWorld/.engine-release-2.0.0`은 이전 engine `3026c6bc`를 보존한 호환용 detached worktree다.
현재 v2.1 main과는 다르며, 과거 성능 기준을 보존한다.
기존 harness의 경로를 유지하기 위해 남겼다. 새 engine 수정은 canonical main에서 한다.
삭제 대상 브랜치를 사용하던 과거 worktree 10개는 HEAD와 index를 유지한 채
detached HEAD로 전환했다. 파일은 그대로이며, 최신 실행 코드는 위 경로를 기준으로 한다.

2026-09-29: MiniWorld와 team-gm의 engine pin을 모두 `32c0e4a037b2c56087289cd01a406e9c37ce34c7`로
올렸다. v2.2.0 이후 main(`335a74a2`)에 FP32 TriMul/Transition 추론 수정을 더한 engine 브랜치
`fix/trimul-bidir-infer-fp32`의 커밋이다. v2.2.0은 CuTe DSL 커널을 제거하고
CUDA + Triton만 남겼으므로 team-gm의 `miniworld-engine[cute]` extra와 quack/CUTLASS DSL
constraint를 없앴다. 함께 torch 2.13.0(cu12 = cu129 index), cuequivariance 0.12로 올렸다.
pixi 환경 이름 `cu128`은 실행 스크립트 호환을 위해 유지하지만 내용은 CUDA 12.9 / torch
2.13.0+cu129다. 삭제된 CuTe 모듈을 import하던 테스트·스크립트와 v2.1 설치본용 patch/캐시
게시 도구는 두 저장소에서 삭제했다(git 이력에 남아 있음).
torch 2.13부터 CUDA autocast가 `rms_norm`을 FP32로 계산하므로 team-gm qk-norm 출력은 V의 dtype으로
되돌린다. B200 검증(2026-09-29): team-gm 155 passed / 3 failed(무관: branch_compatibility,
f567 config 개수, adaln 강제 256KB 타일). MiniWorld는 FA4 미설치 SWA 테스트와 원인 미분류
실패가 남아 있어 H100에서 재검증한다.
2026-09-29(추가): engine pin을 `a3c26277ce4097da6726b56be07ba5da3c6462a4`(engine main)로 올렸다.
`32c0e4a0`(FP32 추론 수정)을 main에 합친 뒤, H100 TriMul 단방향 학습 CUDA 경로(D64/256/384),
K1/B7 token mask(호출마다 [L, L] pair mask를 만들지 않음), 추론 K1의 weight in-place 읽기를
더한 커밋이다. 엔진의 의존성(pyproject)은 바뀌지 않아 pixi.lock은 커밋 해시만 바뀐다.
team-gm gitlink도 같은 engine pin을 쓰는 team-gm main(`4fafa83`)으로 올렸다. 이 커밋은
branch_compatibility와 f567 config 개수 테스트도 고쳤다. H100 검증(2026-09-29): team-gm
601 passed / 0 failed / 390 skipped(388개는 마이그레이션 비교용 source snapshot 부재).
같은 날 Vast H100 2장에서 v1.3 설정을 synthetic batch로 돌린 결과(grad_accum 64, recycle 1): 새 스택
optimizer step 4.14–4.23 s, 옛 스택(engine 55304541 / MiniWorld 1f065f84d / team-gm 4a45ec86, 같은
torch 2.13 환경) 4.62–4.70 s, loss 동일. 모듈별 fwd+bwd도 옛 스택 이하이며(template D64 TriMul은 CUDA로
바뀌어 1.40→0.47 ms), trunk의 TriMul/Transition/PWA/OPM은 모두 H100 CUDA 경로를 탄다.
2026-09-29(추가 2): engine pin을 `5ddf1c48b67eca135774a8d251ea70b091541a62`로, team-gm gitlink를
`cade063`으로 올렸다. fused SWA atom DiT 블록이 team-gm에서 엔진(`kernels/swa_dit`)으로 옮겨졌고
bf16에 더해 fp32 버전과 num_aug(A)를 포함한 autotune key가 추가됐다. team-gm의 fused 경로는 여전히
opt-in(`fused_triton` / `MINIWORLD_SWA_FUSED=1`)이라 v1.3 학습 동작은 바뀌지 않는다. bf16 경로는 H100에서
team-gm 기존 커널과 비트 단위로 같음을 확인했고, fp32 경로의 GPU 테스트는 아직 다시 돌리지 않았다.
`.gitmodules`의 team-gm 추적 브랜치는 main이며, 실제 재현 기준은 커밋된 gitlink다.
v2.1.0(`afd54410`) 서버 설치 기록은 [서버 설치 기록](engine-install-v210-20260927.json)에 남아 있다.

## v2.1.0 튜닝 정책

engine의 유지보수 소스는 canonical main 하나에서 개발한다. 기본 cache build는 실제
module dispatch를 따르며 CUDA 경로가 선택되면 쓰이지 않는 Triton 대안을 강제 탐색하지 않는다.
112개 Triton 커널은 커널당 최대 32개, 총 2,981개의 기본 후보를 사용한다. 전역 공간,
smem 예측 및 기존 측정값의 유효성 검사는 유지한다. 학습 token 길이는 384/768,
추론의 기존 shape 공간은 유지한다. atom과 MPNN edge 길이는 별개다.

CUDA도 config space가 있다. 기존 native 튜너에 더해 packaged TriMul 추론의 K1/K3와
fused Transition D128의 CTA/DW replica 탐색을 연결했다. 모든 연구 CUDA 커널의 추론
공간이 통합 튜너로 덮였다는 뜻은 아니다. 고정/manual schedule은 별도로 명시했다.

```sh
miniworld-engine build all
miniworld-engine build all --mode train
miniworld-engine build all --backend native --mode eval
miniworld-engine build all grid --include-alternatives --gpus all
```

`build trunk/diffusion/mpnn`은 기존 per-op 진단 경로다. 기본 production 정책은 `build all`
또는 module 이름을 사용한다. config 기본 공간과 backend 대안 포함 여부는 독립된 선택이다.
대규모 반복 학습/추론에는 특히 backward 중간 텐서의 메모리 왕복을 줄이는 GPU별 fused
CUDA 구현을 권장한다. GPU마다 유리한 fusion이 달라 전체 F+B 측정으로 결정한다.

CPU 전체 job 19676: 3,967 passed / 16 failed / 279 skipped, GPU 1,002 deselected.
후속 검사로 새 실패 2개를 해결했다. v2.1 관련 164 passed (job 19680), registry 69 passed와
부모 설치 계약 4 passed (job 19681). 전체 재실행 결과로 합산하지 않는다.
남은 실패는 기존 13개와 v2.1 GPU release-manifest gate다. 새 GPU 성능·graph·sanitizer 검증,
모든 CUDA 계열의 추론 tuning coverage는 아직이다. v2.1 release tag는 만들지 않았다.

상세 정책과 검증: engine `docs/releases/2.1.0.md`, `2.1.0-cpu-validation.json`.
위 두 설치 환경은 v2.1.0으로 갱신했다. 설치 확인은 GPU 성능·정확성 검증과 별개다.

CUDA의 `default → expanded → 구조 variant` 확장 방향은
[후속 개발 계획](cuda-config-expansion-plan.md)에 기록했다. 아직 구현·실측 완료된
공간이 아니라 다음 개발 기준이다.

## main에 들어간 내용

- MiniWorld: v1.3 distogram diffusion, v2 데이터/loss 일관성, SWA 연결, graph 검증 기록,
  ignored runs에서 선별했던 연구 소스·기록 6,664개, oldcode 재현 설정.
- engine: 최신 upstream main, D64 barrier, Triton Norm 최적화, opt-in native Norm,
  wide TriMul/Transition 연구, TokenDiT training core와 overlap 실험,
  TriangleAttention checkpoint18246 runtime, 원격 MPNN 구현·측정 기록.
- team-gm: 최신 main의 per-block checkpoint API와 기존 segmented API 호환,
  prepared pair bias API, valid-atom diffusion loss, SWA 연구 구현,
  FoldForge adapter와 inference bucket 확장.

현재 구현과 충돌하는 오래된 코드는 main 안의 `docs/archive/history/legacy-branches/`에 파일·provenance로
보존하고 branch 이력도 연결했다. BioMol/AF3 구형 API를 현재 API에 덮어쓰거나,
불완전한 publish worktree의 164개 삭제를 현재 코드에 적용하지 않았다.
engine의 이전 연구 runtime은 `experiments/legacy_h100_runtime/`, 오래된 tuning은
`experiments/transition_fused/records/cache_snapshot_20260927/`에서 확인한다.
DiT 실험 runner는 최신 `runner.py`와 이전 `runner_multistream.py`를 함께 보존했다.

[통합 refs 및 소스 검증](archive/repository-audit-20260927/main-verification.json) ·
[초기 보존 작업의 전체 작업본 표](archive/repository-audit-20260927/BRANCHES.md) ·
[초기 커밋별 파일](archive/repository-audit-20260927/commits.json)

## v2.1 변경 전 통합 검증 기록

GPU를 요청하거나 사용하지 않았다. CPU 검사는 node02에 `--gres=none`으로 할당했다.

| 검사 | 결과 | Slurm job |
|---|---|---|
| MiniWorld v1.3/v2·설치 검사 | 64 passed, 1 GPU skip | 19661 |
| team-gm 통합·공용 블록 | 34 passed, 282 skip | 19663 |
| engine CPU 전체 | 3,929 passed, 17 failed, 279 skip, GPU 1,002 deselected | 19662 |
| engine 검사기 호환성 후속 검사 | 10 passed; 위 실패 중 4개 해결 | 19664 |

team-gm skip은 외부 reference snapshot이나 CUDA가 필요한 검사다.
engine에는 **미해결 13개 실패**가 남아 있다. stale 파생 registry, A5000/A6000 LNLinear
cache identity, MPNN dropout cache coverage, 연구 커널의 compile/빌드/명명 규칙,
CPU LayerNorm dispatch 검사 등이 포함된다. 일부는 GPU 없이 재생성할 수 없고,
일부는 연구 코드의 별도 정비가 필요하다. 이번 main은 개발 코드 통합본이며 완전 통과한
릴리스나 새 GPU 검증 완료본으로 취급하지 않는다.
[정확한 실패 목록](archive/repository-audit-20260927/engine-cpu.json) ·
[실패 상세](archive/repository-audit-20260927/engine-failures.txt)

TriangleAttention checkpoint18246의 기록된 파일 48개는 모두 기존 SHA와 일치한다.
Norm manifest 12개 중 11개는 일치한다. 나머지 `layernorm/compile_native.py`는
MPNN용 선택적 row_bucket 인수가 추가됐으며 기본 경로는 유지했다. 기존 manifest를
새 GPU 검증 결과처럼 다시 찍지 않았다. 전체 조합의 GPU 검증은 남아 있다.

## TriMul 최적화 재개 지점

연구 디렉터리: `runs/trimul_d256_bwd_sol90_stage2_20260923`.
선택된 후보는 D256 `d256_pool_checkpoint.py`, D384 `wide_checkpoint23.py`,
D512 `wide_checkpoint24.py`다. 공용 engine의 wide backward dispatch 통합은 아직이다.

| D | L | 기존 대비 BWD 배속 | 기존 대비 F+B 배속 | 둘 다 1.5배 |
|---:|---:|---:|---:|---|
| 128 | 384 | 1.523× | 1.606× | 충족 |
| 128 | 768 | 1.511× | 1.605× | 충족 |
| 256 | 384 | 1.268× | 1.353× | 미충족 |
| 256 | 768 | 1.699× | 1.662× | 충족 |
| 384 | 384 | 1.391× | 1.389× | 미충족 |
| 384 | 768 | 1.532× | 1.509× | 충족 |
| 512 | 384 | 1.319× | 1.349× | 미충족 |
| 512 | 768 | 1.504× | 1.513× | 충족 |

기준은 기존 Triton과 우리 커널의 직접 측정값이다. 원본 외부 커널 대비라는 의미가 아니다.
모든 wide shape 1.5배와 SOL90은 미달성이다. 숫자·job·원본 JSON:
[qualified_speedups.json](../runs/trimul_d256_bwd_sol90_stage2_20260923/qualified_speedups.json).

## 나머지 저장소와 서버 이동

| 저장소 | 정리 상태 |
|---|---|
| DataCooker | 최신 main과 MiniWorld branch 통합; 구형 docs_practices는 main 내 보관. 현재 runtime/API 문서 유지 |
| KmerFastAlign | 로컬 빌드 변경 3개를 main에 보존; 다른 머신에서는 native rebuild 필요 |
| FoldBench | 로컬 main으로 통합; 외부 BEAM-Labs upstream에는 push하지 않음 |
| StructCooker | 기존 gitlink의 main 사용; 소스 변경 없음 |
| 연구 engine 복제본 | 다섯 작업본의 HEAD가 canonical engine main 이력에 포함됨; 비교용 파일 유지 |
| 외부 참고 커널·CUTLASS | upstream revision 유지 |

FoldBench의 MiniWorld adapter와 target 선택은
[재현 patch](../libs/patches/foldbench-miniworld.patch)와
[기준 revision](../libs/patches/foldbench.json)으로 MiniWorld main에 포함했다.
DataCooker/FoldBench/KmerFastAlign은 부모에서 무시하는 로컬 저장소이므로
`--recurse-submodules`만으로 설치되지 않는다.
DataCooker의 과거 `gh-pages`는 생성된 사이트 배포 이력이므로 소스 main 통합에서 제외했다.

새 서버에서는 MiniWorld main을 clone하고 `git submodule update --init --recursive`로
정확한 team-gm/StructCooker gitlink를 복원한다. `pixi install -e cu128` 후
`pixi run -e cu128 engine-setup`으로 버전 pin과 필수 파일을 검사한다. 엔진은 PyPI 릴리스(`foldjet-engine==1.0.1`)이고
kernels wheel에 H100(sm_90) CUDA 커널이 들어 있어 H100에서는 첫 호출에 nvcc가 돌지 않는다. B200(sm_100) 커널도
foldjet-engine 1.0.0(= miniworld-engine 3.0.12)부터 wheel에 들어 있다.
절차와 소요 시간: [engine-prebuild](operations/engine-prebuild.md).
engine 1.x용 `apply_engine_audit_patches.py`는 역사 자료이며 main에는 자동 적용하지 않는다.

커널 개발에는 engine main을 별도로 clone해 사용한다. 연구 harness의 기존 절대경로와
PYTHONPATH는 새 서버 경로로 맞춰야 한다. source tree에 보존한 attention `.so`는 기록된
Python/PyTorch/SM90 ABI에 종속되며 일반 wheel에는 포함하지 않는다. 대상 환경에서 필요한
native rebuild 후 실제 import/dispatch, F+B, changed-input CUDA Graph, sanitizer와 같은
GPU의 baseline/candidate 시간을 다시 확인한다.

원래 백업 patch·index·파일 SHA는 `runs/repository_cleanup_20260927`에 남아 있다.
대형 profile, dataset, checkpoint, 환경 전체는 Git 통합 범위가 아니다.
2026-09-30: engine pin을 `627c089195bdc21b05150d2039098643024db760`로, team-gm gitlink를 `8444c58`로 올렸다.
여러 세션이 B200(sm_100a)에서 따로 개발하던 엔진 통합 5건을 engine main에 합친 커밋이다: TriMul(두 모듈,
D64-D512, 추론·학습), TriangleAttention(d_pair 128 추론·학습, 다른 폭 추론), Transition(n=4, D64-D512),
token DiT(추론·학습, CUDA + cuBLAS), OPM/PWA 학습. 새 경로는 모두 compute capability 10.0에서만 켜지므로
H100·A100 동작은 바뀌지 않는다. engine 의존성은 그대로라 pixi.lock은 커밋 해시만 바뀐다. B200 검증: 병합된
GPU 테스트 232 passed, CPU 테스트는 engine main 대비 새 실패 없음. 연구 캡슐(라운드 기록·원본 커널)은 main에
넣지 않고 engine 태그 `archive/research-*-20260930`으로 보존했다.
2026-09-30(정리): 최상위 폴더를 코드(`src` `configs` `tests` `libs` `scripts`), 문서(`docs`), 실행 결과(`runs`)로
줄였다. `tmp_kernel/`과 루트 보고서(`ENGINE_*`, `TRIMUL_*`)는 [docs/kernels](kernels/README.md),
이 문서(구 `REPOSITORIES.md`)는 `docs/repositories.md`, 더는 적용하지 않는 engine 1.x/2.1 patch는
[docs/archive/history/engine-patches](archive/history/engine-patches/README.md), `experiments/legacy_branches`는
`docs/archive/history/legacy-branches`, FoldBench 재현 patch는 `libs/patches`, `submits/`는 `scripts/slurm`으로 옮겼다.
`logs/` `outputs/` `eval_results/` `wandb/`는 git 밖의 결과물이라 `runs/` 아래 같은 이름으로 옮겼다.
문서 링크와 스크립트 기본 경로는 새 위치로 고쳤고, `runs/` 안의 기존 기록 경로는 바꾸지 않았다.
2026-09-30: engine pin을 `3ac2de00c7194447c36884432b414b48b999845d`로, team-gm gitlink를 `92435d0`로 올렸다. AdaptiveLayerNorm의 `ln_cond.weight`가 부모의 bf16 캐스팅 뒤에도 fp32로 남도록 고친 커밋이다(engine 2.0 통합 때 1.x patch가 빠진 회귀; bf16 DiT의 AdaLN gamma가 Adam 한 스텝으로 움직이지 못했다).
2026-10-01: engine pin을 `eaa08c42ccb721a358503bc7462c116cd8658b98`로, team-gm gitlink를 `8d93028`로 올렸다. 엔진의 `x = x + f(x)` 모듈(AugmentedAttentionPairBias, ConditionedTransition, TrianglePairAttention, BidirectionalTriangleAttention)이 이제 `x + f(x)`를 직접 반환한다. 호출 측이 `x + module(x)`로 계속 쓰면 residual이 두 번 더해지므로, team-gm DiT 블록·RoPE-SWA-AF3 블록과 여기의 `BiasOnlyTokenDiTBlock`을 연쇄 호출로 바꿨다(`BiasOnlyAttention`도 `x + f(x)`를 반환). update만 필요한 곳은 `ConditionedTransition.delta`를 쓴다. 변경 전후 블록 출력과 모든 gradient가 비트 단위로 같다.
2026-10-01: engine pin을 `84def490c559add7ca23f0315356c3aebf6e97ba`(engine main: 위 변경 + B200 TriangleAttention 마무리분)로, team-gm gitlink를 `exp/miniworld`의 `56c7c13`으로 올렸다. team-gm 서브모듈은 이제 `exp/miniworld` 브랜치를 따른다(`.gitmodules` `branch = exp/miniworld`); team-gm main은 MiniWorld가 쓰지 않는다.
2026-10-01: engine pin을 `4b326a701877f672a52a9034ba9a301cad316399`(engine main: B200 AF3 atom DiT 블록, bias-only token DiT 모듈 추가)로, team-gm gitlink를 `exp/miniworld`의 `af2bda7`로 올렸다. team-gm의 `DiffusionTransformerBlock`이 이제 엔진 `DiTBlock`의 하위 클래스라 B200·H100의 엔진 전용 경로(token DiT 학습·추론, 키 마스크 없는 AF3 atom DiT 블록)를 탄다. 체크포인트 키(`attention_pair_bias.*`)와 `block.attention_pair_bias`는 그대로다. 변경 전후 블록 출력과 모든 gradient가 비트 단위로 같다.
2026-10-01: engine pin을 `5d8bb030a33a6936ae36044a66863af9fa064974`(B200 SWA atom DiT 블록, AF3 atom DiT 키 마스크·임의 원자 수, AttentionPairBias B200, token DiT 헤드 구성)로, team-gm gitlink를 `exp/miniworld`의 `5e3e68e`(B200에서 SWA 원자 축을 128 배수로 패딩)로 올렸다. 학습 배치는 이미 4096 배수라 그대로이고, 추론은 team-gm이 패딩한 뒤 원래 길이로 잘라 돌려준다.
2026-10-01: team-gm gitlink를 `exp/miniworld`의 `2775dd5`로 올렸다. `af2bda7`이 state_dict 키를 `attention_pair_bias.*`로 바꿔 쓰면서 `named_parameters` 이름(`attention.*`)과 어긋났다. 그 결과 ModelEMA가 첫 epoch에서 KeyError로 멈췄고(team-gm token DiT를 쓰는 phase 2·3), param policy는 token DiT attention을 체크포인트에 없는 것으로 보고 재초기화한 뒤 학습 대상으로 남겼다. 이제 state_dict 키는 파라미터 이름(`attention.*`)과 같다. 옛 체크포인트의 `attention_pair_bias.*` 키는 `load_state_dict`(블록의 load pre-hook), EMA 로드, `apply_param_policy`(`upgrade_legacy_keys`)에서 읽힌다. 같은 커밋에서 distogram 스크립트의 synthetic 배치에 토큰마다 대표 원자(첫 원자)를 넣었다. 이전에는 `atom_is_rep`가 전부 False라 CB distogram loss가 0, gradient도 0이었다(`MW_SYNTH_DATA=1` 학습과 warmup).
2026-10-02: engine pin을 `75693b41422569e9d2a5e472adfd890493fffc3b`(engine main: token_pair_init 커널, FlashAttention-4 lse 저장, 배치 샘플 TriMul `MAX_BATCH`, B200 LayerNorm/RMSNorm PyTorch 정책 `b200_engine_triton`, RMSNorm dtype 수정)로, team-gm gitlink를 `exp/miniworld`의 `27dc853`(핀 갱신, B200 pointwise 정책, 전역 SWA opt-in)으로 올렸다. phase 2a v200 마이크로 스텝(B200, 컴파일, recycle 1~4 균등 평균)은 이전 핀 86.8 ms, 이 핀 82.6 ms(−4.8%)다. 같은 측정에서 엔진의 Triton norm 커널을 되살린 설정은 85.5 ms, 융합 token-pair init을 끈 설정은 82.3 ms로, 엔진 기본값이 가장 빠르거나 잡음 안에서 같다. 템플릿 임베더는 이 엔진에서 bf16 투영 융합과 템플릿 배치가 켜진다. 앞서 올린 임베더/템플릿/phase 2 변경(634a7e0까지)이 이 핀에서 처음 효과를 낸다.
2026-10-04: engine pin을 `509160719d059039a8d1b165f8c09ac809ea105c`(engine main: B200 창(32 x 128) atom 블록과 tcgen05 어텐션, 은닉 폭이 pair 폭의 2배인 한 방향 TriMul(템플릿 블록), 그래프 캡처 단위 가중치 pack 캐시, token DiT 어텐션 P 배리어 분리, Triton 어텐션 memory-efficient 경로의 작은 헤드 패딩)로, team-gm gitlink를 `exp/miniworld`의 `a134753`(핀 갱신)로 올렸다. 캐시 수정 전에는 CUDA 그래프를 캡처한 뒤 가중치가 바뀌면 재생이 캡처 시점 가중치로 계산했다(token DiT·bias-only DiT·넓은 폭 TriAttn·APB 경로). MiniWorld 학습(`src/`)은 그래프를 쓰지 않아 영향이 없었다. B200에서 이전 핀과 이 핀의 MiniWorld 테스트는 474 passed로 같고, 같은 2건(`test_engine_adaln_alignment` config6, `test_triton_backend_option` mini model)이 둘 다 실패한다. phase 2a v200 마이크로 스텝(컴파일, recycle 1~4 균등 평균, 각 2회)은 이전 핀 82.3/82.5 ms, 이 핀 83.0/83.1 ms다. 차이(+0.8%)는 그래프 재생이 이제 가중치 pack을 다시 계산하는 몫으로 본다.
2026-10-05: engine pin을 `135b796698080f39903706082e37aa06a830e888`(engine main: B200 학습 경로 전부가 bf16 활성값 위의 fp32 파라미터를 bf16 파라미터와 같은 커널·속도로 받고, 가중치 기울기를 반올림 없는 fp32로 돌려준다)로, team-gm gitlink를 `exp/miniworld`의 `731ec0c`(SWA atom 블록 게이트가 fp32 마스터 가중치를 받음, 핀 갱신)로 올렸다. 이 핀부터 v200 설정의 학습은 fp32 마스터 + bf16 autocast(`train.precision: bf16-mixed`)이고, 이전 방식은 `train.precision=native`다. phase 2a v200 전체 스텝 CUDA 그래프(recycle 1~4 평균)는 native 75.2 ms, bf16-mixed 76.5 ms다(`docs/phase2-b200-training-speed.md` 6절). B200 MiniWorld 테스트 479 passed, 46 skipped.

## 2026-10-13: team-gm 흡수와 환경변수의 config 이전

- **engine main `b7dd8462`**(원격 main `32c76bc9` smooth LDDT 위 커밋 6개): `miniworld_engine.architecture`(blocks, layers,
  diffusion, geometry), 스위치 약 65개를 `settings` 필드로 이전, 미사용 환경변수 삭제, 제거된 변수 경고,
  `rope_angles_bf16_compat`(수정 전 RoPE 각도로 학습한 체크포인트용).
- **MiniWorld main**: team-gm을 `miniworld.training`·`miniworld.diffusion`·`miniworld.modules`·`miniworld.utils` 등으로 흡수,
  `train.*` 옵션(`RunOptions`)과 `train.engine_settings`, ruff·pyright 게이트와 CI, 문서를 `docs/archive`로 정리.
  엔진 핀은 `b7dd8462`, `pixi.lock`을 다시 만들었다.
- 검증(B200): MiniWorld 전체 527 passed, 엔진 변경 테스트 통과(예외: 원격 main에서도 실패하는 `compile_wrap_coverage` 1건,
  변경 전부터 실패하던 `swa_dit_tf32` compile 1건). H100 전용 경로는 B200에서 skip되어 검증하지 못했다.
- 배선 점검(노드 2): phase 1 학습 스텝 recycle 4 — 2790 커널, wall 71.3 ms, GPU busy 53.7 ms; 엔진 51.6% /
  cuBLAS 23.2% / inductor 8.0%. Python에서의 Triton 직접 실행 0건.
- **기존 체크포인트 주의**: v2.0.0 phase 1·2a 체크포인트는 수정 전 RoPE 각도로 학습됐다. 이어서 학습하거나 평가할 때
  `train.engine_settings={rope_angles_bf16_compat: true}`가 필요하다([known-issues](known-issues.md)).
- 미커밋 작업이 있던 `team-gm` detached HEAD `b0ca024`(원격에 없는 커밋 4개)는 번들로 보존했다
  (`team-gm-b0ca024-unpushed-20261013.bundle`).

2026-10-20: engine 의존성을 git pin(`545b6850`)에서 PyPI 릴리스 `miniworld-engine==2.3.2`로 바꿨다. 2.3.2 wheel은 H100(sm_90)
커널 336개(CUDA 12.9·13.0 각 168개, 이 저장소의 SWA atom DiT·bias-only DiT 포함)를 미리 컴파일해 싣고, 커널은 include 그래프
기반 내용 키로 찾는다. 그래서 H100에서 `engine-prebuild`가 더는 필요 없다: 빈 캐시·CUTLASS 없음 상태에서
`prebuild_engine.py --mode all`의 26개 프로덕션 shape(추론 rung·학습 crop)이 컴파일 0건으로 돈다. 이 pin에는 545b6850 이후의
H100 TriMul D128~512 배치와 TriangleAttention 배치, OOM 대신 B 분할, bias-only DiT 증강별 pair bias도 들어 있다.

2026-10-21: engine pin을 `miniworld-engine==2.3.3`(PyPI)으로 올렸다. H100 TriangleAttention forward의 softmax offset 버그 수정(학습된
가중치에서 logit이 커지면 inf / NaN), ending-node pair bias 방향 옵션(`transposed_bias`), AF3 atom attention(`LocalDiTBlock(kv_norm,
key_window)`, CUDA 그래프 캡처 지원), token DiT 샘플별 pair bias(학습), local DiT QK-norm, (pointer, version) 캐시 동일성 검사가 들어
있다. wheel의 H100 커널 354개(CUDA 12.9·13.0)는 bias-only DiT의 fp32 / per-sample / hoist 경로까지 덮고, 이 저장소의 26개 프로덕션
shape는 빈 캐시·CUTLASS 없음에서 컴파일 0건으로 돈다.

2026-10-21: engine pin을 `miniworld-engine==2.3.4`로 올렸다. 커널은 2.3.3과 같고, wheel에 FoldForge가 쓰는 512폭 single attention 커널이 추가됐다.
2026-10-21: engine pin을 `miniworld-engine==2.3.5`로 올렸다. 커널은 2.3.4와 같고, wheel에 fp32 master 가중치용 단방향 TriMul 학습 backward(`MASTER_FP32=1`, pdall이 쓰는 경로)가 추가됐다.
2026-10-21: engine pin을 `miniworld-engine==2.3.6`으로 올렸다. H100에서 hidden이 pair 폭의 2배인 단방향 TriMul(템플릿 블록, 이 저장소의 템플릿 임베더 포함)이 PyTorch 대신 CUDA 커널로 돈다(추론·학습). ESMFold2 atom 블록(추론)도 추가됐다.
