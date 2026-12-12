# 에이전트 세션 상태로 LLM 출력 토큰 수요 예측

시계열 데이터 분석 및 실습 과목 프로젝트(Group 5). FreeInference agentic trace에서 **LLM 요청이 시작될 때 그 요청의 completion 토큰 P10/P50/P90을 예측**하고, 세션 상태가 현재 요청 정보·직전 출력 lag 이상으로 기여하는지 검증한다. 요청별 예측은 10분 출력 토큰 수요 뷰로 모아 보인다.

현재 상태: 1~13주 데이터 감사·EDA·A/L/B 특징·기준선 4종과 LightGBM validation 비교·세션 bootstrap CI까지 구현·실행했다. [주 지표 B−L CI](freeinference/outputs/models/models.md)는 validation 개선을 보였으며 최종 test(14~16주) 1회 평가에서 B−L 개선을 확인했다([최종 평가](freeinference/outputs/final/final.md)). 최종 발표용 10분 총수요 직접 예측·용량 계획은 [최종 발표 실험](freeinference/presentation/README.md)에 있다. 현재 입력 기반 연결과 엄격 완료 시각 조건을 적용한다. 연구 정의·시점 계약·평가는 [docs/project.md](docs/project.md), 결정 이유는 [ADR 0005](docs/adr/0005-freeinference-agentic-trace.md).

```
요청 i (세션 S, step k)      start_ms ──────────── end_ms
  예측 시점 = start_ms        특징: 현재 요청 정보 + end_j < start_i 인 과거 요청·tool 결과
  출력 = completion P10/P50/P90
        │
        ▼ start_ms 기준 10분 구간으로 합산
10분 시계열    [00:00) 입력합·출력합  [00:10) ...  [00:20) ...
```

## 작업 방식

Issue → geass(Codex 구현 → 고정 검증 → Claude 검수) → PR → 사람이 병합. 절차는 [workflow.md](docs/workflow.md), 규칙은 [AGENTS.md](AGENTS.md).

## 데이터 감사 재현

고정 revision의 준비된 `release/`와 `REVISION` 파일을 `FREEINFERENCE_DATA_DIR`에 둔다(기본 `data/freeinference`). `pip install -r requirements.txt`로 의존성을 설치한 뒤 `python -m freeinference.audit`를 실행한다. [감사 결과](freeinference/outputs/audit/audit.md)는 train·validation만 다루며 test 주차와 test 시점 요청은 로더가 기본 거부한다. `block_ids`는 읽지 않는다.

## 10분 집계와 EDA 재현

같은 준비 데이터와 의존성으로 `python -m freeinference.eda`를 실행한다. [EDA 결과](freeinference/outputs/eda/eda.md)에 train·validation별 표, 생성 그림과 실행 revision이 기록된다.

## A·L·B 특징 생성 재현

같은 준비 데이터와 의존성으로 `python -m freeinference.features`를 실행한다. [집계 산출물](freeinference/outputs/features/features.json)에 1~13주의 생성 시간·행 수·특징별 결측률이 기록된다. 특징 정의·결측 규칙·4절 항목 대조표는 [project.md](docs/project.md)에 있으며, 요청별 특징은 `build_features` API로 반환한다. 특징 생성 명령은 C·분할·학습·평가를 포함하지 않는다.

## 기준선 validation 평가 재현

준비된 1~13주 데이터만 사용한다. Ubuntu 분석 환경에서는 다음과 같이 실행한다.

```sh
FREEINFERENCE_DATA_DIR=~/data/freeinference/bb26cf7 OPENBLAS_NUM_THREADS=1 ~/.venvs/ts-freeinference/bin/python -m freeinference.evaluate
```

[기준선 보고서](freeinference/outputs/baselines/baselines.md)와 [집계 JSON](freeinference/outputs/baselines/baselines.json)을 생성한다. 1~10주 train 정답의 종료 경계 마스크로 기준선 4종을 맞추고, 11~13주 validation의 요청·세션 가중 지표와 fixed 대비 세션 bootstrap 95% CI(B=2000, seed=20261109)를 기록한다. 분할·holdout·대체 규칙과 재사용 API는 [project.md 4·5절](docs/project.md)을 따른다. 명령·환경·소요 시간·소스 해시는 JSON에 기록한다. 요청별 값·식별자를 내보내지 않으며 test는 로더가 거부한다. 실제 데이터 평가는 아래 검증 명령에 포함하지 않는다.

## A·L·B LightGBM validation 비교 재현

`requirements.txt`의 `lightgbm==4.7.0`을 포함한 분석 의존성을 설치한다. 지정 Ubuntu venv에서도 같은 버전을 확인했다. 준비된 1~13주 데이터로 실행한다.

```sh
FREEINFERENCE_DATA_DIR=~/data/freeinference/bb26cf7 OPENBLAS_NUM_THREADS=1 ~/.venvs/ts-freeinference/bin/python -m freeinference.models
```

[모델 보고서](freeinference/outputs/models/models.md)와 [집계 JSON](freeinference/outputs/models/models.json)에 기준선 4종·A/L/B의 validation 지표, 주 비교 B−L 및 보조 비교의 세션 bootstrap 95% CI, 선택 설정·반복 수·중요도·교차 비율·실행 환경을 기록한다. 각 분위수는 동일한 고정 격자의 원척도·`log1p` 후보를 1~9주 fit/10주 holdout의 원척도 pinball로 선택하고 1~10주 train_target으로 재학습한다. validation 정답은 선택에 쓰지 않는다. 주 판정은 요청 가중 mean pinball B−L CI 상한 < 0일 때 validation 개선이며, test 결론으로 확대하지 않는다. 범주·결측·분할 계약은 [project.md 4·5절](docs/project.md)을 따른다. 요청별 값·식별자는 저장하지 않으며, 실데이터 실행은 아래 검증에 포함하지 않는다.

## 10분 출력 토큰 수요 뷰 재현

같은 1~13주 데이터와 분석 환경에서 `OPENBLAS_NUM_THREADS=1 python -m freeinference.demand`를 실행한다. `FREEINFERENCE_DATA_DIR`은 준비된 데이터 위치를 가리킨다. [수요 뷰](freeinference/outputs/demand/demand.md)는 validation 요청 시작 기준 현재 추정과 일 블록 bootstrap을 기록한다.

## 최종 test 1회 평가 재현

최종 test(14~16주)는 #48에서 사용자 승인 후 1회 실행했다. 같은 revision의 1~13주와 14~16주 `manifest.json`·`processed/`를 별도 폴더에 두고, Hugging Face LFS sha256으로 만든 `expected_sha256.json`을 함께 둔다. `FREEINFERENCE_FINAL_DATA_DIR`이 그 폴더를 가리키게 하고 `OPENBLAS_NUM_THREADS=1 python -m freeinference.final`을 실행한다. [최종 평가](freeinference/outputs/final/final.md)와 [집계 JSON](freeinference/outputs/final/final.json)이 이미 있으면 실행을 거부한다. test 재평가는 하지 않는다.

## 최종 발표 실험 재현

10분 총수요 직접 예측, 요청 합산 비교, 용량 계획, 목업·발표 자료 생성은 [freeinference/presentation](freeinference/presentation/README.md)의 실행 순서를 따른다. 1~13주만 쓰며 결과는 [outputs/presentation](freeinference/outputs/presentation/presentation.md)에 있다.

## 검증

```sh
python3 scripts/verify.py
python3 -m unittest discover -s tests
```

같은 명령이 [.harness/verify.toml](.harness/verify.toml)과 CI에서 실행된다. 원본 trace는 `data/`(Git 제외)에 두며 커밋하지 않는다.

## 이전 연구

WildChat 현재 프롬프트 응답 길이 예측(사용자 분리 재검증·최종 test 1회 완료)과 BurstGPT EDA는 태그 `wildchat-final`에 보존한다. 미병합 탐색 브랜치(H1·교차 대화·Alfredo P0)는 원격 브랜치로 남아 있다.

## 문서

[문서 안내](docs/README.md) · [현재 프로젝트](docs/project.md) · [작업 절차](docs/workflow.md) · [결정 기록](docs/adr/README.md)
