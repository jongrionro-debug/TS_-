# 최종 발표 실험 (5조)

최종 발표·리포트에 쓴 추가 실험 코드다. 1~13주만 쓰며 test(14~16주)는 열지 않는다. test 결과는 [최종 평가](../outputs/final/final.md)를 그대로 인용한다. 결과는 [outputs/presentation](../outputs/presentation/)에 있다.

## 무엇을 하나

- 요청 단위: 같은 튜닝 예산으로 B+시간대·요일(B_T), 세션 이력 길이 K=1·5·10 조건을 추가 비교한다. 기존 A/L/B/C 선택 모델을 다시 학습해 validation 재현을 확인한다.
- 서빙(10분 총수요): 10분 구간에 시작한 요청의 completion 합을 예측 시점(구간 시작)에 직접 예측한다. 과거 구간 값은 예측 시점에 끝난 요청만 안다고 둔다. 직전 값·이동평균·계절 naive·ETS·ARIMA+Fourier·LightGBM(원 척도, 최근 수준 대비 척도)을 비교한다. 1~9주 학습, 10주 조기 종료·튜닝, 1~10주 재학습, 11~13주 평가.
- 요청 예측 합산과 직접 예측 비교, 세션 간 잔차 상관, 용량 계획(서버 1대 = 출력 50 tok/s, 10분 30,000토큰, 켜는 대수 = ceil(P90/30,000)).

## 실행 순서

저장소 루트에서 분석 의존성(`lightgbm`, `pandas`, `pyarrow`, `statsmodels`)이 있는 Python으로 실행한다. 중간 산출물(요청 단위 parquet)은 저장소 밖에 둔다.

```bash
P=freeinference/presentation
# 1. 데이터가 있는 컴퓨터: 정수 코드 요청표·A/L/B/C 특징·validation 예측 내보내기
FREEINFERENCE_DATA_DIR=~/data/freeinference/bb26cf7 TS_OUT=work/mac_out python $P/mac_export.py
# 2. 요청 단위 모델과 추가 조건 (lightgbm 필요)
python $P/cloud_models.py work/mac_out work/cm_out
# 3. 10분 총수요 직접 예측
python $P/agg.py work/mac_out work/agg_out
python $P/agg_rel.py work/mac_out work/agg_out
# 4. 요청 합산·독립성·용량
python $P/agg2.py work/cm_out work/agg_out work/mac_out
# 5. 그림과 목업 데이터
python $P/charts1.py work/agg_out work/mac_out work/figs
python $P/charts2.py work/agg_out work/figs
python $P/cap_data.py work/agg_out work/cap_data.json
python $P/dev_data.py work/cm_out work/mac_out work/dev_data.json
python $P/mockup/build.py work/cap_data.json work/dev_data.json work/mockup
# 6. 발표 자료 (python-pptx, 중간 발표 .pptx를 테마로 사용)
python $P/deck/render_mockups.py work work/dev_data.json work/shots
TEMPLATE=<중간 발표.pptx> RES=work/agg_out SHOT=work/shots python $P/deck/build_deck.py
```

- `reference_selection.py`의 선택 설정·기준 지표는 [models.json](../outputs/models/models.json)의 선택 결과다. 재현 확인 결과는 `reproduction.json`에 있다.
- ETS·ARIMA는 직전 구간 값을 다 안다고 가정해 약간 유리하다. LightGBM과 직전 값은 예측 시점에 끝난 요청만 쓴다.
- `dev_data.json`과 개발자 목업 `cli.html`은 요청 단위 값을 담으므로 저장소에 두지 않는다. 운영자 목업 `hive.html`은 10분 집계만 담는다.
- 발표 자료의 목업 그림은 HTML 목업을 matplotlib로 다시 그린 것이다.
