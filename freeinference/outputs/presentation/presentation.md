# 최종 발표 실험 결과 (validation 11~13주)

[코드와 실행 순서](../../presentation/README.md). 모든 수치는 같은 폴더의 JSON에서 왔다. test(14~16주) 결과는 [최종 평가](../final/final.md)를 인용한다.

## 요청 단위 (mean pinball, 낮을수록 좋음)

[request_results.json](request_results.json): fixed 137.60, previous_completion 192.01, session_mean 130.17, A 128.92, L 125.59, B 116.53, C 116.07, B+시간대·요일 116.36, 세션 이력 K=1 119.24, K=5 115.92, K=10 115.00. 세션 bootstrap 2,000회 CI 포함. 선택 모델 재학습 재현은 [reproduction.json](reproduction.json).

## 10분 총수요 직접 예측 (WAPE)

[agg_results.json](agg_results.json), [agg_rel_results.json](agg_rel_results.json): LightGBM(최근 수준 대비) 0.349, 직전 값 0.393, 도착 수×평균 0.405, ARIMA(2,0,1)+Fourier 0.407, LightGBM(원 척도) 0.412, 1시간 이동평균 0.416, ETS 0.442, 하루 이동평균 0.499, 계절 naive 하루 0.702·일주일 0.729.

## 요청 합산·독립성·용량

- [agg2_results.json](agg2_results.json): 세션 간 B 잔차 평균 상관 0.063(순열 귀무 95% 구간 밖), 독립 가정 대비 구간 분산 23.2배.
- [capacity_summary.json](capacity_summary.json): 서버 1대 = 10분 30,000토큰. 정적 13대 6,552 서버·시간, LightGBM P90 계획 1,616.5(부족 구간 4.9%), 사후 최소 1,149. 부족 5% 기준 LightGBM 1,638, 직전 값 1,957, ETS 2,116.
- 그림: [figs/](figs/). 운영자 목업: [mockup/hive.html](mockup/hive.html)(10분 집계만 포함). [cap_data.json](cap_data.json)은 목업용 10분 실측·예측 계열이다.
