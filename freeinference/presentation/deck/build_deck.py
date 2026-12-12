"""5-minute final deck (final results only). Numbers come from the result JSON files."""
import json, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lib import *
ROOT = Path(__file__).resolve().parents[3]

RES = Path(os.environ.get("RES", ROOT / "freeinference/outputs/presentation"))
FIG = Path(os.environ.get("FIG", ROOT / "freeinference/outputs/presentation/figs"))
SHOT = Path(os.environ.get("SHOT", "shots"))
TEMPLATE = os.environ["TEMPLATE"]  # midterm deck .pptx used for its theme
AG = json.load(open(RES / "agg_results.json"))["windows"]["10"]["models"]
REL = json.load(open(RES / "agg_rel_results.json"))
A2 = json.load(open(RES / "agg2_results.json"))
CAPS = json.load(open(RES / "capacity_summary.json"))
FINAL = json.load(open(os.environ.get("FINAL", ROOT / "freeinference/outputs/final/final.json")))
RR = json.load(open(RES / "request_results.json"))
M = RR["metrics"]["overall"]["metrics"]
pin = lambda c: M[c]["request"]["mean_pinball"]
TM = FINAL["test"]["metrics"]["overall"]["metrics"]
tpin = lambda c: TM[c]["request"]["mean_pinball"]
ind, why, rs = A2["independence"], A2["why"], A2["request_sum"]
P90 = CAPS["relative_P90"]; ST = CAPS["static"]["server_hours"]
hours = int(P90["server_hours"] + .5)

d = Deck(TEMPLATE)

# 0 title
s = d.slide(None, page=False)
d.text(s, ["LLM 출력 토큰 수요 예측", "개인 요청부터 서버 용량까지"], .5, .5, 8.98, 1.4, 32, bold=True)
d.text(s, "요청 하나의 토큰과 10분 총수요를 시계열로 예측하고, 두 제품으로 연결했습니다", .5, 2.2, 8.6, .5, 16, color=SUB)
d.text(s, "시계열 데이터 분석 및 실습 · 5조", .5, 4.1, 8.6, .35, 13)
d.text(s, "Lee Junsang · Seo Dael · Roh Jonghyeon · Lim Jihun", .5, 4.5, 8.6, .35, 13)
d.notes(s, "10초\n안녕하세요, 5조입니다. LLM이 쓸 출력 토큰을 예측하고, 그 예측을 개발자와 운영자가 쓰는 두 제품으로 만든 과정을 5분 안에 말씀드리겠습니다.")

# 1 problem
s = d.slide("토큰은 보내기 전엔 모른다: 두 사람이 이 숫자를 원한다", "문제")
for i, (who, q, unit) in enumerate([("개발자", "이 요청이 토큰을 얼마나 쓸까?\n비용과 대기 시간이 궁금하다", "요청 하나의 출력 토큰"),
                                     ("운영자", "다음 10분에 서버 몇 대를 켜야 할까?\n모자라면 느려지고, 남으면 돈 낭비", "10분 동안의 출력 토큰 합계")]):
    x = .6 + i * 4.5
    d.box(s, x, 1.3, 4.1, 2.7)
    d.text(s, who, x + .2, 1.45, 3.7, .45, 20, bold=True, color=ACC)
    d.text(s, q.split("\n"), x + .2, 2.0, 3.7, 1.1, 15)
    d.text(s, [[("예측 대상  ", {"color": SUB, "size": 12}), (unit, {"bold": True, "size": 14})]], x + .2, 3.35, 3.7, .45, 14)
d.text(s, "둘 다 P10 · P50 · P90 범위로 예측합니다. 운영자는 '넉넉하게 잡으면 얼마'(P90)가 필요하기 때문입니다.", .6, 4.35, 8.8, .4, 13, color=SUB)
d.notes(s, "30초\nLLM이 요청마다 내놓을 출력 토큰은 보내기 전에는 모릅니다. 그런데 두 사람에게는 이 숫자가 꼭 필요합니다. 개발자는 지금 보내는 요청이 얼마나 비쌀지 알고 싶고, 운영자는 다음 10분에 서버를 몇 대 켜야 할지 알고 싶습니다. 그래서 요청 하나의 토큰과 10분 동안의 토큰 합계, 두 가지를 예측했습니다. 점 하나가 아니라 P10, P50, P90 범위로 예측했는데, 운영자에게는 넉넉하게 잡은 값인 P90이 필요하기 때문입니다.")

# 2 data
s = d.slide("데이터: 코딩 에이전트 요청 72만 건, 시간 순서로 나눔", "데이터")
rows = [["구간", "주차", "용도"], ["학습", "1~9주", "모델 학습"], ["홀드아웃", "10주", "튜닝·조기 종료"], ["검증", "11~13주", "모델 비교·선택"], ["최종 테스트", "14~16주", "한 번만 평가"]]
d.table(s, rows, .6, 1.25, [1.4, 1.1, 1.6], rowh=.42, size=13, align=[PP_ALIGN.LEFT] * 3)
d.text(s, ["FreeInference agentic trace (Hugging Face 공개)", "1~13주 727,503 요청 · 테스트 494,598 요청",
           f"상위 10% 요청이 전체 토큰의 {100 * why['share_tokens_top10pct_requests']:.0f}%", "요청은 세션(에이전트 작업 한 건)으로 이어짐"], .6, 3.5, 4.2, 1.4, 12, spacing=4)
d.image(s, str(FIG / "fig_weekly.png"), 5.0, 1.15, w=4.5)
d.notes(s, f"40초\n데이터는 Hugging Face에 공개된 FreeInference 트레이스입니다. 코딩 에이전트가 LLM 게이트웨이로 보낸 요청 기록이고, 1주부터 13주까지 72만 7천 건을 썼습니다. 미래 정보가 섞이지 않도록 시간 순서로 나눠서, 1~9주로 학습하고 10주로 튜닝, 11~13주로 모델을 비교했고, 14~16주는 마지막에 딱 한 번만 테스트했습니다. 두 가지 특징이 있는데, 상위 10% 요청이 토큰의 {100 * why['share_tokens_top10pct_requests']:.0f}%를 낼 만큼 꼬리가 길고, 오른쪽 그래프처럼 주가 갈수록 트래픽이 빠르게 늘었습니다.")

# 3 features
s = d.slide("피처: 예측 시점에 알 수 있는 정보만, 단계적으로 쌓기", "피처 엔지니어링")
d.text(s, "개인 (요청 단위)", .6, 1.1, 4.2, .4, 16, bold=True, color=ACC)
rows = [["묶음", "들어간 정보"], ["A", "지금 요청: 입력 토큰, 모델"], ["L", "A + 직전 요청의 출력 (lag 1)"], ["B", "L + 세션 상태: 단계, lag 3개,\nEWMA, 직전 도구 호출 결과"], ["C", "B + 계정 이력, 전체 부하"]]
d.table(s, rows, .6, 1.55, [.6, 3.6], rowh=.48, size=12, align=[PP_ALIGN.LEFT] * 2)
d.text(s, "서빙 (10분 총수요)", 5.2, 1.1, 4.2, .4, 16, bold=True, color=ACC)
d.text(s, ["lag: 직전 1~6칸 합계 (끝난 요청만)", "계절성: 하루 전 · 일주일 전 같은 시각", "도착: 직전 요청 수, 새 세션 수", "달력: 시각, 요일, 주말"], 5.2, 1.6, 4.2, 1.5, 13, spacing=6)
d.box(s, 5.2, 3.25, 4.2, 1.35)
d.text(s, [[("핵심: 최근 수준 대비 비율", {"bold": True})], "목표값과 lag를 '최근 6칸 평균의 몇 배인가'로 바꿔, 처음 보는 높은 수준에서도 트리가 따라가게 함"], 5.35, 3.32, 3.95, 1.25, 12)
d.notes(s, "40초\n피처는 예측하는 순간에 실제로 알 수 있는 정보만 썼습니다. 개인 쪽은 A, L, B, C로 단계적으로 쌓았습니다. A는 지금 요청 정보만, L은 직전 요청의 출력을 더하고, B는 세션 상태, 즉 에이전트가 몇 번째 단계인지, 최근 출력의 이동평균, 직전에 어떤 도구를 썼는지를 더했습니다. 서빙 쪽은 10분 합계 시계열에 lag, 하루 전과 일주일 전 계절성, 도착 요청 수, 시각을 넣었습니다. 여기서 가장 중요한 엔지니어링은 '최근 수준 대비 비율'입니다. 트래픽이 계속 늘어서 트리 모델이 처음 보는 큰 값을 못 따라갔는데, 최근 평균의 몇 배인지로 바꾸니 해결됐습니다.")

# 4 individual models
s = d.slide("개인: 세션 상태를 넣은 B를 선택", "모델 비교 · 개인")
rows = [["모델 (LightGBM 분위수 회귀)", "검증", "테스트"], ["고정값 (학습 기간 분위수)", f"{pin('fixed'):.1f}", f"{tpin('fixed'):.1f}"],
        ["A  지금 요청만", f"{pin('A'):.1f}", f"{tpin('A'):.1f}"], ["L  + 직전 출력", f"{pin('L'):.1f}", f"{tpin('L'):.1f}"],
        ["B  + 세션 상태  ← 선택", f"{pin('B'):.1f}", f"{tpin('B'):.1f}"], ["C  + 계정·부하", f"{pin('C'):.1f}", f"{tpin('C'):.1f}"]]
d.table(s, rows, .6, 1.2, [4.3, 1.2, 1.2], rowh=.44, size=14, hl_rows=(4,))
d.text(s, "평균 pinball loss, 낮을수록 좋음 · 검증 11~13주, 테스트 14~16주", .6, 3.95, 6.7, .3, 11, color=SUB)
d.box(s, 7.45, 1.2, 2.05, 2.65)
d.text(s, [[("L → B", {"bold": True, "size": 15})], [(f"{pin('B') - pin('L'):+.1f}", {"bold": True, "size": 26, "color": ACC})], "가장 큰 개선", [("B → C", {"bold": True, "size": 15})], [(f"{pin('C') - pin('B'):+.1f}", {"bold": True, "size": 20, "color": SUB})], "거의 같음"], 7.55, 1.3, 1.85, 2.5, 12, align=PP_ALIGN.CENTER)
d.text(s, "테스트에서도 B가 L보다 11.1 낮음 (95% 신뢰구간 −11.6 ~ −10.6). 더 복잡한 C는 이득이 1% 안팎이라 단순한 B를 골랐습니다.", .6, 4.35, 8.9, .5, 13)
d.notes(s, f"45초\n요청 하나를 예측할 때는 모두 LightGBM 분위수 회귀를 썼고, 점수는 pinball loss로 낮을수록 좋습니다. 지금 요청만 본 A가 {pin('A'):.1f}, 직전 출력을 더한 L이 {pin('L'):.1f}, 세션 상태를 더한 B가 {pin('B'):.1f}로 가장 크게 좋아졌습니다. 에이전트가 지금 어느 단계에 있고 직전에 무슨 도구를 썼는지가 다음 답의 길이를 가장 잘 알려준다는 뜻입니다. 계정 이력과 부하까지 넣은 C는 거의 차이가 없어서 단순한 B를 골랐습니다. 14~16주 테스트에서도 순서가 그대로였고, B가 L보다 11.1 낮았습니다.")

# 5 serving models
s = d.slide("서빙: 요청을 더하지 않고, 10분 합계를 직접 예측", "모델 비교 · 서빙")
lv = AG["last_value (known part)"]["wape"]; rel = REL["10"]["wape"]
names = [("계절 나이브 (하루 전)", "seasonal_naive_day"), ("ETS", "ETS"), ("ARIMA + 푸리에", "ARIMA"), ("직전 값", "last_value (known part)")]
def wape(key):
    for k, v in AG.items():
        if k.lower().startswith(key.lower()): return v["wape"]
    return None
rows = [["모델", "WAPE"]]
for lab, key in names:
    w = wape(key); rows.append([lab, f"{w:.2f}" if w is not None else "—"])
rows.append(["LightGBM (최근 수준 대비)  ← 선택", f"{rel:.2f}"])
d.table(s, rows, .6, 1.2, [3.6, 1.0], rowh=.42, size=14, hl_rows=(len(rows) - 1,))
d.text(s, "검증 11~13주 · P50의 절대오차 합 ÷ 실제 합, 낮을수록 좋음", .6, 3.85, 4.6, .3, 11, color=SUB)
d.box(s, 5.55, 1.2, 3.95, 2.95)
rb = rs["B"]["sum_of_means (independent sessions)"]
d.text(s, [[("요청 예측을 더하면 안 되는 이유", {"bold": True, "size": 15})],
           "더하려면 그 10분에 올 요청을 미리 알아야 함",
           f"세션 간 오차 상관 {ind['mean_cross_session_correlation']:.2f}: 작아도 모이면 분산이 독립 가정의 {ind['variance_ratio_observed_vs_independent_requests']:.0f}배",
           f"그래서 독립으로 더한 80% 구간은 실제의 {100 * rb['coverage_80']:.0f}%만 담음"], 5.7, 1.3, 3.7, 2.8, 12, spacing=6)
d.text(s, f"최종 모델의 80% 구간은 실제 값의 {100 * REL['10']['coverage_80']:.0f}%를 담아, P90을 그대로 서버 계획에 쓸 수 있었습니다.", .6, 4.35, 8.9, .45, 13)
d.notes(s, f"45초\n서빙 쪽은 처음에 요청별 예측을 더해 봤는데 잘 안 됐습니다. 더하려면 그 10분에 어떤 요청이 들어올지 미리 알아야 하고, 세션끼리 오차가 조금씩 같이 움직여서, 상관은 {ind['mean_cross_session_correlation']:.2f}로 작지만 모이면 분산이 독립 가정의 {ind['variance_ratio_observed_vs_independent_requests']:.0f}배가 됩니다. 그래서 독립으로 더한 범위는 실제 값의 {100 * rb['coverage_80']:.0f}%만 담았습니다. 대신 10분 합계를 하나의 시계열로 보고 직접 예측했습니다. 왼쪽 표처럼 계절 나이브, ETS, ARIMA, 직전 값보다 최근 수준 대비 LightGBM이 WAPE {rel:.2f}로 가장 좋았고, 80% 구간도 실제의 {100 * REL['10']['coverage_80']:.0f}%를 담아 믿을 만했습니다.")

# 6 final choice & capacity
s = d.slide("최종 선택: P90만큼 서버를 켜면 서버·시간 75% 절약", "최종 선택과 효과")
d.image(s, str(FIG / "fig_capacity.png"), .45, 1.1, w=5.3)
kp = [(f"{hours:,}", f"서버·시간 (13대 고정 {ST:,.0f})"), (f"{100 * (1 - hours / ST):.0f}%", "절약"), (f"{P90['short_pct']:.1f}%", "모자랐던 10분")]
for i, (v, lab) in enumerate(kp):
    y = 1.15 + i * 1.05
    d.text(s, v, 6.05, y, 3.4, .55, 28, bold=True, color=ACC)
    d.text(s, lab, 6.05, y + .55, 3.4, .35, 12, color=SUB)
d.text(s, "개인: LightGBM B · 서빙: 최근 수준 대비 LightGBM", 6.05, 4.3, 3.5, .3, 11, bold=True)
d.text(s, "서버 1대 = 초당 50토큰 가정 · 켜는 대수 = 올림(P90 ÷ 3만) · 검증 3주", .45, 4.75, 9, .3, 10, color=SUB)
d.notes(s, f"40초\n그래서 최종적으로 개인은 LightGBM B, 서빙은 최근 수준 대비 LightGBM을 골랐습니다. 서빙 예측을 실제 서버 대수로 바꿔 봤습니다. 서버 한 대가 초당 50토큰을 처리한다고 가정하고, 10분마다 P90 예측을 3만으로 나눠 올림한 만큼만 켰습니다. 학습 기간 최대치에 맞춰 13대를 계속 켜 두면 3주에 {ST:,.0f} 서버·시간인데, 우리 방식은 {hours:,}로 75%를 줄였고, 용량이 모자랐던 10분은 {P90['short_pct']:.1f}%였습니다. 같은 5% 기준에서 직전 값은 {CAPS['직전 값']['server_hours_at_5pct']:,.0f}, 우리 모델은 {CAPS['LightGBM 직접 예측 (상대 수준)']['server_hours_at_5pct']:,.0f}이 필요해서, 예측이 정확할수록 서버를 덜 씁니다.")

# 7 product 1
s = d.slide("제품 1 · 개발자: 터미널 오른쪽 아래에 토큰 예측 한 줄", "제품")
d.image(s, str(SHOT / "cli.png"), .45, 1.05, h=3.95)
d.text(s, [[("쓰는 모델", {"bold": True, "color": ACC})], "요청 단위 LightGBM B", "",
           [("보여 주는 것", {"bold": True, "color": ACC})], "이번 프롬프트의 예상 토큰과 비용", "작업이 진행되면 남은 요청 예측을 갱신", "끝나면 예측과 실제를 비교"], 5.75, 1.15, 3.8, 3.6, 13, spacing=3)
d.notes(s, "25초\n첫 번째 제품은 개발자용입니다. 에이전트 CLI를 쓰면 오른쪽 아래 한 줄에 이번 프롬프트가 쓸 토큰과 비용이 뜹니다. 작업 줄이 하나씩 끝날 때마다 세션 상태가 바뀌니 B 모델이 남은 요청을 다시 예측해서 숫자를 갱신하고, 끝나면 예측과 실제를 비교해 줍니다. 화면의 토큰 값은 검증 기간 실제 세션입니다.")

# 8 product 2
s = d.slide("제품 2 · 운영자: 서버 13대를 벌집 하나로", "제품")
d.image(s, str(SHOT / "hive.png"), .45, 1.05, h=3.95)
d.text(s, [[("쓰는 모델", {"bold": True, "color": ACC})], "10분 총수요 LightGBM", "",
           [("보여 주는 것", {"bold": True, "color": ACC})], "육각형 하나 = 서버 한 대", "색 = 부하 (여유·보통·바쁨·부족)", "점선 = 다음 10분에 켜는 서버", "맨 위: 다음 10분에 필요한 대수"], 6.2, 1.15, 3.4, 3.6, 13, spacing=3)
d.notes(s, "25초\n두 번째는 운영자용 콘솔입니다. 서버 한 대가 육각형 하나이고, 색이 부하를 보여 줍니다. 점선은 다음 10분에 새로 켜는 서버입니다. 맨 위에는 시계열 예측이 '다음 10분은 서버 9대면 돼요, 2대 더 켜세요'처럼 한 줄로 알려 줍니다. 아래 숫자가 앞에서 본 3주 결과입니다.")

# 9 wrap-up
s = d.slide("정리와 한계", "마무리")
d.text(s, [[("개인", {"bold": True, "color": ACC}), ("  세션 상태가 다음 답 길이를 가장 잘 알려 준다 → LightGBM B, 테스트에서도 확인", {})],
           [("서빙", {"bold": True, "color": ACC}), ("  세션은 독립이 아니다 → 10분 합계를 직접 예측, WAPE 0.35", {})],
           [("효과", {"bold": True, "color": ACC}), (f"  P90만큼 켜면 서버·시간 75% 절약, 모자란 10분 {P90['short_pct']:.1f}%", {})]], .6, 1.15, 8.9, 1.6, 15, spacing=10)
d.text(s, [[("한계", {"bold": True})], "· 서버 처리량은 가정값 (바꾸면 대수는 달라져도 모델 순위는 같음)", "· 서빙 모델은 검증 기간 기준, 서버를 켜는 데 걸리는 시간은 넣지 않음",
           "· 코딩 에이전트 트래픽 하나의 데이터"], .6, 3.0, 8.9, 1.5, 12, color=SUB, spacing=3)
d.text(s, "코드: github.com/jongrionro-debug/TS_-", .6, 4.75, 8.9, .3, 11, color=SUB)
d.notes(s, "15초\n정리하면, 개인 예측은 세션 상태가 핵심이었고, 서빙은 세션이 독립이 아니라서 합계를 직접 예측했고, 그 결과 서버·시간을 75% 줄일 수 있었습니다. 처리량은 가정값이고 서빙 결과는 검증 기간 기준이라는 한계가 있습니다. 감사합니다.")

out = os.environ.get("OUT", "시계열_최종발표_5분_5조.pptx")
d.save(out); print("saved", out, d.n)
