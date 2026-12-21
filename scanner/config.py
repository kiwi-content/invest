"""조건을 바꾸려면 이 파일의 숫자만 고치면 됩니다. 스캔과 백테스트가 같은 값을 씁니다."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    # 거래가 활발한 종목만
    min_price: float = 10.0            # 최소 주가 (달러)
    min_dollar_volume: float = 10e6    # 20일 평균 거래대금 (달러)

    # 상승 추세: 종가 > 200일선, 50일선 > 200일선, 200일선이 20일 전보다 높음
    sma_fast: int = 20
    sma_mid: int = 50
    sma_long: int = 200
    slope_days: int = 20

    # 눌림목: 최근 3일 안에 20일선을 건드렸고, 종가는 50일선 위
    touch_days: int = 3
    mid_tolerance: float = 0.01        # 50일선을 1%까지 이탈해도 허용
    swing_days: int = 60               # 전고점을 찾는 기간
    min_high_age: int = 3              # 전고점 이후 최소 거래일
    min_pullback: float = 0.04         # 전고점 대비 하락폭 (최소)
    max_pullback: float = 0.18         # 전고점 대비 하락폭 (최대)
    shock_days: int = 10
    max_one_day_drop: float = 0.08     # 최근 10일 안에 하루 8% 넘게 빠진 종목 제외

    # 가격 계획
    stop_low_days: int = 5             # 손절가 = 최근 5일 저점 - ATR x 0.25
    stop_atr_buffer: float = 0.25
    atr_days: int = 14
    min_risk: float = 0.01             # 진입가 대비 손절폭 (최소)
    max_risk: float = 0.08             # 진입가 대비 손절폭 (최대)
    min_reward_risk: float = 2.0       # 손익비 최소 2배

    # 백테스트에서만 사용
    max_hold_days: int = 20            # 20거래일이 지나면 종가에 정리
    round_trip_cost: float = 0.002     # 왕복 비용과 슬리피지 0.2%


RULES = Rules()

MAX_RESULTS = 30                       # 화면에 띄울 최대 종목 수
EARNINGS_WARNING_DAYS = 7              # 실적 발표가 며칠 안이면 경고할지
BACKTEST_YEARS = 5
