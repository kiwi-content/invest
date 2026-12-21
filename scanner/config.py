"""조건을 바꾸려면 이 파일의 숫자만 고치면 됩니다. 스캔, 모의 기록, 백테스트가 같은 값을 씁니다."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    # 거래가 활발한 종목만
    min_price: float = 5.0             # 최소 주가 (달러)
    min_dollar_volume: float = 5e6     # 20일 평균 거래대금 (달러)

    # 신호: 200일선 위에 있으면서 2일 RSI가 5 미만
    sma_long: int = 200
    rsi_max: float = 5.0

    # 매수: 다음 거래일 하루만, 신호일 종가보다 5% 낮은 지정가
    discount: float = 0.05
    fill_margin: float = 0.001         # 저가가 지정가보다 0.1% 넘게 내려가야 체결로 인정

    # 매도: 종가가 5일선을 넘거나 10거래일을 보유하면 다음 날 시가
    exit_sma: int = 5
    max_hold_days: int = 10

    cost_per_side: float = 0.001       # 편도 비용 0.1%


RULES = Rules()

INDEXES = ("sp500",)                   # 중소형주에서는 통하지 않아 S&P 500만 씁니다
EARNINGS_WARNING_DAYS = 7              # 실적 발표가 며칠 안이면 표시할지
BACKTEST_YEARS = 10
