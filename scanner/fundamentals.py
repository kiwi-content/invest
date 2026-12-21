"""후보 종목만 재무 14항목과 실적 발표일을 확인합니다."""
import time
from datetime import date

import yfinance as yf

# (야후 필드, 통과 조건)
CHECKS = [
    ("revenueGrowth", lambda x: x > 0),          # 매출 성장
    ("revenueGrowth", lambda x: x > 0.10),       # 매출 10% 넘게 성장
    ("earningsGrowth", lambda x: x > 0),         # 이익 성장
    ("earningsGrowth", lambda x: x > 0.15),      # 이익 15% 넘게 성장
    ("grossMargins", lambda x: x > 0.30),        # 매출총이익률 30% 초과
    ("operatingMargins", lambda x: x > 0.10),    # 영업이익률 10% 초과
    ("profitMargins", lambda x: x > 0.05),       # 순이익률 5% 초과
    ("returnOnEquity", lambda x: x > 0.15),      # ROE 15% 초과
    ("returnOnAssets", lambda x: x > 0.05),      # ROA 5% 초과
    ("operatingCashflow", lambda x: x > 0),      # 영업현금흐름 흑자
    ("freeCashflow", lambda x: x > 0),           # 잉여현금흐름 흑자
    ("currentRatio", lambda x: x > 1),           # 유동비율 1배 초과
    ("debtToEquity", lambda x: x < 100),         # 부채비율 100% 미만 (야후는 % 단위)
    (("forwardEps", "trailingEps"), lambda f, t: f > t),  # 예상 EPS가 최근 EPS보다 높음
]


def grade(info):
    """(통과 수, 확인 가능한 항목 수). 자료가 없는 항목은 분모에서 뺍니다."""
    passed = known = 0
    for key, ok in CHECKS:
        vals = [info.get(k) for k in (key if isinstance(key, tuple) else (key,))]
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v != v for v in vals):
            continue
        known += 1
        passed += bool(ok(*vals))
    return passed, known


def days_to_earnings(calendar, asof):
    dates = (calendar or {}).get("Earnings Date") or []
    ahead = [(d - asof).days for d in dates if isinstance(d, date) and d >= asof]
    return min(ahead) if ahead else None


def lookup(ticker, asof, pause=0.5):
    """실패해도 스캔은 계속됩니다. 못 받은 값은 None."""
    out = {"passed": None, "known": None, "earnings_in": None}
    t = yf.Ticker(ticker)
    try:
        out["passed"], out["known"] = grade(t.info or {})
    except Exception as e:
        print(f"[재무] {ticker} 실패: {e}")
    try:
        out["earnings_in"] = days_to_earnings(t.calendar, asof)
    except Exception as e:
        print(f"[실적일] {ticker} 실패: {e}")
    time.sleep(pause)
    return out
