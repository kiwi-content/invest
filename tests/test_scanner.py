from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from scanner import backtest, fundamentals, prices, rules, scan, universe
from scanner.config import RULES

DAYS = pd.bdate_range("2025-06-02", periods=300)


def make_panel(extra=None):
    """UP은 꾸준히 오르다 6% 조정받는 눌림목, FLAT은 횡보, DOWN은 하락."""
    n = len(DAYS)
    base = 100 * 1.003 ** np.arange(n)
    up = base.copy()
    up[-10:] = up[-11] * np.linspace(0.995, 0.94, 10)
    series = {"UP": up, "FLAT": np.full(n, 50.0), "DOWN": 200 * 0.998 ** np.arange(n), "SPY": base}
    series.update(extra or {})
    c = pd.DataFrame(series, index=DAYS)
    o = c.shift(1).fillna(c)
    p = {"Open": o, "Close": c, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998,
         "Volume": pd.DataFrame(1e6, index=DAYS, columns=c.columns)}
    p["Traded"] = c.notna()
    return p


def test_only_the_pullback_is_picked():
    p = make_panel()
    last = rules.compute(p)["signal"].iloc[-1]
    assert last["UP"] and not last["FLAT"] and not last["DOWN"]


def test_plan_matches_hand_calculation():
    p = make_panel()
    res = rules.compute(p)
    d = DAYS[-1]
    h, l, c = p["High"]["UP"], p["Low"]["UP"], p["Close"]["UP"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.iloc[0]
    for x in tr.iloc[1:]:
        atr += (x - atr) / 14
    entry, stop, target = h.iloc[-1] + 0.01, l.iloc[-5:].min() - 0.25 * atr, h.iloc[-60:].max()
    assert res["entry"].loc[d, "UP"] == pytest.approx(entry)
    assert res["stop"].loc[d, "UP"] == pytest.approx(stop)
    assert res["target"].loc[d, "UP"] == pytest.approx(target)
    assert res["rr"].loc[d, "UP"] == pytest.approx((target - entry) / (entry - stop))


def test_no_lookahead():
    """미래 봉을 잘라내도 과거 신호와 점수가 그대로여야 합니다."""
    rng = np.random.default_rng(1)
    walk = {f"S{i}": 80 * np.exp(np.cumsum(rng.normal(0.0012, 0.015, len(DAYS)))) for i in range(40)}
    p = make_panel(walk)
    full = rules.compute(p)
    cut = rules.compute({k: v.iloc[:270] for k, v in p.items()})
    for k in ("signal", "entry", "stop", "target", "score"):
        pd.testing.assert_frame_equal(full[k].iloc[:270], cut[k])


@pytest.mark.parametrize("bars,expect", [
    # (시, 고, 저, 종) - 진입 100, 손절 95, 목표 110
    ([(98, 99, 97, 98)], None),                                            # 진입가에 안 닿음
    ([(99, 111, 98, 110)], ("목표", 100, 110)),
    ([(99, 111, 94, 110)], ("손절", 100, 95)),                             # 같은 날 둘 다면 손절
    ([(102, 103, 101, 102), (90, 92, 89, 91)], ("손절", 102, 90)),         # 갭 상승 진입, 갭 하락 손절
    ([(99, 101, 98, 100), (115, 116, 114, 115)], ("목표", 100, 115)),      # 갭으로 목표 넘김
    ([(111, 112, 110, 111)], None),                                        # 시가가 이미 목표 위
    ([(99, 101, 98, 100)] * 21, ("기간만료", 100, 100)),
    ([(99, 101, 98, 100)] * 5, None),                                      # 아직 진행 중
])
def test_trade(bars, expect):
    a = np.array([(98, 99.99, 97, 98)] + bars, float).T
    x = backtest.trade(*a, 0, 100.0, 95.0, 110.0)
    assert (x is None) if expect is None else (x[4], x[2], x[3]) == expect


def test_expiration():
    yes = ["2026-12-18", "2026-06-18", "2025-04-17", "2026-01-16"]  # 준틴스, 성금요일 포함
    no = ["2026-12-17", "2026-06-19", "2026-12-11", "2026-12-21"]
    assert all(rules.is_expiration(pd.Timestamp(d)) for d in yes)
    assert not any(rules.is_expiration(pd.Timestamp(d)) for d in no)


def test_fundamentals():
    good = dict(revenueGrowth=.2, earningsGrowth=.3, grossMargins=.8, operatingMargins=.4, profitMargins=.3,
                returnOnEquity=.7, returnOnAssets=.2, operatingCashflow=1, freeCashflow=1, currentRatio=1.3,
                debtToEquity=80, forwardEps=5, trailingEps=4)
    assert fundamentals.grade(good) == (14, 14)
    assert fundamentals.grade({**good, "freeCashflow": -1, "currentRatio": None}) == (12, 13)
    assert fundamentals.grade({}) == (0, 0)
    assert fundamentals.days_to_earnings({"Earnings Date": [date(2026, 2, 4)]}, date(2026, 2, 1)) == 3
    assert fundamentals.days_to_earnings({"Earnings Date": [date(2025, 2, 4)]}, date(2026, 2, 1)) is None


IWM = '''iShares Russell 2000 ETF
Fund Holdings as of,"Dec 18, 2026"

Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Quantity,Price,Location,Exchange,Currency,Accrual Date
"GKOS","GLAUKOS CORP","Health Care","Equity","1","0.5","1","265","United States","New York Stock Exchange Inc.","USD","-"
"MOGA","MOOG INC CLASS A","Industrials","Equity","1","0.2","1","200","United States","New York Stock Exchange Inc.","USD","-"
"XTSLA","BLK CSH FND TREASURY SL AGENCY","Cash and/or Derivatives","Money Market","1","0.1","1","1","United States","-","USD","-"
"P5N994","DEAD CO CVR","Health Care","Equity","1","0","1","0","United States","NO MARKET (E.G. UNLISTED)","USD","-"

"legal text"
'''


def test_universe_parsing_and_fallback(tmp_path, monkeypatch):
    df = universe.parse_iwm(IWM)
    assert df.ticker.tolist() == ["GKOS", "MOG-A"] and df.name.tolist()[0] == "Glaukos"
    ndx = "<table><tr><th>Ticker</th><th>Company</th><th>ICB Industry</th></tr>" + "".join(
        f"<tr><td>A{chr(65 + i // 26)}{chr(65 + i % 26)}</td><td>x</td><td>Technology</td></tr>" for i in range(100)) + "</table>"
    assert len(universe.parse_ndx(ndx)) == 100
    assert universe.parse_ndx("Ticker,Company,GICS_Sector,GICS_Sub_Industry\n" + "AAPL,Apple,Technology,x\n" * 95).ticker.tolist() == ["AAPL"]
    assert universe.parse_sp500("Symbol,Security,GICS Sector\nBRK.B,Berkshire,Financials\n").ticker[0] == "BRK-B"

    monkeypatch.setattr(universe, "MIN_ROWS", {"sp500": 1, "ndx100": 90, "r2000": 1})
    pages = {universe.SP500_URL: "Symbol,Security,GICS Sector\nBRK.B,Berkshire,Financials\n",
             universe.NDX_URLS[1]: ndx, universe.IWM_URL: IWM}
    cache = tmp_path / "u.csv"
    u, w = universe.load_universe(pages.__getitem__, cache)  # 첫 주소가 실패해도 다음 주소로
    assert len(u) == 103 and not w

    def broken(url):
        if url == universe.IWM_URL:
            raise OSError("403")
        return pages[url]
    u, w = universe.load_universe(broken, cache)
    assert len(u) == 103 and "러셀 2000" in w[0]


def test_unfinished_bar_is_dropped():
    idx = pd.DatetimeIndex(["2026-12-17", "2026-12-18"])
    one = pd.DataFrame({f: [1.0, 2.0] for f in prices.FIELDS}, index=idx)
    during = datetime(2026, 12, 18, 12, 0, tzinfo=prices.NY)
    after = datetime(2026, 12, 18, 17, 0, tzinfo=prices.NY)
    assert len(prices.to_panel({"SPY": one}, during)["Close"]) == 1
    assert len(prices.to_panel({"SPY": one}, after)["Close"]) == 2


def test_scan_output():
    p = make_panel()
    names = pd.DataFrame({"name": "x", "sector": "y"}, index=["UP", "FLAT", "DOWN"])
    d = scan.build(p, names, [], lookup=lambda t, a: {"passed": 10, "known": 14, "earnings_in": 3})
    x = d["items"][0]
    assert x["ticker"] == "UP" and x["warnings"][-1] == "실적 3일 전" and len(x["closes"]) == 60
    assert x["stop"] < x["entry"] < x["target"] and x["rr"] >= RULES.min_reward_risk
