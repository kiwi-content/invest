from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from scanner import backtest, fundamentals, paper, prices, rules, scan, universe

DAYS = pd.bdate_range("2025-06-02", periods=260)


def make_panel(extra=None, days=DAYS):
    """DIP은 꾸준히 오르다 마지막 이틀 급락, UP은 계속 상승, DOWN은 계속 하락."""
    n = len(days)
    base = 100 * 1.003 ** np.arange(n)
    dip = base.copy()
    dip[-2:] = dip[-3] * np.array([0.975, 0.95])
    c = pd.DataFrame({"DIP": dip, "UP": base, "DOWN": 200 * 0.998 ** np.arange(n), "SPY": base, **(extra or {})}, index=days)
    o = c.shift(1).fillna(c)
    p = {"Open": o, "Close": c, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998,
         "Volume": pd.DataFrame(1e6, index=days, columns=c.columns)}
    p["Traded"] = c.notna()
    return p


def extend(p, bars):
    """DIP에 (시, 저, 종) 봉을 이어 붙입니다."""
    out = {}
    more = pd.bdate_range(p["Close"].index[-1] + pd.Timedelta(days=1), periods=len(bars))
    for k in p:
        add = pd.DataFrame([p[k].iloc[-1]] * len(bars), index=more)
        for d, (o, l, c) in zip(more, bars):
            if k in ("Open", "Low", "Close", "High"):
                add.loc[d, "DIP"] = {"Open": o, "Low": l, "Close": c, "High": max(o, c)}[k]
        out[k] = pd.concat([p[k], add.astype(p[k].dtypes.iloc[0])])
    return out


def test_only_oversold_uptrend_is_picked():
    p = make_panel()
    res = rules.compute(p)
    last = res["signal"].iloc[-1]
    assert last["DIP"] and not last["UP"] and not last["DOWN"] and "SPY" not in last
    assert res["limit"]["DIP"].iloc[-1] == pytest.approx(p["Close"]["DIP"].iloc[-1] * 0.95)


def test_no_lookahead():
    rng = np.random.default_rng(1)
    walk = {f"S{i}": 80 * np.exp(np.cumsum(rng.normal(0.0012, 0.015, len(DAYS)))) for i in range(40)}
    p = make_panel(walk)
    full, cut = rules.compute(p), rules.compute({k: v.iloc[:240] for k, v in p.items()})
    assert full["signal"].to_numpy().sum() > 20
    for k in full:
        pd.testing.assert_frame_equal(full[k].iloc[:240], cut[k])


@pytest.mark.parametrize("bars,sell,expect", [
    # (시, 저, 종), 지정가 95
    ([], [], ("wait", None, None)),
    ([(99, 96, 98)], [0], ("miss", None, None)),
    ([(99, 94.95, 98)], [0], ("miss", None, None)),                      # 스치기만 하면 미체결로
    ([(99, 94, 96)], [0], ("hold", 95, None)),
    ([(92, 91, 93)], [0], ("hold", 92, None)),                           # 갭 하락이면 더 싼 시가에 체결
    ([(99, 94, 99)], [1], ("sell", 95, None)),                           # 매도 신호가 막 나온 날
    ([(99, 94, 96), (97, 96, 99), (101, 100, 102)], [0, 1, 1], ("done", 95, 101)),
    ([(99, 94, 95)] + [(95, 94, 95)] * 9, [0] * 10, ("sell", 95, None)),
    ([(99, 94, 95)] + [(95, 94, 95)] * 9 + [(96, 95, 96)], [0] * 11, ("done", 95, 96)),   # 10거래일 보유 뒤 매도
    ([(99, 94, 90), (np.nan, np.nan, np.nan)], [0, 0], ("done", 95, 90)),                 # 거래 중단
])
def test_follow(bars, sell, expect):
    a = np.array([(100, 99, 100)] + bars, float).T
    x = rules.follow(*a, np.array([0] + sell, bool), 0, 95.0)
    assert (x["status"], x.get("fill"), x.get("exit")) == expect
    if x["status"] == "done":
        assert x["ret"] == pytest.approx(expect[2] * 0.999 / (expect[1] * 1.001) - 1)


def item(p):
    c = round(float(p["Close"]["DIP"].iloc[-1]), 2)
    return {"ticker": "DIP", "name": "x", "close": c, "limit": round(c * 0.95, 2), "rsi": 1.0}


def test_paper_log_lifecycle():
    p = make_panel()
    day = DAYS[-1].date().isoformat()
    x = item(p)
    log = paper.add([], [x], day)
    assert paper.add(log, [x], day) == log and len(log) == 1             # 같은 날 두 번 돌려도 한 번만
    low, c = x["limit"], x["close"]
    p1 = extend(p, [(c, low * 0.99, low)])
    paper.update(log, p1, rules.compute(p1))
    assert log[0]["status"] == "hold" and log[0]["fill"] == low
    paper.add(log, [x], "2099-01-01")
    assert len(log) == 1                                                 # 보유 중이면 새 주문 없음
    p2 = extend(p, [(c, low * 0.99, low), (low, low, c * 1.05), (c * 1.06, c, c)])
    paper.update(log, p2, rules.compute(p2))
    assert log[0]["status"] == "done" and log[0]["exit"] == pytest.approx(c * 1.06, abs=0.01)
    before = dict(log[0])
    paper.update(log, p, rules.compute(p))
    assert log[0] == before                                              # 끝난 매매는 그대로


def test_paper_log_survives_split():
    p = make_panel()
    x = item(p)
    log = paper.add([], [x], DAYS[-1].date().isoformat())
    half = {k: v.copy() for k, v in extend(p, [(x["close"], x["limit"] * 0.99, x["limit"])]).items()}
    for k in ("Open", "High", "Low", "Close"):
        half[k]["DIP"] /= 2
    paper.update(log, half, rules.compute(half))
    assert log[0]["status"] == "hold" and log[0]["fill"] == pytest.approx(x["limit"] / 2, abs=0.01)


def test_backtest_matches_paper():
    p = make_panel()
    x = item(p)
    p2 = extend(p, [(x["close"], x["limit"] * 0.99, x["limit"]), (x["limit"],) * 2 + (x["close"] * 1.05,), (x["close"] * 1.06,) * 3])
    member = pd.DataFrame(True, index=p2["Close"].index, columns=["DIP", "UP", "DOWN"])
    d = backtest.simulate(p2, member)
    log = paper.update(paper.add([], [x], DAYS[-1].date().isoformat()), p2, rules.compute(p2))
    assert len(d) == 1 and d.ret[0] == pytest.approx(log[0]["ret"], abs=2e-4)
    assert backtest.simulate(p2, member & False).empty                   # 편입 전이면 매매 없음


def test_membership_follows_renames():
    text = ("ticker,start_date,end_date,entity_id\nFB,2013-12-23,2022-06-09,m\nMETA,2022-06-09,,m\n"
            "GOOG,2006-04-03,,g\nGOOGL,2014-04-03,,g\nOLD,1996-01-02,2001-01-01,o\nBRK.B,2010-02-16,,b\n")
    m = universe.load_membership("2016-01-01", get=lambda url: text)
    assert sorted(m.ticker) == ["BRK-B", "GOOG", "GOOGL", "META", "META"]
    dates = pd.DatetimeIndex(["2013-01-02", "2020-01-02", "2022-06-09"])
    assert backtest.member_mask(m, dates, ["META"])["META"].tolist() == [False, True, True]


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
'''


def test_universe_parsing_and_fallback(tmp_path, monkeypatch):
    df = universe.parse_iwm(IWM)
    assert df.ticker.tolist() == ["GKOS", "MOG-A"] and df.name.tolist()[0] == "Glaukos"
    assert universe.parse_ndx("Ticker,Company,GICS_Sector,GICS_Sub_Industry\n" + "AAPL,Apple,Technology,x\n" * 95).ticker.tolist() == ["AAPL"]
    monkeypatch.setattr(universe, "MIN_ROWS", {"sp500": 1, "ndx100": 90, "r2000": 1})
    pages = {universe.SP500_URL: "Symbol,Security,GICS Sector\nBRK.B,Berkshire,Financials\n", universe.IWM_URL: IWM}
    cache = tmp_path / "u.csv"
    u, w = universe.load_universe(pages.__getitem__, cache, ("sp500", "r2000"))
    assert u.index.tolist() == ["BRK-B", "GKOS", "MOG-A"] and not w
    u, w = universe.load_universe({universe.SP500_URL: pages[universe.SP500_URL]}.__getitem__, cache, ("sp500", "r2000"))
    assert len(u) == 3 and "러셀 2000" in w[0]                            # 새로 못 받으면 저장해 둔 목록


def test_unfinished_bar_is_dropped():
    idx = pd.DatetimeIndex(["2026-12-17", "2026-12-18"])
    one = pd.DataFrame({f: [1.0, 2.0] for f in prices.FIELDS}, index=idx)
    during = datetime(2026, 12, 18, 12, 0, tzinfo=prices.NY)
    after = datetime(2026, 12, 18, 17, 0, tzinfo=prices.NY)
    assert len(prices.to_panel({"SPY": one}, during)["Close"]) == 1
    assert len(prices.to_panel({"SPY": one}, after)["Close"]) == 2


def test_scan_output():
    p = make_panel()
    names = pd.DataFrame({"name": "x", "sector": "y"}, index=["DIP", "UP", "DOWN"])
    d = scan.build(p, rules.compute(p), names, [], lookup=lambda t, a: {"passed": 10, "known": 14, "earnings_in": 3})
    x = d["items"][0]
    assert len(d["items"]) == 1 and x["ticker"] == "DIP" and x["warnings"] == ["실적 3일 전"]
    assert x["limit"] == pytest.approx(x["close"] * 0.95, abs=0.01) and len(x["closes"]) == 60
