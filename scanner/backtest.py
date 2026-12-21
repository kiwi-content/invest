"""같은 규칙의 과거 성과: python -m scanner.backtest

- 그날 실제로 S&P 500에 들어 있던 종목만 씁니다.
- 신호가 난 종목은 모두 산다고 보고 매매마다 성과를 잽니다.
- 상장폐지되어 야후에 시세가 없는 종목은 빠집니다. 그 비율을 coverage로 남깁니다.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import prices, rules, universe
from .config import BACKTEST_YEARS, RULES

OUT = Path(__file__).resolve().parent.parent / "docs" / "backtest.json"


def member_mask(membership, dates, columns):
    mask = pd.DataFrame(False, index=dates, columns=columns)
    for t, a, b in membership.itertuples(index=False):
        if t in mask:
            mask.loc[(dates >= a) & (dates < b), t] = True
    return mask


def simulate(panel, member, r=RULES):
    res = rules.compute(panel, r)
    dates = panel["Close"].index
    spy_o, spy_c = panel["Open"]["SPY"].to_numpy(), panel["Close"]["SPY"].to_numpy()
    sig = res["signal"] & member
    rows = []
    for t in sig.columns[sig.any()]:
        o, l, c = (panel[k][t].to_numpy() for k in ("Open", "Low", "Close"))
        sell, limit = res["exit"][t].to_numpy(), res["limit"][t].to_numpy()
        free = 0
        for s in np.flatnonzero(sig[t].to_numpy()):
            if s < free:
                continue
            x = rules.follow(o, l, c, sell, s, limit[s], r)
            if x["status"] != "done":
                if x["status"] in ("hold", "sell"):
                    break
                continue
            free = x["exit_at"] - 1
            rows.append({"ticker": t, "signal": dates[s], "exit_date": dates[x["exit_at"]], "ret": x["ret"],
                         "spy": rules.market_return(spy_o, spy_c, x["fill_at"], x["exit_at"]),
                         "days": x["exit_at"] - x["fill_at"]})
    return pd.DataFrame(rows)


def stats(d):
    weekly = (d.ret - d.spy).groupby(d.signal.dt.to_period("W")).mean()
    t = weekly.mean() / weekly.std() * len(weekly) ** 0.5 if len(weekly) > 2 else None
    return {
        "trades": int(len(d)), "win_rate": round(float((d.ret > 0).mean()), 4),
        "avg_return": round(float(d.ret.mean()), 4), "avg_spy": round(float(d.spy.mean()), 4),
        "t": None if t is None else round(float(t), 2),
        "worst": round(float(d.ret.min()), 4), "avg_days": round(float(d.days.mean()), 1),
    }


def main():
    start = pd.Timestamp.today().normalize() - pd.DateOffset(years=BACKTEST_YEARS)
    membership = universe.load_membership(start)
    panel, missing = prices.download(set(membership["ticker"]), days=BACKTEST_YEARS * 366 + 330)
    member = member_mask(membership, panel["Close"].index, panel["Close"].columns.drop("SPY"))
    member[member.index < start] = False
    days = member.index[member.index >= start]
    total = sum(((days >= a) & (days < b)).sum() for _, a, b in membership.itertuples(index=False))
    coverage = float((member & panel["Traded"][member.columns]).to_numpy().sum() / total)
    print(f"[시세] 못 받은 종목 {len(missing)}개, 편입 종목 시세 확보율 {coverage:.1%}")
    d = simulate(panel, member)
    if d.empty:
        raise SystemExit("조건에 맞는 매매가 없습니다.")
    rep = {"from": d.signal.min().date().isoformat(), "to": d.signal.max().date().isoformat(),
           "coverage": round(coverage, 3), **stats(d),
           "by_year": {str(y): stats(g) for y, g in d.groupby(d.signal.dt.year)}}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    table = pd.DataFrame({"전체": stats(d), **rep["by_year"]}).T
    table.columns = ["매매수", "승률", "평균수익", "같은기간SPY", "t값", "최악", "보유일"]
    print(f"\n{rep['from']} ~ {rep['to']}\n{table.to_string()}")


if __name__ == "__main__":
    main()
