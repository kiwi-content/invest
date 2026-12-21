"""같은 규칙의 과거 성과: python -m scanner.backtest

매매 가정
- 신호 다음 거래일 하루만 진입가 돌파 주문을 냅니다. 시가가 이미 위면 시가에 삽니다.
- 손절과 목표가 같은 날 모두 닿으면 손절로 칩니다. 갭으로 넘으면 시가에 체결됩니다.
- 20거래일 안에 둘 다 안 닿으면 종가에 정리합니다.
- 한 종목은 한 번에 하나만 보유합니다.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import prices, rules, universe
from .config import BACKTEST_YEARS, RULES

OUT = Path(__file__).resolve().parent.parent / "docs" / "backtest.json"


def trade(o, h, l, c, t, entry, stop, target, r=RULES):
    """t일 신호를 따라간 결과. (진입 위치, 청산 위치, 체결가, 청산가, 사유) 또는 None."""
    i = t + 1
    if i >= len(c) or not h[i] >= entry or o[i] >= target:
        return None
    fill = max(o[i], entry)
    end = i + r.max_hold_days
    for j in range(i, min(end, len(c) - 1) + 1):
        if np.isnan(c[j]):
            return i, j - 1, fill, c[j - 1], "거래중단"
        opened = o[j] if j > i else fill
        if opened <= stop:
            return i, j, fill, opened, "손절"
        if j > i and opened >= target:
            return i, j, fill, opened, "목표"
        if l[j] <= stop:
            return i, j, fill, stop, "손절"
        if h[j] >= target:
            return i, j, fill, target, "목표"
        if j == end:
            return i, j, fill, c[j], "기간만료"
    return None  # 아직 진행 중


def simulate(panel, r=RULES):
    res = rules.compute(panel, r)
    dates = panel["Close"].index
    spy = panel["Close"]["SPY"].to_numpy()
    rows = []
    sig = res["signal"]
    for t in sig.columns[sig.any()]:
        o, h, l, c = (panel[k][t].to_numpy() for k in ("Open", "High", "Low", "Close"))
        entry, stop, target, score = (res[k][t].to_numpy() for k in ("entry", "stop", "target", "score"))
        free = 0
        for s in np.flatnonzero(sig[t].to_numpy()):
            if s < free:
                continue
            x = trade(o, h, l, c, s, entry[s], stop[s], target[s], r)
            if x is None:
                continue
            i, j, fill, out, why = x
            cost = fill * r.round_trip_cost
            rows.append({
                "ticker": t, "signal": dates[s], "entry_date": dates[i], "exit_date": dates[j],
                "fill": fill, "exit": out, "reason": why, "days": j - i + 1, "score": score[s],
                "R": (out - fill - cost) / (entry[s] - stop[s]),
                "ret": (out - fill - cost) / fill,
                "spy": spy[j] / spy[i - 1] - 1,
            })
            free = j
    return pd.DataFrame(rows)


def stats(d):
    win, lose = d.R[d.R > 0].sum(), -d.R[d.R <= 0].sum()
    return {
        "trades": int(len(d)), "win_rate": round(float((d.R > 0).mean()), 4),
        "avg_r": round(float(d.R.mean()), 3),
        "profit_factor": round(float(win / lose), 2) if lose else None,
        "avg_return": round(float(d.ret.mean()), 4), "avg_spy": round(float(d.spy.mean()), 4),
        "avg_days": round(float(d.days.mean()), 1),
    }


def report(d, source=None):
    out = {"from": d.signal.min().date().isoformat(), "to": d.signal.max().date().isoformat(), **stats(d)}
    out["by_year"] = {str(y): stats(g) for y, g in d.groupby(d.signal.dt.year)}
    if source is not None:
        group = np.where(d.ticker.map(source) == "r2000", "러셀 2000", "S&P 500, 나스닥 100")
        out["by_index"] = {k: stats(g) for k, g in d.groupby(group)}
    if len(d) >= 30:
        third = pd.qcut(d.score.rank(method="first"), 3, labels=["점수 하위", "점수 중위", "점수 상위"])
        out["by_score"] = {k: stats(g) for k, g in d.groupby(third, observed=True)}
    return out


def main():
    names, _ = universe.load_universe()
    panel, missing = prices.download(names.index, days=int(BACKTEST_YEARS * 365.25) + 430)
    print(f"[시세] 못 받은 종목 {len(missing)}개")
    d = simulate(panel)
    if d.empty:
        raise SystemExit("조건에 맞는 매매가 없습니다.")
    rep = report(d, names["source"])
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    d.to_csv(OUT.parent.parent / "data" / "trades.csv", index=False, float_format="%.4f")

    head = ["trades", "win_rate", "avg_r", "profit_factor", "avg_return", "avg_spy", "avg_days"]
    table = pd.DataFrame({"전체": stats(d), **rep["by_year"], **rep["by_index"], **rep.get("by_score", {})}).T[head]
    table.columns = ["매매수", "승률", "평균R", "손익비율", "평균수익", "같은기간SPY", "보유일"]
    print(f"\n{rep['from']} ~ {rep['to']}\n{table.to_string()}")
    print("\n주의: 지금 지수에 남아 있는 종목만으로 계산해 실제보다 좋게 나옵니다(생존 편향).")


if __name__ == "__main__":
    main()
