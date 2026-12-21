"""장 마감 후 실행: python -m scanner.scan"""
import json
from datetime import datetime, timezone
from pathlib import Path

from . import fundamentals, paper, prices, rules, universe
from .config import EARNINGS_WARNING_DAYS

OUT = Path(__file__).resolve().parent.parent / "docs" / "data.json"
MIN_COVERAGE = 0.8


def build(panel, res, names, warnings, lookup=fundamentals.lookup):
    day = panel["Close"].index[-1]
    sig = res["signal"].loc[day]
    picks = res["rsi"].loc[day][sig[sig].index].sort_values()
    items = []
    for t in picks.index:
        f = lookup(t, day.date())
        near = f["earnings_in"] is not None and f["earnings_in"] <= EARNINGS_WARNING_DAYS
        items.append({
            "ticker": t, "name": names.loc[t, "name"], "sector": names.loc[t, "sector"],
            "rsi": round(float(picks[t]), 1),
            "close": round(float(panel["Close"][t].iloc[-1]), 2),
            "limit": round(float(res["limit"].loc[day, t]), 2),
            "warnings": [("오늘 실적" if f["earnings_in"] == 0 else f"실적 {f['earnings_in']}일 전")] if near else [],
            "passed": f["passed"], "known": f["known"],
            "closes": [round(float(x), 2) for x in panel["Close"][t].iloc[-60:]],
        })
    return {
        "asof": day.date().isoformat(),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scanned": int(panel["Traded"].loc[day].drop("SPY").sum()), "warnings": warnings, "items": items,
    }


def main():
    names, warnings = universe.load_universe()
    log = paper.load()
    held = {x["ticker"] for x in log if x["status"] in paper.OPEN}
    panel, missing = prices.download(set(names.index) | held, days=430)
    covered = 1 - len(missing) / len(names)
    print(f"[시세] {covered:.0%} 확보, 못 받은 종목 {len(missing)}개: {missing[:20]}")
    if covered < MIN_COVERAGE:
        raise SystemExit("시세를 80%도 받지 못해 결과를 바꾸지 않고 멈춥니다. 나중에 다시 실행하세요.")
    res = rules.compute(panel)
    res["signal"].loc[:, ~res["signal"].columns.isin(names.index)] = False   # 지수에서 빠진 보유 종목
    paper.update(log, panel, res)
    res["signal"].loc[:, list(paper.busy(log, panel["Close"].index[-1].date().isoformat()) & set(res["signal"]))] = False
    data = build(panel, res, names, warnings)
    paper.save(paper.add(log, data["items"], data["asof"]))
    OUT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(f"\n{data['asof']} 기준 {data['scanned']}개 중 {len(data['items'])}개")
    for x in data["items"]:
        print(f"{x['ticker']:6} RSI {x['rsi']:4.1f}  종가 {x['close']:>9,.2f}  지정가 {x['limit']:>9,.2f}  {' '.join(x['warnings'])}")


if __name__ == "__main__":
    main()
