"""장 마감 후 실행: python -m scanner.scan"""
import json
from datetime import datetime, timezone
from pathlib import Path

from . import fundamentals, prices, rules, universe
from .config import EARNINGS_WARNING_DAYS, MAX_RESULTS

OUT = Path(__file__).resolve().parent.parent / "docs" / "data.json"
MIN_COVERAGE = 0.8


def build(panel, names, warnings, lookup=fundamentals.lookup):
    res = rules.compute(panel)
    day = panel["Close"].index[-1]
    sig = res["signal"].loc[day]
    score = res["score"].loc[day]
    picks = score[sig[sig].index].sort_values(ascending=False)
    expiration = rules.is_expiration(day)

    items = []
    for t in picks.index[:MAX_RESULTS]:
        f = lookup(t, day.date())
        tags = []
        if expiration:
            tags.append("만기 거래량")
        if f["earnings_in"] is not None and f["earnings_in"] <= EARNINGS_WARNING_DAYS:
            tags.append("오늘 실적" if f["earnings_in"] == 0 else f"실적 {f['earnings_in']}일 전")
        v = {k: float(res[k].loc[day, t]) for k in ("entry", "target", "stop", "risk", "rr")}
        items.append({
            "ticker": t, "name": names.loc[t, "name"], "sector": names.loc[t, "sector"],
            "score": round(float(picks[t]), 1), "setup": "추세 눌림목", "warnings": tags,
            "entry": round(v["entry"], 2), "target": round(v["target"], 2), "stop": round(v["stop"], 2),
            "risk": round(v["risk"], 4), "rr": round(v["rr"], 2),
            "passed": f["passed"], "known": f["known"],
            "closes": [round(float(x), 2) for x in panel["Close"][t].iloc[-60:]],
        })
    last = panel["Close"].loc[day][panel["Traded"].loc[day]].drop("SPY", errors="ignore")
    return {
        "asof": day.date().isoformat(),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scanned": int(len(last)), "found": int(len(picks)), "warnings": warnings,
        "items": items, "last": {t: round(float(x), 2) for t, x in last.items()},
    }


def main():
    names, warnings = universe.load_universe()
    panel, missing = prices.download(names.index, days=430)
    covered = 1 - len(missing) / len(names)
    print(f"[시세] {covered:.0%} 확보, 못 받은 종목 {len(missing)}개: {missing[:20]}")
    if covered < MIN_COVERAGE:
        raise SystemExit("시세를 80%도 받지 못해 결과를 바꾸지 않고 멈춥니다. 나중에 다시 실행하세요.")
    data = build(panel, names, warnings)
    OUT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(f"\n{data['asof']} 기준 {data['scanned']}개 중 {data['found']}개")
    for x in data["items"]:
        print(f"{x['ticker']:6} {x['score']:5.1f}  진입 {x['entry']:>9,.2f}  목표 {x['target']:>9,.2f}"
              f"  손절 {x['stop']:>9,.2f}  {x['rr']:.2f}R  {' '.join(x['warnings'])}")


if __name__ == "__main__":
    main()
