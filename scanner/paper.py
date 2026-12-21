"""실제 돈 없이 신호를 기록하고 결과를 따라갑니다. 끝난 매매는 다시 고치지 않습니다."""
import json
from pathlib import Path

import pandas as pd

from . import rules
from .config import RULES

LOG = Path(__file__).resolve().parent.parent / "docs" / "log.json"
OPEN = ("wait", "hold", "sell")


def load(path=LOG):
    return json.loads(path.read_text()) if path.exists() else []


def save(log, path=LOG):
    path.write_text(json.dumps(log, ensure_ascii=False, allow_nan=False, indent=0))


def update(log, panel, res, r=RULES):
    """아직 끝나지 않은 주문과 보유 종목의 상태를 최신 시세로 다시 계산합니다."""
    dates = panel["Close"].index
    spy_o, spy_c = panel["Open"]["SPY"].to_numpy(), panel["Close"]["SPY"].to_numpy()
    for x in log:
        day = pd.Timestamp(x["signal"])
        if x["status"] not in OPEN or day not in dates or x["ticker"] not in res["exit"]:
            continue
        s, t = dates.get_loc(day), x["ticker"]
        o, l, c = (panel[k][t].to_numpy() for k in ("Open", "Low", "Close"))
        scale = c[s] / x["close"]                # 그사이 액면분할이 있으면 주문가도 같은 비율로 조정
        if not scale > 0:
            continue
        now = rules.follow(o, l, c, res["exit"][t].to_numpy(), s, x["limit"] * scale, r)
        x["status"] = now["status"]
        if "fill" in now:
            x["fill_date"] = dates[now["fill_at"]].date().isoformat()
            x["fill"] = round(now["fill"], 2)
            x["last"] = round(float(panel["Close"][t].dropna().iloc[-1]), 2)
        if now["status"] == "done":
            x.update(exit_date=dates[now["exit_at"]].date().isoformat(), exit=round(now["exit"], 2),
                     ret=round(now["ret"], 4),
                     spy=round(rules.market_return(spy_o, spy_c, now["fill_at"], now["exit_at"]), 4))
    return log


def busy(log, day):
    """day 이전 신호로 아직 주문 중이거나 보유 중인 종목. 끝날 때까지 새 주문을 내지 않습니다."""
    return {x["ticker"] for x in log if x["status"] in ("wait", "hold") and x["signal"] != day}


def add(log, items, day):
    """오늘 신호를 새 주문으로 적습니다."""
    skip = busy(log, day)
    seen = {(x["ticker"], x["signal"]) for x in log}
    for i in items:
        if i["ticker"] not in skip and (i["ticker"], day) not in seen:
            log.append({"ticker": i["ticker"], "name": i["name"], "signal": day, "close": i["close"],
                        "limit": i["limit"], "rsi": i["rsi"], "status": "wait"})
    return log
