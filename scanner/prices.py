"""yfinance로 일봉을 받아 (날짜 x 종목) 표로 정리합니다."""
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

FIELDS = ["Open", "High", "Low", "Close", "Volume"]
NY = ZoneInfo("America/New_York")
BENCHMARK = "SPY"


def download(tickers, days, batch=100, threads=4, pause=1.0, retries=2, now=None):
    """{필드: 표}. 가격은 액면분할만 반영하고 배당은 반영하지 않아 실제 호가와 맞습니다."""
    now = now or datetime.now(NY)
    start = (now - timedelta(days=days)).date().isoformat()
    todo = sorted(set(tickers) | {BENCHMARK})
    got = {}
    for attempt in range(retries + 1):
        if attempt:
            print(f"[시세] 못 받은 {len(todo)}개 다시 시도 ({attempt}/{retries})")
            time.sleep(pause * 20)
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            df = yf.download(chunk, start=start, auto_adjust=False, group_by="ticker",
                             threads=threads, progress=False, timeout=30)
            before = len(got)
            if df is not None and not df.empty:
                for t in chunk:
                    if t in df.columns.get_level_values(0):
                        one = df[t].dropna(subset=["Close"])
                        if len(one):
                            got[t] = one[FIELDS]
            print(f"[시세] {min(i + batch, len(todo))}/{len(todo)} (누적 {len(got)}개)", flush=True)
            # 절반도 못 받았으면 요청 제한일 가능성이 커서 1분 쉽니다.
            limited = len(chunk) >= 20 and len(got) - before < len(chunk) / 2
            time.sleep(pause * 60 if limited else pause)
        todo = [t for t in todo if t not in got]
        if not todo:
            break
    if BENCHMARK not in got:
        raise SystemExit("시세를 받지 못했습니다. 야후 접속이 막혔거나 요청 제한에 걸렸습니다.")
    return to_panel(got, now), todo


def to_panel(got, now):
    wide = pd.concat(got, axis=1)
    idx = pd.DatetimeIndex(wide.index)
    wide.index = (idx.tz_localize(None) if idx.tz else idx).normalize()
    wide = wide[~wide.index.duplicated(keep="last")].sort_index()
    wide = wide[wide[(BENCHMARK, "Close")].notna()]
    # 장중에 실행하면 오늘 봉은 아직 확정이 아니므로 버립니다.
    if wide.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 10):
        wide = wide.iloc[:-1]
    panel = {f: wide.xs(f, axis=1, level=1).astype(float) for f in FIELDS}
    panel["Traded"] = panel["Close"].notna()
    # 하루 이틀 빠진 봉 때문에 이동평균이 끊기지 않게 직전 종가로 메웁니다.
    close = panel["Close"].ffill(limit=3)
    for f in ("Open", "High", "Low"):
        panel[f] = panel[f].fillna(close)
    panel["Close"] = close
    panel["Volume"] = panel["Volume"].fillna(0).where(close.notna())
    return panel
