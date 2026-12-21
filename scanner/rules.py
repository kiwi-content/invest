"""과매도 지정가 규칙. 스캔, 모의 기록, 백테스트가 같은 계산을 씁니다."""
import numpy as np

from .config import RULES


def compute(panel, r=RULES):
    """각 (날짜, 종목)의 신호 여부, 지정가, 2일 RSI, 매도 신호."""
    c = panel["Close"].drop(columns="SPY")
    v, traded = panel["Volume"][c.columns], panel["Traded"][c.columns]
    change = c.diff()
    gain = change.clip(lower=0).ewm(alpha=0.5, min_periods=2, adjust=False).mean()
    loss = (-change).clip(lower=0).ewm(alpha=0.5, min_periods=2, adjust=False).mean()
    rsi = 100 * gain / (gain + loss + 1e-12)
    liquid = (c > r.min_price) & ((c * v).rolling(20).mean() > r.min_dollar_volume)
    return {
        "signal": liquid & traded & (c > c.rolling(r.sma_long).mean()) & (rsi < r.rsi_max),
        "limit": c * (1 - r.discount),
        "rsi": rsi,
        "exit": c > c.rolling(r.exit_sma).mean(),
    }


def follow(o, l, c, sell, s, limit, r=RULES):
    """s일 종가 뒤에 낸 주문이 지금까지 어떻게 됐는지.

    상태: wait(주문 중), miss(미체결), hold(보유), sell(다음 시가에 매도), done(매도 완료)
    """
    i, last = s + 1, len(c) - 1
    if i > last:
        return {"status": "wait"}
    if np.isnan(c[i]):
        return {"status": "miss"}
    if o[i] <= limit:
        fill = o[i]
    elif l[i] < limit * (1 - r.fill_margin):
        fill = limit
    else:
        return {"status": "miss"}
    out = {"fill_at": i, "fill": float(fill)}
    for t in range(i, last + 1):
        if np.isnan(c[t]):                       # 거래가 끊기면 마지막 종가로 정리
            return _close(out, t, c[t - 1], r)
        if sell[t] or t - i + 1 >= r.max_hold_days:
            if t == last:
                return {**out, "status": "sell"}
            return _close(out, t + 1, c[t] if np.isnan(o[t + 1]) else o[t + 1], r)
    return {**out, "status": "hold"}


def _close(out, t, price, r):
    ret = price * (1 - r.cost_per_side) / (out["fill"] * (1 + r.cost_per_side)) - 1
    return {**out, "status": "done", "exit_at": t, "exit": float(price), "ret": float(ret)}


def market_return(spy_open, spy_close, fill_at, exit_at):
    """같은 기간 SPY: 체결일 종가부터 매도일 시가까지."""
    return float(spy_open[exit_at] / spy_close[fill_at] - 1)
