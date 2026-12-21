"""추세 눌림목 규칙. 스캔(마지막 날)과 백테스트(모든 날)가 같은 계산을 씁니다."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday

from .config import RULES


def _high_age(high, n):
    """최근 n일 최고가가 며칠 전이었는지."""
    a = high.to_numpy()
    out = np.full(a.shape, np.nan)
    if len(a) >= n:
        w = np.lib.stride_tricks.sliding_window_view(np.where(np.isnan(a), -np.inf, a), n, axis=0)
        out[n - 1:] = np.argmax(w[..., ::-1], axis=-1)
    return pd.DataFrame(out, index=high.index, columns=high.columns)


def _scale(x, lo, hi):
    return ((x - lo) / (hi - lo)).clip(0, 1)


def compute(panel, r=RULES):
    """각 (날짜, 종목)의 신호 여부, 진입가, 목표가, 손절가, 점수."""
    o, h, l, c, v = (panel[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    stocks = [t for t in c.columns if t != "SPY"]
    o, h, l, c, v = (x[stocks] for x in (o, h, l, c, v))
    traded = panel["Traded"][stocks]

    fast, mid, long_ = (c.rolling(n).mean() for n in (r.sma_fast, r.sma_mid, r.sma_long))
    prev = c.shift(1)
    tr = np.fmax(h - l, np.fmax((h - prev).abs(), (l - prev).abs()))
    atr = tr.ewm(alpha=1 / r.atr_days, min_periods=r.atr_days, adjust=False).mean()
    swing_high = h.rolling(r.swing_days).max()
    drop = 1 - c / swing_high

    liquid = (c >= r.min_price) & ((c * v).rolling(20).mean() >= r.min_dollar_volume)
    uptrend = (c > long_) & (mid > long_) & (long_ > long_.shift(r.slope_days))
    touched = (l <= fast).rolling(r.touch_days).max() == 1
    pullback = (
        touched
        & (c >= mid * (1 - r.mid_tolerance))
        & (drop >= r.min_pullback) & (drop <= r.max_pullback)
        & (_high_age(h, r.swing_days) >= r.min_high_age)
        & ((c / prev - 1).rolling(r.shock_days).min() > -r.max_one_day_drop)
    )

    entry = h + 0.01
    stop = l.rolling(r.stop_low_days).min() - r.stop_atr_buffer * atr
    target = swing_high
    risk = (entry - stop) / entry
    rr = (target - entry) / (entry - stop)
    plan_ok = (risk >= r.min_risk) & (risk <= r.max_risk) & (rr >= r.min_reward_risk)

    strength = (c / c.shift(126) - 1).where(traded).rank(axis=1, pct=True)
    dry = v.rolling(5).mean() / v.rolling(50).mean()
    day_pos = ((c - l) / (h - l)).where(h > l, 0.5)
    score = (
        40 * strength                              # 6개월 상대강도 (전체 종목 중 순위)
        + 20 * _scale(mid / long_ - 1, 0, 0.20)    # 추세의 힘
        + 15 * (1 - _scale(dry, 0.6, 1.2))         # 조정 중 거래량 감소
        + 15 * _scale(rr, 2, 4)                    # 손익비
        + 10 * day_pos                             # 당일 종가가 고가에 가까운 정도
    )
    return {
        "signal": liquid & uptrend & pullback & plan_ok & traded & score.notna(),
        "entry": entry, "target": target, "stop": stop, "risk": risk, "rr": rr, "score": score,
    }


def is_expiration(day):
    """월간 옵션 만기일(셋째 금요일)인지. 그날이 휴장이면 전날인 목요일이 만기입니다."""
    first = day.replace(day=1)
    expiry = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
    juneteenth = (expiry.month, expiry.day) == (6, 19)
    if juneteenth or len(GoodFriday.dates(expiry, expiry)):
        expiry -= pd.Timedelta(days=1)
    return day == expiry
