"""지수 구성종목과 과거 S&P 500 편입 기록을 모읍니다."""
import csv
import io
import re
import urllib.request
from pathlib import Path

import pandas as pd

from .config import INDEXES

CACHE = Path(__file__).resolve().parent.parent / "data" / "universe.csv"
COLUMNS = ["ticker", "name", "sector", "source"]

SP500_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
# 위키백과의 종목 표가 본문과 목록 문서 사이를 옮겨 다녀서 차례로 확인합니다.
NDX_URLS = [
    "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
    "https://en.wikipedia.org/wiki/Nasdaq-100",
    "https://raw.githubusercontent.com/Gary-Strauss/NASDAQ100_Constituents/HEAD/data/nasdaq100_constituents.csv",
]
IWM_URL = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/latest-holdings.csv"

SOURCES = {"sp500": "S&P 500", "ndx100": "나스닥 100", "r2000": "러셀 2000"}
MIN_ROWS = {"sp500": 480, "ndx100": 90, "r2000": 1500}

# iShares 파일은 클래스 주식을 구분 기호 없이 적습니다.
ISHARES_FIX = {"MOGA": "MOG-A", "CRDA": "CRD-A", "GEFB": "GEF-B", "BFA": "BF-A", "BFB": "BF-B"}
SECTOR_FIX = {
    "Communication": "Communication Services",
    "Technology": "Information Technology",
    "Telecommunications": "Communication Services",
    "Basic Materials": "Materials",
    "Consumer Discretionary ": "Consumer Discretionary",
}


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "setup-scanner/1.0 (https://github.com/kiwi-content/invest)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8-sig", errors="replace")


def _yahoo(symbol):
    return str(symbol).strip().upper().replace(".", "-").replace("/", "-")


def _frame(rows, source):
    df = pd.DataFrame(rows, columns=["ticker", "name", "sector"])
    df["ticker"] = df["ticker"].map(_yahoo)
    df = df[df["ticker"].str.fullmatch(r"[A-Z]{1,5}(-[A-Z])?")]
    df["sector"] = df["sector"].fillna("").map(lambda s: SECTOR_FIX.get(s, s))
    df["source"] = source
    return df.drop_duplicates("ticker")


def parse_sp500(text):
    df = pd.read_csv(io.StringIO(text))
    return _frame(df[["Symbol", "Security", "GICS Sector"]].values.tolist(), "sp500")


def parse_ndx(text):
    if text.startswith("Ticker,"):
        tables = [pd.read_csv(io.StringIO(text))]
    else:
        tables = pd.read_html(io.StringIO(text))
    for t in tables:
        cols = [str(c) for c in t.columns]
        symbol = next((c for c in cols if c in ("Ticker", "Symbol")), None)
        sector = next((c for c in cols if "Industry" in c or "Sector" in c), None)
        if symbol and "Company" in cols and len(t) >= 90:
            t.columns = cols
            t["_s"] = t[sector] if sector else ""
            return _frame(t[[symbol, "Company", "_s"]].values.tolist(), "ndx100")
    raise ValueError("구성종목 표를 찾지 못함")


def _tidy(name):
    name = name.title() if name.isupper() else name
    name = re.sub(r"\b(Inc|Corp|Ltd|Plc|Class [A-C]|Co)\b\.?", "", name)
    return re.sub(r"\s+", " ", name).strip(" ,")


def parse_iwm(text):
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.replace('"', "").startswith("Ticker,Name")), None)
    if start is None:
        raise ValueError("CSV 머리글을 찾지 못함")
    rows = []
    for r in csv.DictReader(lines[start:]):
        if (r.get("Asset Class") or "").strip() != "Equity":
            continue
        if "NO MARKET" in (r.get("Exchange") or "").upper():
            continue
        t = (r.get("Ticker") or "").strip()
        rows.append([ISHARES_FIX.get(t, t), _tidy(r.get("Name") or ""), (r.get("Sector") or "").strip()])
    return _frame(rows, "r2000")


LOADERS = {"sp500": ([SP500_URL], parse_sp500), "ndx100": (NDX_URLS, parse_ndx), "r2000": ([IWM_URL], parse_iwm)}


def _fetch(key, urls, parse, get):
    for url in urls:
        try:
            df = parse(get(url))
            if len(df) < MIN_ROWS[key]:
                raise ValueError(f"{len(df)}개뿐")
            return df
        except Exception as e:
            print(f"[구성종목] {SOURCES[key]} 실패 ({url}): {e}")
    return None


def load_universe(get=_get, cache=CACHE, indexes=INDEXES):
    """(구성종목 표, 경고 목록). 목록을 새로 못 받으면 지난번에 저장한 목록을 씁니다."""
    old = pd.read_csv(cache, keep_default_na=False) if cache.exists() else pd.DataFrame(columns=COLUMNS)
    parts, warnings = [], []
    for key in indexes:
        urls, parse = LOADERS[key]
        df = _fetch(key, urls, parse, get)
        if df is None:
            df = old[old["source"] == key]
            if df.empty:
                warnings.append(f"{SOURCES[key]} 목록을 받지 못해 이번 스캔에서 빠졌습니다.")
            else:
                warnings.append(f"{SOURCES[key]}은 지난번에 저장한 목록으로 스캔했습니다.")
        print(f"[구성종목] {SOURCES[key]}: {len(df)}개")
        parts.append(df[COLUMNS])
    full = pd.concat(parts, ignore_index=True)
    if full.empty:
        raise SystemExit("구성종목을 하나도 받지 못했습니다.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(cache, index=False)
    return full.drop_duplicates("ticker").set_index("ticker"), warnings


HISTORY_URL = "https://raw.githubusercontent.com/louissll/sp500-historical-constituents/HEAD/sp500_ticker_start_end.csv"


def load_membership(since, get=_get):
    """since 이후 S&P 500에 들어 있던 모든 종목과 편입 기간. 티커가 바뀐 회사는 마지막 티커로 찾습니다."""
    df = pd.read_csv(io.StringIO(get(HISTORY_URL)), keep_default_na=False)
    # 같은 회사가 티커를 바꾼 날 바로 이어지는 기록만 연결합니다(GOOG와 GOOGL처럼 함께 있는 종목은 그대로).
    following = {(e, a): (t, b) for e, a, b, t in zip(df["entity_id"], df["start_date"], df["end_date"], df["ticker"])}

    def latest(row):
        ticker, end = row["ticker"], row["end_date"]
        while end and (row["entity_id"], end) in following:
            ticker, end = following[(row["entity_id"], end)]
        return _yahoo(ticker)

    df["ticker"] = df.apply(latest, axis=1)
    df["start"] = pd.to_datetime(df["start_date"])
    df["end"] = pd.to_datetime(df["end_date"].replace("", "2100-01-01"))   # end는 빠진 첫날
    return df.loc[df["end"] > pd.Timestamp(since), ["ticker", "start", "end"]]
