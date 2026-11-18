from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ict_time import NY_TZ, ensure_utc, get_trading_day_start_utc

OUTPUTSIZE_15M = 500   # ~125 jam (> 5 hari trading)
OUTPUTSIZE_5M = 120    # 10 jam M5
OUTPUTSIZE_4H = 120    # ~20 hari trading 4H
OUTPUTSIZE_1D = 35     # ~5 minggu Daily

CACHE_TTL_4H = 900     # 15 menit (selaras bar 15M agar BOS 4H tidak telat hingga 1 jam)
CACHE_TTL_1D = 14400   # 4 jam
MIN_API_GAP_SECONDS = 1.0


def _collect_secrets() -> tuple[str, ...]:
    secrets = []
    for env_name in ("TWELVE_API_KEY", "TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID"):
        val = os.getenv(env_name)
        if val:
            secrets.append(val)
    return tuple(secrets)


def sanitize_log(text: object, extra_secrets: tuple[str, ...] = ()) -> str:
    safe_text = str(text)
    for secret in _collect_secrets() + tuple(s for s in extra_secrets if s):
        safe_text = safe_text.replace(secret, "***REDACTED***")
    return safe_text


def create_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if len(df) == 0:
        df["rsi"] = pd.Series(dtype=float)
        df["atr"] = pd.Series(dtype=float)
        return df

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill().clip(lower=1e-6)
    return df


def split_closed_and_live(
    df: pd.DataFrame, tf_minutes: int, now_utc: datetime | None = None
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Memisahkan candle closed dan live berdasarkan timestamp aktual (anti iloc[:-1] buta)."""
    if df is None or len(df) == 0:
        raise ValueError("DataFrame kosong pada split_closed_and_live.")

    df_sorted = df.sort_values("datetime").reset_index(drop=True)
    now_ts = pd.Timestamp(ensure_utc(now_utc))
    closed_mask = (df_sorted["datetime"] + pd.Timedelta(minutes=tf_minutes)) <= now_ts

    closed_df = df_sorted.loc[closed_mask].copy().reset_index(drop=True)
    live_df = df_sorted.loc[~closed_mask]

    if len(live_df) > 0:
        return closed_df, live_df.iloc[-1], True
    if len(closed_df) > 0:
        return closed_df, closed_df.iloc[-1], False
    return closed_df, df_sorted.iloc[-1], False


def resample_to_1h(df_15m: pd.DataFrame, now_utc: datetime | None = None) -> pd.DataFrame:
    df_sorted = df_15m.sort_values("datetime").reset_index(drop=True)
    df_htf = (
        df_sorted.set_index("datetime")
        .resample("1h")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            bar_count=("close", "count"),
        )
    )
    if len(df_htf) > 2 and df_sorted.iloc[0]["datetime"].minute != 0:
        df_htf = df_htf.iloc[1:]

    df_htf = df_htf[df_htf["bar_count"] > 0].dropna(subset=["open", "high", "low", "close"]).reset_index()

    now_ts = pd.Timestamp(ensure_utc(now_utc))
    is_closed_hour = (df_htf["datetime"] + pd.Timedelta(minutes=60)) <= now_ts
    # Bar 1H historis minimal memiliki 2 bar 15M agar anomali rollover tidak membentuk candle palsu
    valid_mask = (~is_closed_hour) | (df_htf["bar_count"] >= 2)
    df_htf = df_htf.loc[valid_mask].reset_index(drop=True)
    return add_indicators(df_htf)


def resample_to_4h(df_15m: pd.DataFrame) -> pd.DataFrame:
    """
    Fallback resampler 15M -> 4H berbasis awal hari trading 17:00 NY
    (dipakai di backtester atau saat endpoint 4H tidak tersedia).
    """
    df_sorted = df_15m.sort_values("datetime").reset_index(drop=True).copy()
    block_starts = []
    for ts in df_sorted["datetime"]:
        dt_utc = ts.to_pydatetime().astimezone(timezone.utc)
        tday_start_utc = get_trading_day_start_utc(dt_utc)
        elapsed_hours = max(0.0, (dt_utc - tday_start_utc).total_seconds() / 3600.0)
        block_idx = int(elapsed_hours // 4)
        block_starts.append(pd.Timestamp(tday_start_utc + timedelta(hours=4 * block_idx)))

    df_sorted["block_4h"] = block_starts
    df_4h = (
        df_sorted.groupby("block_4h", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            bar_count=("close", "count"),
        )
        .rename(columns={"block_4h": "datetime"})
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    if len(df_4h) > 2 and df_4h.iloc[0]["bar_count"] < 8:
        df_4h = df_4h.iloc[1:].reset_index(drop=True)
    return add_indicators(df_4h)


def resample_to_1d(df_15m: pd.DataFrame) -> pd.DataFrame:
    """Fallback resampler 15M -> 1D menggunakan batas hari trading 17:00 NY."""
    df_sorted = df_15m.sort_values("datetime").reset_index(drop=True).copy()
    tday_starts = [
        pd.Timestamp(get_trading_day_start_utc(ts.to_pydatetime().astimezone(timezone.utc)))
        for ts in df_sorted["datetime"]
    ]
    df_sorted["tday_start"] = tday_starts
    df_1d = (
        df_sorted.groupby("tday_start", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            bar_count=("close", "count"),
        )
        .rename(columns={"tday_start": "datetime"})
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return add_indicators(df_1d)


class TwelveDataClient:
    """Klien Twelve Data dengan TTL cache dan pelindung burst rate-limit (8 req/menit)."""

    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
        min_api_gap_seconds: float = MIN_API_GAP_SECONDS,
    ):
        self.api_key = api_key
        self.session = session or create_http_session()
        self.min_api_gap_seconds = min_api_gap_seconds
        self._cache: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
        self._last_request_monotonic: float = 0.0
        self.api_calls_count: int = 0

    def _resolve_api_key(self) -> str | None:
        return self.api_key or os.getenv("TWELVE_API_KEY")

    def _respect_rate_limit(self):
        if self._last_request_monotonic > 0:
            elapsed = time.monotonic() - self._last_request_monotonic
            wait = self.min_api_gap_seconds - elapsed
            if wait > 0:
                time.sleep(wait)
        self._last_request_monotonic = time.monotonic()

    def fetch_series(
        self,
        symbol: str,
        interval: str,
        outputsize: int,
        min_bars: int = 20,
        cache_ttl: int = 0,
        now_monotonic: float | None = None,
    ) -> pd.DataFrame | None:
        now_m = time.monotonic() if now_monotonic is None else now_monotonic
        cache_key = (symbol, interval)
        if cache_ttl > 0 and cache_key in self._cache:
            cached_at, cached_df = self._cache[cache_key]
            if (now_m - cached_at) < cache_ttl:
                return cached_df.copy()

        api_key = self._resolve_api_key()
        if not api_key:
            print("Error: TWELVE_API_KEY belum diset di GitHub Secrets!")
            return None

        self._respect_rate_limit()
        url = "https://api.twelvedata.com/time_series"
        params = {
            "symbol": symbol,
            "interval": interval,
            "outputsize": outputsize,
            "timezone": "UTC",
            "apikey": api_key,
        }
        try:
            self.api_calls_count += 1
            resp = self.session.get(url, params=params, timeout=15)
            if resp.status_code != 200:
                print(
                    f"HTTP {resp.status_code} Twelve Data ({symbol} {interval}): "
                    f"{sanitize_log(resp.text[:300], (api_key,))}"
                )
                return self._fallback_cache(cache_key)
            res = resp.json()
            if "values" not in res:
                err_msg = res.get("message", "Unknown API response")
                print(f"Error Twelve Data ({symbol} {interval}): {sanitize_log(err_msg, (api_key,))}")
                return self._fallback_cache(cache_key)

            df = pd.DataFrame(res["values"]).iloc[::-1].reset_index(drop=True)
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            for col in ("open", "high", "low", "close"):
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df = (
                df.dropna(subset=["datetime", "open", "high", "low", "close"])
                .drop_duplicates(subset=["datetime"], keep="last")
                .sort_values("datetime")
                .reset_index(drop=True)
            )
            if len(df) < min_bars:
                print(f"Data {symbol} ({interval}) terlalu sedikit ({len(df)} baris).")
                return self._fallback_cache(cache_key)

            enriched = add_indicators(df)
            if cache_ttl > 0:
                self._cache[cache_key] = (now_m, enriched.copy())
            return enriched
        except Exception as e:
            print(f"Gagal mengambil {symbol} ({interval}): {sanitize_log(e, (api_key,))}")
            return self._fallback_cache(cache_key)

    def _fallback_cache(self, cache_key: tuple[str, str]) -> pd.DataFrame | None:
        if cache_key in self._cache:
            return self._cache[cache_key][1].copy()
        return None
