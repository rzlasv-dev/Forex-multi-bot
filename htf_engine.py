from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ict_time import NY_TZ, ensure_utc, get_trading_day_date_ny, get_trading_day_start_utc
from market_data import resample_to_1d, resample_to_1h, resample_to_4h, split_closed_and_live


def find_fractals(df: pd.DataFrame, left: int = 2, right: int = 2) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    if len(df) < left + right + 1:
        return swing_highs, swing_lows

    highs = df["high"].values
    lows = df["low"].values

    for i in range(left, len(df) - right):
        is_high = all(highs[i] > highs[i - j] for j in range(1, left + 1)) and all(
            highs[i] >= highs[i + j] for j in range(1, right + 1)
        )
        is_low = all(lows[i] < lows[i - j] for j in range(1, left + 1)) and all(
            lows[i] <= lows[i + j] for j in range(1, right + 1)
        )
        if is_high:
            swing_highs.append((i, float(highs[i])))
        if is_low:
            swing_lows.append((i, float(lows[i])))
    return swing_highs, swing_lows


def extract_confirmed_swings(
    df: pd.DataFrame, left: int = 2, right: int = 2, min_leg_atr: float = 1.1
) -> tuple[list[tuple[int, float]], list[tuple[int, float]], list[tuple[int, float, str]]]:
    """
    Mengubah fractal mentah menjadi rangkaian Swing High / Swing Low struktural
    yang saling bergantian (H-L-H-L) dengan filter amplitudo >= min_leg_atr * ATR.
    """
    raw_sh, raw_sl = find_fractals(df, left=left, right=right)
    if not raw_sh and not raw_sl:
        return [], [], []

    combined = [(idx, val, "HIGH") for idx, val in raw_sh] + [
        (idx, val, "LOW") for idx, val in raw_sl
    ]
    combined.sort(key=lambda x: x[0])

    atr_vals = df["atr"].values if "atr" in df.columns else np.ones(len(df))
    swings: list[tuple[int, float, str]] = []

    for idx, val, kind in combined:
        if not swings:
            swings.append((idx, val, kind))
            continue

        prev_idx, prev_val, prev_kind = swings[-1]
        if kind == prev_kind:
            if (kind == "HIGH" and val > prev_val) or (kind == "LOW" and val < prev_val):
                swings[-1] = (idx, val, kind)
        else:
            local_atr = max(float(atr_vals[idx]), 1e-9)
            if abs(val - prev_val) >= (min_leg_atr * local_atr):
                swings.append((idx, val, kind))

    # Jika market sangat flat sehingga < 2 swing lolos filter, turunkan ambang satu kali
    if len(swings) < 2 and min_leg_atr > 0.5:
        return extract_confirmed_swings(df, left=left, right=right, min_leg_atr=0.5)

    sh_out = [(idx, val) for idx, val, kind in swings if kind == "HIGH"]
    sl_out = [(idx, val) for idx, val, kind in swings if kind == "LOW"]
    return sh_out, sl_out, swings


def extract_dealing_range(closed_df: pd.DataFrame, atr_ref: float, lookback_bars: int = 72) -> dict:
    """
    Menentukan Active Dealing Range berdasarkan BOS struktural terakhir
    (origin impulse ke ekstrem baru), bukan pasangan 5-bar fractal acak atau 45-bar Donchian.
    """
    if len(closed_df) < 10:
        return {"sh": None, "sl": None, "eq": None, "last_bos_dir": None, "last_bos_idx": None}

    sub = closed_df.iloc[-min(len(closed_df), lookback_bars):].reset_index(drop=True)
    sh_list, sl_list, _ = extract_confirmed_swings(sub, left=2, right=2, min_leg_atr=1.1)

    last_bos_dir = None
    last_bos_idx = None
    origin_val = None
    broken_level = None
    # BOS hanya dicatat SEKALI per swing, pada bar pertama yang close menembusnya.
    # (Sebelumnya BOS "terulang" di setiap bar yang close di atas SH lama sehingga
    #  last_bos_idx bergeser maju dan wick puncak impuls terbuang dari dealing range.)
    broken_sh_idx: set[int] = set()
    broken_sl_idx: set[int] = set()

    for bar_idx in range(4, len(sub)):
        close_val = float(sub.iloc[bar_idx]["close"])
        prior_sh = [(idx, val) for idx, val in sh_list if idx <= bar_idx - 2]
        prior_sl = [(idx, val) for idx, val in sl_list if idx <= bar_idx - 2]

        if prior_sh:
            sh_idx, sh_val = prior_sh[-1]
            if close_val > sh_val and sh_idx not in broken_sh_idx:
                broken_sh_idx.add(sh_idx)
                lows_between = [val for idx, val in sl_list if sh_idx <= idx < bar_idx]
                leg_low = min(lows_between) if lows_between else float(sub.iloc[sh_idx:bar_idx + 1]["low"].min())
                last_bos_dir = "BULLISH"
                last_bos_idx = bar_idx
                origin_val = leg_low
                broken_level = sh_val

        if prior_sl:
            sl_idx, sl_val = prior_sl[-1]
            if close_val < sl_val and sl_idx not in broken_sl_idx:
                broken_sl_idx.add(sl_idx)
                highs_between = [val for idx, val in sh_list if sl_idx <= idx < bar_idx]
                leg_high = max(highs_between) if highs_between else float(sub.iloc[sl_idx:bar_idx + 1]["high"].max())
                last_bos_dir = "BEARISH"
                last_bos_idx = bar_idx
                origin_val = leg_high
                broken_level = sl_val

    if last_bos_dir == "BULLISH" and last_bos_idx is not None and origin_val is not None:
        active_high = max(float(broken_level), float(sub.iloc[last_bos_idx:]["high"].max()))
        active_low = float(origin_val)
        if active_high > active_low:
            return {
                "sh": active_high,
                "sl": active_low,
                "eq": (active_high + active_low) / 2.0,
                "last_bos_dir": "BULLISH",
                "last_bos_idx": last_bos_idx,
            }

    if last_bos_dir == "BEARISH" and last_bos_idx is not None and origin_val is not None:
        active_low = min(float(broken_level), float(sub.iloc[last_bos_idx:]["low"].min()))
        active_high = float(origin_val)
        if active_high > active_low:
            return {
                "sh": active_high,
                "sl": active_low,
                "eq": (active_high + active_low) / 2.0,
                "last_bos_dir": "BEARISH",
                "last_bos_idx": last_bos_idx,
            }

    # Konsolidasi tanpa BOS baru: pakai pasangan swing terkonfirmasi terakhir yang cukup lebar
    min_span = max(0.8 * atr_ref, 1e-9)
    if sh_list and sl_list:
        cand_sh = sh_list[-1][1]
        cand_sl = sl_list[-1][1]
        if cand_sh > cand_sl and (cand_sh - cand_sl) >= min_span:
            return {
                "sh": cand_sh,
                "sl": cand_sl,
                "eq": (cand_sh + cand_sl) / 2.0,
                "last_bos_dir": None,
                "last_bos_idx": None,
            }

        recent_sh = max(val for _, val in sh_list[-3:])
        recent_sl = min(val for _, val in sl_list[-3:])
        if recent_sh > recent_sl and (recent_sh - recent_sl) >= min_span:
            return {
                "sh": recent_sh,
                "sl": recent_sl,
                "eq": (recent_sh + recent_sl) / 2.0,
                "last_bos_dir": None,
                "last_bos_idx": None,
            }

    sh_val = float(sub["high"].max())
    sl_val = float(sub["low"].min())
    if sh_val <= sl_val:
        return {"sh": None, "sl": None, "eq": None, "last_bos_dir": None, "last_bos_idx": None}
    return {
        "sh": sh_val,
        "sl": sl_val,
        "eq": (sh_val + sl_val) / 2.0,
        "last_bos_dir": None,
        "last_bos_idx": None,
    }


def extract_liquidity_pools(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame | None = None,
    df_1d: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
) -> dict:
    """
    Memetakan kolam likuiditas ICT nyata berbasis waktu New York (17:00 NY rollover):
    - PDH / PDL (Previous Day High / Low)
    - PWH / PWL (Previous Week High / Low)
    - ASIA_HIGH / ASIA_LOW (19:00 - 23:59 NY)
    - LONDON_HIGH / LONDON_LOW (02:00 - 04:59 NY)
    - EQH / EQL (Equal Highs / Lows pada 1H)
    """
    now_utc = ensure_utc(now_utc)
    now_ny = now_utc.astimezone(NY_TZ)
    tday_start_utc = get_trading_day_start_utc(now_utc)

    df_sorted = df_15m.sort_values("datetime").reset_index(drop=True).copy()
    dt_ny = df_sorted["datetime"].dt.tz_convert(NY_TZ)
    df_sorted["_tday_start"] = [
        pd.Timestamp(get_trading_day_start_utc(ts.to_pydatetime().astimezone(timezone.utc)))
        for ts in df_sorted["datetime"]
    ]
    df_sorted["_ny_hour"] = dt_ny.dt.hour

    tday_ts = pd.Timestamp(tday_start_utc)
    current_day_df = df_sorted[df_sorted["_tday_start"] == tday_ts]
    prior_days_df = df_sorted[df_sorted["_tday_start"] < tday_ts]

    pools: list[dict] = []

    # 1. PDH / PDL dari trading day sebelumnya yang punya minimal 8 bar 15M
    pdh = None
    pdl = None
    if len(prior_days_df) > 0:
        day_counts = prior_days_df.groupby("_tday_start")["close"].count()
        valid_days = [d for d, cnt in day_counts.items() if cnt >= 8]
        if valid_days:
            prev_day = max(valid_days)
            prev_slice = prior_days_df[prior_days_df["_tday_start"] == prev_day]
            pdh = float(prev_slice["high"].max())
            pdl = float(prev_slice["low"].min())

    if (pdh is None or pdl is None) and df_1d is not None and len(df_1d) >= 2:
        closed_1d, _, _ = split_closed_and_live(df_1d, 1440, now_utc)
        if len(closed_1d) > 0:
            prev_bar = closed_1d.iloc[-1]
            pdh = float(prev_bar["high"])
            pdl = float(prev_bar["low"])

    if pdh is not None and pdl is not None:
        pdh_swept = len(current_day_df) > 0 and bool((current_day_df["high"] > pdh).any())
        pdl_swept = len(current_day_df) > 0 and bool((current_day_df["low"] < pdl).any())
        pools.append({"name": "PDH", "side": "BSL", "price": pdh, "swept": pdh_swept, "formed_at": tday_ts})
        pools.append({"name": "PDL", "side": "SSL", "price": pdl, "swept": pdl_swept, "formed_at": tday_ts})

    # 2. PWH / PWL dari Daily
    # Kunci minggu = (label candle + 1 hari) agar candle Minggu malam (pembukaan minggu BARU,
    # berlabel tanggal Minggu UTC / 17:00 NY) masuk ke minggu baru, bukan "minggu lalu".
    if df_1d is not None and len(df_1d) >= 5:
        closed_1d, _, _ = split_closed_and_live(df_1d, 1440, now_utc)
        if len(closed_1d) > 0:
            wk_cal = (closed_1d["datetime"] + pd.Timedelta(days=1)).dt.isocalendar()
            yw = wk_cal["year"].astype(int) * 100 + wk_cal["week"].astype(int)
            curr_iso = get_trading_day_date_ny(now_utc).isocalendar()
            curr_yw = int(curr_iso[0]) * 100 + int(curr_iso[1])
            prev_week_mask = yw < curr_yw
            prev_week_df = closed_1d[prev_week_mask]
            if len(prev_week_df) > 0:
                target_yw = int(yw[prev_week_mask].max())
                pw_slice = prev_week_df[yw[prev_week_mask] == target_yw]
                pwh = float(pw_slice["high"].max())
                pwl = float(pw_slice["low"].min())
                pw_formed = pd.Timestamp(pw_slice["datetime"].max()) + pd.Timedelta(days=1)
                curr_week_df = closed_1d[~prev_week_mask]
                pwh_swept = (len(curr_week_df) > 0 and bool((curr_week_df["high"] > pwh).any())) or (
                    len(current_day_df) > 0 and bool((current_day_df["high"] > pwh).any())
                )
                pwl_swept = (len(curr_week_df) > 0 and bool((curr_week_df["low"] < pwl).any())) or (
                    len(current_day_df) > 0 and bool((current_day_df["low"] < pwl).any())
                )
                pools.append({"name": "PWH", "side": "BSL", "price": pwh, "swept": pwh_swept, "formed_at": pw_formed})
                pools.append({"name": "PWL", "side": "SSL", "price": pwl, "swept": pwl_swept, "formed_at": pw_formed})

    # 3. Asia Range (19:00 - 23:59 NY), aktif setelah 00:00 NY (formed_at = 00:00 NY)
    if 0 <= now_ny.hour < 17 and len(current_day_df) > 0:
        asia_df = current_day_df[current_day_df["_ny_hour"] >= 19]
        if len(asia_df) >= 4:
            asia_h = float(asia_df["high"].max())
            asia_l = float(asia_df["low"].min())
            post_asia = current_day_df[current_day_df["_ny_hour"] < 17]
            asia_h_swept = len(post_asia) > 0 and bool((post_asia["high"] > asia_h).any())
            asia_l_swept = len(post_asia) > 0 and bool((post_asia["low"] < asia_l).any())
            asia_formed = tday_ts + pd.Timedelta(hours=7)
            pools.append({"name": "ASIA_HIGH", "side": "BSL", "price": asia_h, "swept": asia_h_swept, "formed_at": asia_formed})
            pools.append({"name": "ASIA_LOW", "side": "SSL", "price": asia_l, "swept": asia_l_swept, "formed_at": asia_formed})

    # 4. London Range (02:00 - 04:59 NY), aktif setelah 05:00 NY (formed_at = 05:00 NY)
    if 5 <= now_ny.hour < 17 and len(current_day_df) > 0:
        ldn_df = current_day_df[(current_day_df["_ny_hour"] >= 2) & (current_day_df["_ny_hour"] < 5)]
        if len(ldn_df) >= 4:
            ldn_h = float(ldn_df["high"].max())
            ldn_l = float(ldn_df["low"].min())
            post_ldn = current_day_df[(current_day_df["_ny_hour"] >= 5) & (current_day_df["_ny_hour"] < 17)]
            ldn_h_swept = len(post_ldn) > 0 and bool((post_ldn["high"] > ldn_h).any())
            ldn_l_swept = len(post_ldn) > 0 and bool((post_ldn["low"] < ldn_l).any())
            ldn_formed = tday_ts + pd.Timedelta(hours=12)
            pools.append({"name": "LONDON_HIGH", "side": "BSL", "price": ldn_h, "swept": ldn_h_swept, "formed_at": ldn_formed})
            pools.append({"name": "LONDON_LOW", "side": "SSL", "price": ldn_l, "swept": ldn_l_swept, "formed_at": ldn_formed})

    # 5. Equal Highs / Equal Lows (EQH / EQL) dari 1H confirmed swings
    #    formed_at = close bar konfirmasi fractal kedua (i2 + 2 bar kanan)
    if df_1h is None:
        df_1h = resample_to_1h(df_15m, now_utc=now_utc)
    closed_1h, _, _ = split_closed_and_live(df_1h, 60, now_utc)
    if len(closed_1h) >= 12:
        atr_1h = float(closed_1h.iloc[-1]["atr"])
        tol = 0.18 * atr_1h
        sh_1h, sl_1h, _ = extract_confirmed_swings(closed_1h, left=2, right=2, min_leg_atr=0.9)

        for idx_pos in range(len(sh_1h) - 1):
            i1, h1 = sh_1h[idx_pos]
            for j_pos in range(idx_pos + 1, len(sh_1h)):
                i2, h2 = sh_1h[j_pos]
                if i2 - i1 >= 2 and abs(h1 - h2) <= tol:
                    level = max(h1, h2)
                    if i2 + 1 >= len(closed_1h) or not (closed_1h.iloc[i2 + 1:]["high"] > level).any():
                        eq_formed = pd.Timestamp(closed_1h.iloc[i2]["datetime"]) + pd.Timedelta(hours=3)
                        pools.append({"name": "EQH", "side": "BSL", "price": level, "swept": False, "formed_at": eq_formed})
                        break

        for idx_pos in range(len(sl_1h) - 1):
            i1, l1 = sl_1h[idx_pos]
            for j_pos in range(idx_pos + 1, len(sl_1h)):
                i2, l2 = sl_1h[j_pos]
                if i2 - i1 >= 2 and abs(l1 - l2) <= tol:
                    level = min(l1, l2)
                    if i2 + 1 >= len(closed_1h) or not (closed_1h.iloc[i2 + 1:]["low"] < level).any():
                        eq_formed = pd.Timestamp(closed_1h.iloc[i2]["datetime"]) + pd.Timedelta(hours=3)
                        pools.append({"name": "EQL", "side": "SSL", "price": level, "swept": False, "formed_at": eq_formed})
                        break

    by_name = {}
    for p in pools:
        if p["name"] not in by_name:
            by_name[p["name"]] = p

    return {"pools": pools, "by_name": by_name}


def detect_unmitigated_pd_arrays(
    closed_df: pd.DataFrame, tf_label: str, min_fvg_atr: float = 0.20, lookback: int = 40
) -> list[dict]:
    """Mendeteksi FVG & Order Block HTF yang masih unmitigated (belum ditembus close candle)."""
    if len(closed_df) < 5:
        return []

    sub = closed_df.iloc[-min(len(closed_df), lookback):].reset_index(drop=True)
    arrays: list[dict] = []

    for i in range(0, len(sub) - 2):
        c1 = sub.iloc[i]
        c2 = sub.iloc[i + 1]
        c3 = sub.iloc[i + 2]
        atr_val = float(c2["atr"]) if "atr" in c2 else float(sub.iloc[-1]["atr"])
        after = sub.iloc[i + 3:]

        # Bullish FVG
        gap_bull = float(c3["low"]) - float(c1["high"])
        if float(c2["close"]) > float(c2["open"]) and gap_bull >= (min_fvg_atr * atr_val):
            bot = float(c1["high"])
            top = float(c3["low"])
            if len(after) == 0 or not (after["close"] < bot).any():
                arrays.append(
                    {
                        "tf": tf_label,
                        "type": "FVG",
                        "direction": "BULLISH",
                        "bot": bot,
                        "top": top,
                        "ce": (bot + top) / 2.0,
                        "datetime": c2["datetime"],
                    }
                )

        # Bearish FVG
        gap_bear = float(c1["low"]) - float(c3["high"])
        if float(c2["close"]) < float(c2["open"]) and gap_bear >= (min_fvg_atr * atr_val):
            bot = float(c3["high"])
            top = float(c1["low"])
            if len(after) == 0 or not (after["close"] > top).any():
                arrays.append(
                    {
                        "tf": tf_label,
                        "type": "FVG",
                        "direction": "BEARISH",
                        "bot": bot,
                        "top": top,
                        "ce": (bot + top) / 2.0,
                        "datetime": c2["datetime"],
                    }
                )

    return arrays[-10:]


def _infer_4h_bias(closed_4h: pd.DataFrame, live_price: float) -> tuple[str, str]:
    if len(closed_4h) < 12:
        return "CONSOLIDATION", "Insufficient 4H"
    atr_4h = float(closed_4h.iloc[-1]["atr"])
    dr_4h = extract_dealing_range(closed_4h, atr_4h, lookback_bars=60)
    if dr_4h["last_bos_dir"] == "BULLISH":
        return "BULLISH", "4H BOS"
    if dr_4h["last_bos_dir"] == "BEARISH":
        return "BEARISH", "4H BOS"

    pd_4h = detect_unmitigated_pd_arrays(closed_4h, "4H", min_fvg_atr=0.20, lookback=30)
    for arr in reversed(pd_4h):
        if arr["bot"] <= live_price <= arr["top"]:
            return arr["direction"], f"Inside 4H {arr['type']}"
    return "CONSOLIDATION", "4H Range"


def analyze_htf_narrative(
    df_15m: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    df_1d: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
) -> dict:
    """
    Mesin Narasi HTF ICT Lengkap (1D + 4H + 1H + Session Liquidity Pools).
    Menghilangkan EMA50 fallback dan memisahkan CONSOLIDATION secara eksplisit.
    """
    now_utc = ensure_utc(now_utc)
    df_15m_sorted = df_15m.sort_values("datetime").reset_index(drop=True)
    live_price = float(df_15m_sorted.iloc[-1]["close"])

    df_1h = resample_to_1h(df_15m_sorted, now_utc=now_utc)
    closed_1h, live_1h, has_live_1h = split_closed_and_live(df_1h, 60, now_utc)

    if df_4h is None:
        df_4h = resample_to_4h(df_15m_sorted)
    closed_4h, _, _ = split_closed_and_live(df_4h, 240, now_utc)

    if df_1d is None and len(df_15m_sorted) >= 96:
        df_1d = resample_to_1d(df_15m_sorted)

    liq = extract_liquidity_pools(df_15m_sorted, df_1h=df_1h, df_1d=df_1d, now_utc=now_utc)

    if len(closed_1h) < 16:
        return {
            "bias": "CONSOLIDATION",
            "model": "Wait",
            "zone": "EQ",
            "sh": None,
            "sl": None,
            "eq": None,
            "bull_retracement": 0.5,
            "bear_retracement": 0.5,
            "bias_4h": "CONSOLIDATION",
            "liquidity": liq,
            "dol_above": [],
            "dol_below": [],
            "htf_pd_arrays": [],
            "in_htf_bull_pd": False,
            "in_htf_bear_pd": False,
        }

    atr_1h = float(closed_1h.iloc[-1]["atr"])
    dr_1h = extract_dealing_range(closed_1h, atr_1h, lookback_bars=72)
    active_sh = dr_1h["sh"]
    active_sl = dr_1h["sl"]

    if active_sh is None or active_sl is None or active_sh <= active_sl:
        return {
            "bias": "CONSOLIDATION",
            "model": "Wait",
            "zone": "EQ",
            "sh": None,
            "sl": None,
            "eq": None,
            "bull_retracement": 0.5,
            "bear_retracement": 0.5,
            "bias_4h": "CONSOLIDATION",
            "liquidity": liq,
            "dol_above": [],
            "dol_below": [],
            "htf_pd_arrays": [],
            "in_htf_bull_pd": False,
            "in_htf_bear_pd": False,
        }

    # Perluas range aktif hanya jika candle 1H berjalan melewati ekstrem (untuk zona EQ akurat)
    if has_live_1h:
        active_sh = max(active_sh, float(live_1h["high"]))
        active_sl = min(active_sl, float(live_1h["low"]))
    active_eq = (active_sh + active_sl) / 2.0
    zone = "DISCOUNT" if live_price <= active_eq else "PREMIUM"
    htf_range = max(active_sh - active_sl, 1e-9)
    bull_ret = (active_sh - live_price) / htf_range
    bear_ret = (live_price - active_sl) / htf_range

    # Deteksi Sweep 1H (pada 4 jam terakhir atau live 1H wick reclaim)
    struct_1h = closed_1h.iloc[:-4].reset_index(drop=True) if len(closed_1h) > 20 else closed_1h.iloc[:-2]
    action_1h = closed_1h.iloc[-4:].reset_index(drop=True)
    dr_prev = extract_dealing_range(struct_1h, atr_1h, lookback_bars=68)
    ref_sh = dr_prev["sh"] or active_sh
    ref_sl = dr_prev["sl"] or active_sl

    last_1h = closed_1h.iloc[-1]
    ssl_idx_list = [idx for idx, row in action_1h.iterrows() if float(row["low"]) < ref_sl]
    bsl_idx_list = [idx for idx, row in action_1h.iterrows() if float(row["high"]) > ref_sh]
    last_ssl_idx = ssl_idx_list[-1] if ssl_idx_list else None
    last_bsl_idx = bsl_idx_list[-1] if bsl_idx_list else None

    htf_swept_ssl = (
        last_ssl_idx is not None
        and float(last_1h["close"]) > ref_sl
        and (action_1h.loc[last_ssl_idx:, "close"] < ref_sl).sum() <= 1
    )
    htf_swept_bsl = (
        last_bsl_idx is not None
        and float(last_1h["close"]) < ref_sh
        and (action_1h.loc[last_bsl_idx:, "close"] > ref_sh).sum() <= 1
    )

    # Kesadaran live 1H wick sweep terhadap level 1H / PDL / Asia Low
    live_ssl_sweep = False
    live_bsl_sweep = False
    if has_live_1h:
        ssl_refs = [ref_sl] + [
            p["price"] for p in liq["pools"] if p["side"] == "SSL" and p["name"] in ("PDL", "ASIA_LOW", "LONDON_LOW")
        ]
        bsl_refs = [ref_sh] + [
            p["price"] for p in liq["pools"] if p["side"] == "BSL" and p["name"] in ("PDH", "ASIA_HIGH", "LONDON_HIGH")
        ]
        prev_1h_low = float(last_1h["low"])
        prev_1h_high = float(last_1h["high"])
        l1h_low = float(live_1h["low"])
        l1h_high = float(live_1h["high"])
        l1h_close = float(live_1h["close"])

        for ref in ssl_refs:
            if (l1h_low < ref or prev_1h_low < ref) and l1h_close > ref and float(last_1h["close"]) >= ref - 1.5 * atr_1h:
                live_ssl_sweep = True
                break
        for ref in bsl_refs:
            if (l1h_high > ref or prev_1h_high > ref) and l1h_close < ref and float(last_1h["close"]) <= ref + 1.5 * atr_1h:
                live_bsl_sweep = True
                break

    bias_4h, model_4h = _infer_4h_bias(closed_4h, live_price)
    pd_4h = detect_unmitigated_pd_arrays(closed_4h, "4H", min_fvg_atr=0.20, lookback=30)
    pd_1h = detect_unmitigated_pd_arrays(closed_1h, "1H", min_fvg_atr=0.20, lookback=40)
    htf_pd_arrays = pd_4h + pd_1h

    in_htf_bull_pd = any(arr["direction"] == "BULLISH" and arr["bot"] <= live_price <= arr["top"] for arr in htf_pd_arrays)
    in_htf_bear_pd = any(arr["direction"] == "BEARISH" and arr["bot"] <= live_price <= arr["top"] for arr in htf_pd_arrays)

    # Tentukan bias struktural akhir tanpa fallback EMA50
    if htf_swept_ssl and htf_swept_bsl:
        if last_ssl_idx > last_bsl_idx:
            bias, model = "BULLISH", "1H SSL Sweep"
        elif last_bsl_idx > last_ssl_idx:
            bias, model = "BEARISH", "1H BSL Sweep"
        else:
            bias, model = "CONSOLIDATION", "1H Whipsaw"
    elif htf_swept_ssl:
        bias, model = "BULLISH", "1H SSL Sweep"
    elif htf_swept_bsl:
        bias, model = "BEARISH", "1H BSL Sweep"
    elif live_ssl_sweep and not live_bsl_sweep:
        bias, model = "BULLISH", "Live 1H SSL Sweep"
    elif live_bsl_sweep and not live_ssl_sweep:
        bias, model = "BEARISH", "Live 1H BSL Sweep"
    elif dr_1h["last_bos_dir"] == "BULLISH":
        bias, model = "BULLISH", f"1H BOS ({model_4h})" if bias_4h == "BULLISH" else "1H BOS"
    elif dr_1h["last_bos_dir"] == "BEARISH":
        bias, model = "BEARISH", f"1H BOS ({model_4h})" if bias_4h == "BEARISH" else "1H BOS"
    elif bias_4h in ("BULLISH", "BEARISH"):
        bias, model = bias_4h, model_4h
    else:
        bias, model = "CONSOLIDATION", "Range / Seek & Destroy"

    # Urutkan Draw on Liquidity (DOL) yang belum tersapu di atas/bawah live_price
    bsl_candidates = [
        {"name": p["name"], "price": p["price"]}
        for p in liq["pools"]
        if p["side"] == "BSL" and not p["swept"] and p["price"] > live_price
    ]
    if active_sh > live_price:
        bsl_candidates.append({"name": "1H_SWING_HIGH", "price": active_sh})

    ssl_candidates = [
        {"name": p["name"], "price": p["price"]}
        for p in liq["pools"]
        if p["side"] == "SSL" and not p["swept"] and p["price"] < live_price
    ]
    if active_sl < live_price:
        ssl_candidates.append({"name": "1H_SWING_LOW", "price": active_sl})

    dol_above = sorted(bsl_candidates, key=lambda x: x["price"])
    dol_below = sorted(ssl_candidates, key=lambda x: x["price"], reverse=True)

    return {
        "bias": bias,
        "model": model,
        "zone": zone,
        "sh": active_sh,
        "sl": active_sl,
        "eq": active_eq,
        "bull_retracement": bull_ret,
        "bear_retracement": bear_ret,
        "bias_4h": bias_4h,
        "liquidity": liq,
        "dol_above": dol_above,
        "dol_below": dol_below,
        "htf_pd_arrays": htf_pd_arrays,
        "in_htf_bull_pd": in_htf_bull_pd,
        "in_htf_bear_pd": in_htf_bear_pd,
    }


def analyze_htf_1h(df_15m: pd.DataFrame, now_utc: datetime | None = None) -> dict:
    """Wrapper kompatibel ke analyze_htf_narrative untuk pemanggilan ringan."""
    return analyze_htf_narrative(df_15m, now_utc=now_utc)
