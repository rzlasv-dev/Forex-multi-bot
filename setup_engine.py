from __future__ import annotations

from collections import Counter
from datetime import datetime

import pandas as pd

from htf_engine import extract_confirmed_swings, find_fractals
from ict_time import ensure_utc, get_ict_window_info
from market_data import split_closed_and_live
from risk_config import MAX_FVG_FROM_ORIGIN_BARS_15M, SPREAD_USD

# Parameter Displacement & FVG 15M terkalibrasi untuk XAU/USD
# Dilonggarkan setelah log [FUNNEL] live (30 Nov 2026): 100% kandidat gugur di displacement/FVG
DISPLACEMENT_ATR_MULT_15M = 0.70
DISPLACEMENT_BODY_RATIO_15M = 0.55
MIN_FVG_ATR_MULT_15M = 0.15
MAX_DISPLACEMENT_ATR_MULT = 3.20  # Pelindung news spike (CPI/NFP/FOMC)
# Jalur displacement alternatif: candle berrange lebar (>= 1.2 ATR) dengan body >= 50% range
DISPLACEMENT_ALT_RANGE_ATR = 1.20
DISPLACEMENT_ALT_BODY_RATIO = 0.50
SL_ATR_BUFFER_15M = 0.35
POI_SCAN_BARS_15M = 24            # 6 jam (menghindari bug "Vanishing Sweep")
MAX_POI_AGE_BARS_15M = 12         # 3 jam usia POI segar (sebelumnya 6 bar terlalu sempit untuk XAU)
MIN_RR_TP1_15M = 1.4
# Setelah harga menyentuh tepi Limit Zone, setup tetap valid selama harga belum menjauh > X ATR
MAX_RETEST_DRIFT_ATR_15M = 0.8
# Bonus skor untuk setup yang searah bias 1H (setup berlawanan tetap dikirim sebagai Grade B)
HTF_ALIGN_SCORE_BONUS = 50

# Parameter Konfirmasi M5 di dalam POI 15M
DISPLACEMENT_ATR_MULT_5M = 0.80
DISPLACEMENT_BODY_RATIO_5M = 0.55
MIN_FVG_ATR_MULT_5M = 0.15
SL_ATR_BUFFER_5M = 0.30
MAX_FVG_AGE_BARS_5M = 6           # 30 menit (4 bar terlalu sempit untuk loop 5 menit)
MIN_RR_TP1_5M = 1.5


def _is_displacement(c2_body: float, c2_range: float, c2_atr: float, body_mult: float, body_ratio: float) -> bool:
    """
    Displacement = body kuat ATAU candle lebar dengan body dominan, dan bukan news spike ekstrem.
    """
    if c2_range <= 0 or c2_range > (MAX_DISPLACEMENT_ATR_MULT * c2_atr):
        return False
    ratio = c2_body / c2_range
    strong_body = c2_body >= (body_mult * c2_atr) and ratio >= body_ratio
    wide_range = c2_range >= (DISPLACEMENT_ALT_RANGE_ATR * c2_atr) and ratio >= DISPLACEMENT_ALT_BODY_RATIO
    return strong_body or wide_range


def compute_fib_levels(leg_low: float, leg_high: float, direction: str) -> dict | None:
    leg_range = leg_high - leg_low
    if leg_range <= 0:
        return None

    if direction == "BULLISH":
        return {
            "leg_low": leg_low,
            "leg_high": leg_high,
            "range": leg_range,
            "fib_0": leg_high,
            "fib_50": leg_high - 0.50 * leg_range,
            "fib_618": leg_high - 0.618 * leg_range,
            "fib_705": leg_high - 0.705 * leg_range,
            "fib_786": leg_high - 0.786 * leg_range,
            "fib_886": leg_high - 0.886 * leg_range,
            "fib_100": leg_low,
            "ext_neg272": leg_high + 0.272 * leg_range,
            "ext_neg618": leg_high + 0.618 * leg_range,
        }

    return {
        "leg_low": leg_low,
        "leg_high": leg_high,
        "range": leg_range,
        "fib_0": leg_low,
        "fib_50": leg_low + 0.50 * leg_range,
        "fib_618": leg_low + 0.618 * leg_range,
        "fib_705": leg_low + 0.705 * leg_range,
        "fib_786": leg_low + 0.786 * leg_range,
        "fib_886": leg_low + 0.886 * leg_range,
        "fib_100": leg_high,
        "ext_neg272": leg_low - 0.272 * leg_range,
        "ext_neg618": leg_low - 0.618 * leg_range,
    }


def fib_retracement_ratio(price: float, leg_low: float, leg_high: float, direction: str) -> float:
    leg_range = leg_high - leg_low
    if leg_range <= 0:
        return 0.5
    if direction == "BULLISH":
        return (leg_high - price) / leg_range
    return (price - leg_low) / leg_range


def _evaluate_fvg_fib_zone(
    fvg_bot: float, fvg_top: float, fib: dict, direction: str
) -> dict | None:
    """
    Mengevaluasi keselarasan FVG terhadap Fibonacci:
    - Wajib berada di Discount/Premium (>= 0.50).
    - Mendukung OTE (0.618-0.786) dan Extreme Discount/Premium (0.786-0.886) sebagai zona Tier A.
    - Menghasilkan Limit Zone realistis (CE 50% FVG hingga OTE 0.705) agar tidak sering ketinggalan fill.
    """
    ce_fvg = (fvg_bot + fvg_top) / 2.0

    if direction == "BULLISH":
        if fvg_bot > fib["fib_50"]:
            return None
        ote_low, ote_high = fib["fib_786"], fib["fib_618"]
        ext_low, ext_high = fib["fib_886"], fib["fib_786"]

        has_ote = max(fvg_bot, ote_low) <= min(fvg_top, ote_high)
        has_extreme = max(fvg_bot, ext_low) <= min(fvg_top, ext_high)
        has_golden = has_ote or has_extreme

        if has_ote:
            ov_low = max(fvg_bot, ote_low)
            ov_high = min(fvg_top, ote_high)
            optimal_entry = min(max(fib["fib_705"], ov_low), ov_high)
            limit_high = min(max(ce_fvg, optimal_entry), min(fvg_top, fib["fib_50"]))
            limit_low = min(optimal_entry, limit_high)
        elif has_extreme:
            ov_low = max(fvg_bot, ext_low)
            ov_high = min(fvg_top, ext_high)
            optimal_entry = min(max(ce_fvg, ov_low), ov_high)
            limit_high = min(max(ce_fvg, optimal_entry), fvg_top)
            limit_low = min(optimal_entry, limit_high)
        else:
            disc_high = min(fvg_top, fib["fib_50"])
            disc_mid = (fvg_bot + disc_high) / 2.0
            optimal_entry = min(ce_fvg, disc_high)
            limit_low = min(optimal_entry, disc_mid)
            limit_high = disc_high
    else:
        if fvg_top < fib["fib_50"]:
            return None
        ote_low, ote_high = fib["fib_618"], fib["fib_786"]
        ext_low, ext_high = fib["fib_786"], fib["fib_886"]

        has_ote = max(fvg_bot, ote_low) <= min(fvg_top, ote_high)
        has_extreme = max(fvg_bot, ext_low) <= min(fvg_top, ext_high)
        has_golden = has_ote or has_extreme

        if has_ote:
            ov_low = max(fvg_bot, ote_low)
            ov_high = min(fvg_top, ote_high)
            optimal_entry = min(max(fib["fib_705"], ov_low), ov_high)
            limit_low = max(min(ce_fvg, optimal_entry), max(fvg_bot, fib["fib_50"]))
            limit_high = max(optimal_entry, limit_low)
        elif has_extreme:
            ov_low = max(fvg_bot, ext_low)
            ov_high = min(fvg_top, ext_high)
            optimal_entry = min(max(ce_fvg, ov_low), ov_high)
            limit_low = max(min(ce_fvg, optimal_entry), fvg_bot)
            limit_high = max(optimal_entry, limit_low)
        else:
            prem_low = max(fvg_bot, fib["fib_50"])
            prem_mid = (prem_low + fvg_top) / 2.0
            optimal_entry = max(ce_fvg, prem_low)
            limit_low = prem_low
            limit_high = max(optimal_entry, prem_mid)

    ratio = fib_retracement_ratio(optimal_entry, fib["leg_low"], fib["leg_high"], direction)
    if has_ote:
        fib_bucket = f"OTE {ratio:.3f} (0.618-0.786)"
    elif has_extreme or ratio > 0.786:
        fib_bucket = f"Extreme {ratio:.3f} (0.786-0.886)"
    else:
        side_lbl = "Discount" if direction == "BULLISH" else "Premium"
        fib_bucket = f"{side_lbl} {ratio:.3f} (0.50-0.618)"

    return {
        "has_ote": has_ote,
        "has_extreme": has_extreme,
        "has_golden": has_golden,
        "optimal_entry": optimal_entry,
        "limit_low": limit_low,
        "limit_high": limit_high,
        "ce_fvg": ce_fvg,
        "entry_fib_ratio": ratio,
        "fib_tag": fib_bucket,
    }


def _compute_cisd_and_mss(closed_df: pd.DataFrame, origin_idx: int, direction: str) -> tuple[float, float | None]:
    """
    Menghitung level CISD (Change in State of Delivery) dan MSS sebelum origin sweep:
    - Bullish CISD: open dari candle down-close pertama dalam rangkaian delivery turun menuju sweep low.
    - Bearish CISD: open dari candle up-close pertama dalam rangkaian delivery naik menuju sweep high.
    """
    start_cisd = max(0, origin_idx - 6)
    cisd_level = None

    if direction == "BULLISH":
        run_opens = []
        for idx in range(origin_idx, start_cisd - 1, -1):
            row = closed_df.iloc[idx]
            if float(row["close"]) < float(row["open"]):
                run_opens.append(float(row["open"]))
            elif run_opens:
                break
        cisd_level = max(run_opens) if run_opens else float(closed_df.iloc[origin_idx]["high"])

        pre_df = closed_df.iloc[max(0, origin_idx - 20):origin_idx + 1].reset_index(drop=True)
        sh_21, _ = find_fractals(pre_df, left=2, right=1)
        sh_11, _ = find_fractals(pre_df, left=1, right=1)
        candidates = [val for _, val in sh_21] or [val for _, val in sh_11]
        mss_level = candidates[-1] if candidates else None
    else:
        run_opens = []
        for idx in range(origin_idx, start_cisd - 1, -1):
            row = closed_df.iloc[idx]
            if float(row["close"]) > float(row["open"]):
                run_opens.append(float(row["open"]))
            elif run_opens:
                break
        cisd_level = min(run_opens) if run_opens else float(closed_df.iloc[origin_idx]["low"])

        pre_df = closed_df.iloc[max(0, origin_idx - 20):origin_idx + 1].reset_index(drop=True)
        _, sl_21 = find_fractals(pre_df, left=2, right=1)
        _, sl_11 = find_fractals(pre_df, left=1, right=1)
        candidates = [val for _, val in sl_21] or [val for _, val in sl_11]
        mss_level = candidates[-1] if candidates else None

    return cisd_level, mss_level


def _locked_impulse_extreme(
    closed_df: pd.DataFrame, origin_idx: int, c3_idx: int, fvg_top: float, fvg_bot: float, direction: str
) -> float:
    """
    Mengunci ekstrem impulse leg (awal -> puncak sebelum pullback menuju FVG dimulai)
    agar level Fibonacci tidak melar dinamis saat candle baru terbentuk.
    """
    if direction == "BULLISH":
        peak = float(closed_df.iloc[origin_idx:c3_idx + 1]["high"].max())
        for k in range(c3_idx + 1, len(closed_df)):
            row = closed_df.iloc[k]
            prev = closed_df.iloc[k - 1]
            if float(row["low"]) <= fvg_top:
                break
            if float(row["high"]) > peak:
                peak = float(row["high"])
            elif float(row["close"]) < float(prev["low"]):
                break
        return peak

    trough = float(closed_df.iloc[origin_idx:c3_idx + 1]["low"].min())
    for k in range(c3_idx + 1, len(closed_df)):
        row = closed_df.iloc[k]
        prev = closed_df.iloc[k - 1]
        if float(row["high"]) >= fvg_bot:
            break
        if float(row["low"]) < trough:
            trough = float(row["low"])
        elif float(row["close"]) > float(prev["high"]):
            break
    return trough


def _has_ob_confluence(
    closed_df: pd.DataFrame, origin_idx: int, c1_idx: int, fvg_bot: float, fvg_top: float, atr: float, direction: str
) -> bool:
    tol = 0.15 * atr
    search_start = max(0, min(origin_idx, c1_idx - 2))
    for k in range(c1_idx, search_start - 1, -1):
        row = closed_df.iloc[k]
        if direction == "BULLISH" and float(row["close"]) < float(row["open"]):
            ob_bot, ob_top = float(row["low"]), float(row["high"])
            return max(fvg_bot - tol, ob_bot) <= min(fvg_top + tol, ob_top)
        if direction == "BEARISH" and float(row["close"]) > float(row["open"]):
            ob_bot, ob_top = float(row["low"]), float(row["high"])
            return max(fvg_bot - tol, ob_bot) <= min(fvg_top + tol, ob_top)
    return False


def _is_front_run(
    after_fvg: pd.DataFrame,
    live_candle: pd.Series,
    has_live_candle: bool,
    limit_fill_edge: float,
    tp1_price: float,
    direction: str,
) -> bool:
    if direction == "BULLISH":
        if len(after_fvg) > 0 and (after_fvg["high"] >= tp1_price).any():
            return True
        if has_live_candle and float(live_candle["high"]) >= tp1_price and float(live_candle["low"]) > limit_fill_edge:
            return True
    else:
        if len(after_fvg) > 0 and (after_fvg["low"] <= tp1_price).any():
            return True
        if has_live_candle and float(live_candle["low"]) <= tp1_price and float(live_candle["high"]) < limit_fill_edge:
            return True
    return False


def _is_fvg_already_used(
    closed_df: pd.DataFrame,
    after_fvg: pd.DataFrame,
    live_candle: pd.Series,
    has_live_candle: bool,
    fvg_bot: float,
    fvg_top: float,
    ce_fvg: float,
    atr: float,
    direction: str,
) -> bool:
    """
    Mengecek baik candle closed setelah FVG maupun live_candle apakah harga sudah masuk >= 50% FVG (CE)
    lalu memantul keras (>= 0.8 ATR), agar tidak mengirim sinyal telat sesudah pantulan berjalan.
    """
    if direction == "BULLISH":
        for idx_after, row_after in after_fvg.iterrows():
            row_low = float(row_after["low"])
            row_close = float(row_after["close"])
            if row_low <= ce_fvg:
                same_bar_bounce = (row_close >= row_low + (0.8 * atr)) and (row_close > fvg_top)
                subsequent = closed_df.loc[idx_after + 1:]
                subsequent_bounce = len(subsequent) > 0 and (subsequent["high"] >= row_low + (0.8 * atr)).any()
                if same_bar_bounce or subsequent_bounce:
                    return True
        if has_live_candle:
            l_low = float(live_candle["low"])
            l_close = float(live_candle["close"])
            if l_low <= ce_fvg and l_close >= l_low + (0.8 * atr) and l_close > fvg_top:
                return True
        return False

    for idx_after, row_after in after_fvg.iterrows():
        row_high = float(row_after["high"])
        row_close = float(row_after["close"])
        if row_high >= ce_fvg:
            same_bar_bounce = (row_close <= row_high - (0.8 * atr)) and (row_close < fvg_bot)
            subsequent = closed_df.loc[idx_after + 1:]
            subsequent_bounce = len(subsequent) > 0 and (subsequent["low"] <= row_high - (0.8 * atr)).any()
            if same_bar_bounce or subsequent_bounce:
                return True
    if has_live_candle:
        l_high = float(live_candle["high"])
        l_close = float(live_candle["close"])
        if l_high >= ce_fvg and l_close <= l_high - (0.8 * atr) and l_close < fvg_bot:
            return True
    return False


def _select_targets(
    direction: str,
    entry_price: float,
    risk: float,
    min_rr: float,
    is_bos_cont: bool,
    last_closed_close: float,
    c3_extreme: float,
    struct_opp_level: float | None,
    fib: dict,
    htf_ctx: dict,
) -> tuple[float, str, float, str] | None:
    """Menentukan TP1 & TP2 berbasis Draw on Liquidity nyata (mengatasi bug TP1 nyangkut di BOS lama)."""
    if direction == "BULLISH":
        dol_list = list(htf_ctx.get("dol_above", []))
        if struct_opp_level is not None and not is_bos_cont:
            dol_list.append({"name": "15M_BSL", "price": struct_opp_level})
        dol_list = sorted(dol_list, key=lambda x: x["price"])

        floor_price = entry_price + (min_rr * risk)
        if is_bos_cont:
            floor_price = max(floor_price, last_closed_close + 0.01, c3_extreme + 0.01)

        tp1_item = next((d for d in dol_list if d["price"] >= floor_price), None)
        if tp1_item is not None:
            tp1_price, tp1_label = tp1_item["price"], tp1_item["name"]
        elif is_bos_cont:
            ext_272 = fib["ext_neg272"]
            if ext_272 >= floor_price:
                tp1_price, tp1_label = ext_272, "Fib -0.272"
            else:
                tp1_price, tp1_label = max(floor_price, entry_price + 1.8 * risk), "DOL Projection"
        else:
            # Model sweep tanpa DOL nyata yang cukup jauh: fallback Fib -0.272 atau proyeksi 2R
            ext_272 = fib["ext_neg272"]
            if ext_272 >= floor_price:
                tp1_price, tp1_label = ext_272, "Fib -0.272"
            else:
                tp1_price, tp1_label = entry_price + 2.0 * risk, "2R Projection"

        tp2_floor = max(tp1_price + 0.6 * risk, entry_price + 2.8 * risk)
        tp2_item = next((d for d in dol_list if d["price"] >= tp2_floor), None)
        if tp2_item is not None:
            tp2_price, tp2_label = tp2_item["price"], tp2_item["name"]
        elif fib["ext_neg618"] >= tp2_floor:
            tp2_price, tp2_label = fib["ext_neg618"], "Fib -0.618"
        else:
            tp2_price, tp2_label = tp2_floor, "HTF Projection"
        return tp1_price, tp1_label, tp2_price, tp2_label

    dol_list = list(htf_ctx.get("dol_below", []))
    if struct_opp_level is not None and not is_bos_cont:
        dol_list.append({"name": "15M_SSL", "price": struct_opp_level})
    dol_list = sorted(dol_list, key=lambda x: x["price"], reverse=True)

    ceil_price = entry_price - (min_rr * risk)
    if is_bos_cont:
        ceil_price = min(ceil_price, last_closed_close - 0.01, c3_extreme - 0.01)

    tp1_item = next((d for d in dol_list if d["price"] <= ceil_price), None)
    if tp1_item is not None:
        tp1_price, tp1_label = tp1_item["price"], tp1_item["name"]
    elif is_bos_cont:
        ext_272 = fib["ext_neg272"]
        if ext_272 <= ceil_price:
            tp1_price, tp1_label = ext_272, "Fib -0.272"
        else:
            tp1_price, tp1_label = min(ceil_price, entry_price - 1.8 * risk), "DOL Projection"
    else:
        ext_272 = fib["ext_neg272"]
        if ext_272 <= ceil_price:
            tp1_price, tp1_label = ext_272, "Fib -0.272"
        else:
            tp1_price, tp1_label = entry_price - 2.0 * risk, "2R Projection"

    tp2_ceil = min(tp1_price - 0.6 * risk, entry_price - 2.8 * risk)
    tp2_item = next((d for d in dol_list if d["price"] <= tp2_ceil), None)
    if tp2_item is not None:
        tp2_price, tp2_label = tp2_item["price"], tp2_item["name"]
    elif fib["ext_neg618"] <= tp2_ceil:
        tp2_price, tp2_label = fib["ext_neg618"], "Fib -0.618"
    else:
        tp2_price, tp2_label = tp2_ceil, "HTF Projection"
    return tp1_price, tp1_label, tp2_price, tp2_label


def scan_15m_poi(
    pair: str,
    df_15m: pd.DataFrame,
    htf_ctx: dict,
    cfg: dict,
    now_utc: datetime | None = None,
    require_killzone: bool = True,
) -> dict:
    """
    Stage 1: Mendeteksi 15M POI berbasis Event (Sweep / BOS Cont -> Kausal CISD/MSS + Displacement FVG -> Fib 0.618-0.886).
    Mengembalikan setup POI lengkap atau status WAIT dengan catatan diagnostik yang jelas.
    """
    now_utc = ensure_utc(now_utc)
    digits = cfg["digits"]
    pip_size = cfg["pip"]
    win_info = get_ict_window_info(now_utc)

    closed_df, live_candle, has_live_candle = split_closed_and_live(df_15m, 15, now_utc)
    live_close = float(live_candle["close"])
    live_low = float(live_candle["low"])
    live_high = float(live_candle["high"])

    rej: Counter = Counter()

    htf_bias = htf_ctx["bias"]
    htf_zone = htf_ctx["zone"]
    htf_summary = f"{htf_bias} ({htf_zone} • {htf_ctx['model']})"

    if len(closed_df) < 80:
        return {
            "has_setup": False,
            "order": "WAIT / NO SETUP ⚪",
            "range_15m": "-",
            "setup_id": None,
            "is_fresh": False,
            "htf_info": htf_summary,
            "note": "Data candle closed 15M belum mencukupi.",
            "reject_stats": {"insufficient_data": 1},
        }

    last_closed = closed_df.iloc[-1]
    atr = float(last_closed["atr"])

    sh_15m, sl_15m, _ = extract_confirmed_swings(closed_df, left=2, right=2, min_leg_atr=1.0)
    struct_sh = sh_15m[-1][1] if sh_15m else float(closed_df.iloc[-48:-4]["high"].max())
    struct_sl = sl_15m[-1][1] if sl_15m else float(closed_df.iloc[-48:-4]["low"].min())
    range_str = f"{min(struct_sl, struct_sh):.{digits}f} - {max(struct_sl, struct_sh):.{digits}f}"

    default_setup = {
        "has_setup": False,
        "order": "WAIT / NO SETUP ⚪",
        "range_15m": range_str,
        "setup_id": None,
        "is_fresh": False,
        "htf_info": htf_summary,
        "note": "Menunggu Sweep Likuiditas + CISD/MSS + Displacement FVG.",
        "reject_stats": {},
    }

    if require_killzone and not win_info["in_kz"]:
        default_setup["note"] = "Di luar ICT Killzone (menunggu sesi London/NY)."
        default_setup["reject_stats"] = {"out_of_killzone": 1}
        return default_setup

    liq_pools = htf_ctx.get("liquidity", {}).get("pools", [])
    scan_start = max(12, len(closed_df) - POI_SCAN_BARS_15M)
    last_bar_idx = len(closed_df) - 1

    def _scan_direction(direction: str) -> dict | None:
        is_bull = direction == "BULLISH"
        session_levels = [
            (p["name"], p["price"], p.get("formed_at"))
            for p in liq_pools
            if p["side"] == ("SSL" if is_bull else "BSL")
        ]

        candidates: list[dict] = []

        # Cari origin sweep atau origin BOS continuation dalam 24 bar terakhir
        for origin_idx in range(scan_start, last_bar_idx - 1):
            row_o = closed_df.iloc[origin_idx]
            origin_ext = float(row_o["low"]) if is_bull else float(row_o["high"])
            origin_ts = pd.Timestamp(row_o["datetime"])

            # Pastikan origin adalah titik ekstrem lokal minimal terhadap tetangga langsung
            prev_ext = float(closed_df.iloc[origin_idx - 1]["low" if is_bull else "high"])
            next_ext = float(closed_df.iloc[origin_idx + 1]["low" if is_bull else "high"])
            if is_bull and not (origin_ext <= prev_ext and origin_ext <= next_ext):
                continue
            if not is_bull and not (origin_ext >= prev_ext and origin_ext >= next_ext):
                continue

            prior_swings = (
                [(idx, val) for idx, val in sl_15m if idx <= origin_idx - 2]
                if is_bull
                else [(idx, val) for idx, val in sh_15m if idx <= origin_idx - 2]
            )
            opp_swings = (
                [(idx, val) for idx, val in sh_15m if idx <= origin_idx - 2]
                if is_bull
                else [(idx, val) for idx, val in sl_15m if idx <= origin_idx - 2]
            )

            # Cek 1: Liquidity Sweep terhadap SSL/BSL (15M Swing atau Session Pool)
            # Pool hanya sah disapu bila level tersebut SUDAH terbentuk saat bar origin terjadi
            # (mencegah "sweep" London Low oleh bar Asia yang terjadi sebelum London dibuka).
            swept_names: list[str] = []
            swept_levels: list[tuple[str, float]] = []
            for p_name, p_val, p_formed in session_levels:
                if p_formed is not None and origin_ts < pd.Timestamp(p_formed):
                    continue
                if (is_bull and origin_ext < p_val) or (not is_bull and origin_ext > p_val):
                    swept_levels.append((p_name, p_val))
            if prior_swings:
                last_sw_val = prior_swings[-1][1]
                if (is_bull and origin_ext < last_sw_val) or (not is_bull and origin_ext > last_sw_val):
                    swept_levels.append(("15M_SWING", last_sw_val))

            valid_sweep = False
            for lvl_name, lvl_val in swept_levels:
                win_reclaim = closed_df.iloc[origin_idx:min(len(closed_df), origin_idx + 3)]
                outside_closes = (
                    (win_reclaim["close"] < lvl_val).sum()
                    if is_bull
                    else (win_reclaim["close"] > lvl_val).sum()
                )
                reclaimed = (
                    (win_reclaim["close"] > lvl_val).any()
                    if is_bull
                    else (win_reclaim["close"] < lvl_val).any()
                )
                last_inside = (
                    float(last_closed["close"]) > lvl_val
                    if is_bull
                    else float(last_closed["close"]) < lvl_val
                )
                if outside_closes <= 1 and reclaimed and last_inside:
                    valid_sweep = True
                    swept_names.append(lvl_name)

            # Cek 2: Clean Continuation BOS (hanya bila searah HTF BOS/Sweep)
            opp_level = opp_swings[-1][1] if opp_swings else (struct_sh if is_bull else struct_sl)
            after_origin = closed_df.iloc[origin_idx + 1:]
            bos_cont = False
            if not valid_sweep and opp_level is not None and len(after_origin) > 0:
                if is_bull:
                    bos_cont = bool(
                        (after_origin["close"] > opp_level).any()
                        and float(last_closed["close"]) > opp_level
                    )
                else:
                    bos_cont = bool(
                        (after_origin["close"] < opp_level).any()
                        and float(last_closed["close"]) < opp_level
                    )

            if not valid_sweep and not bos_cont:
                rej["no_sweep_or_bos"] += 1
                continue

            cisd_level, mss_level = _compute_cisd_and_mss(closed_df, origin_idx, direction)

            # Scan 3-bar FVG yang lahir dari origin leg ini
            for i in range(max(0, origin_idx - 1), last_bar_idx - 1):
                if (i + 1) < origin_idx:
                    continue
                # Displacement (c2) harus dekat dengan origin agar FVG benar-benar lahir dari leg sweep ini
                if (i + 1) - origin_idx > MAX_FVG_FROM_ORIGIN_BARS_15M:
                    rej["fvg_far_from_origin"] += 1
                    break
                c1 = closed_df.iloc[i]
                c2 = closed_df.iloc[i + 1]
                c3 = closed_df.iloc[i + 2]

                c2_range = float(c2["high"] - c2["low"])
                c2_body = abs(float(c2["close"] - c2["open"]))
                c2_atr = float(c2["atr"]) if "atr" in c2 else atr
                if c2_range <= 0:
                    continue

                is_disp = _is_displacement(
                    c2_body, c2_range, c2_atr, DISPLACEMENT_ATR_MULT_15M, DISPLACEMENT_BODY_RATIO_15M
                )
                if not is_disp:
                    rej["no_displacement"] += 1
                    continue

                if is_bull:
                    if float(c2["close"]) <= float(c2["open"]):
                        rej["no_displacement"] += 1
                        continue
                    fvg_bot = float(c1["high"])
                    fvg_top = float(c3["low"])
                    if (fvg_top - fvg_bot) < (MIN_FVG_ATR_MULT_15M * c2_atr):
                        rej["fvg_too_small"] += 1
                        continue
                    max_break_close = float(closed_df.iloc[i + 1:i + 3]["close"].max())
                    causal_break = (max_break_close > cisd_level) or (
                        mss_level is not None and max_break_close > mss_level
                    )
                    if bos_cont and opp_level is not None:
                        causal_break = causal_break or (max_break_close > opp_level)
                    if not causal_break:
                        rej["no_cisd_mss_break"] += 1
                        continue

                    structural_ext = min(origin_ext, float(c1["low"]), float(c2["low"]))
                    leg_extreme = _locked_impulse_extreme(closed_df, origin_idx, i + 2, fvg_top, fvg_bot, "BULLISH")
                    fib = compute_fib_levels(origin_ext, leg_extreme, "BULLISH")
                else:
                    if float(c2["close"]) >= float(c2["open"]):
                        rej["no_displacement"] += 1
                        continue
                    fvg_bot = float(c3["high"])
                    fvg_top = float(c1["low"])
                    if (fvg_top - fvg_bot) < (MIN_FVG_ATR_MULT_15M * c2_atr):
                        rej["fvg_too_small"] += 1
                        continue
                    min_break_close = float(closed_df.iloc[i + 1:i + 3]["close"].min())
                    causal_break = (min_break_close < cisd_level) or (
                        mss_level is not None and min_break_close < mss_level
                    )
                    if bos_cont and opp_level is not None:
                        causal_break = causal_break or (min_break_close < opp_level)
                    if not causal_break:
                        rej["no_cisd_mss_break"] += 1
                        continue

                    structural_ext = max(origin_ext, float(c1["high"]), float(c2["high"]))
                    leg_extreme = _locked_impulse_extreme(closed_df, origin_idx, i + 2, fvg_top, fvg_bot, "BEARISH")
                    fib = compute_fib_levels(leg_extreme, origin_ext, "BEARISH")

                if fib is None:
                    continue

                fib_eval = _evaluate_fvg_fib_zone(fvg_bot, fvg_top, fib, direction)
                if fib_eval is None:
                    rej["fib_not_discount_premium"] += 1
                    continue

                after_fvg = closed_df.iloc[i + 3:]
                fill_edge = fib_eval["limit_high"] if is_bull else fib_eval["limit_low"]
                limit_low = fib_eval["limit_low"]
                limit_high = fib_eval["limit_high"]
                entry_price = fib_eval["optimal_entry"]
                entry_mode = "LIMIT"
                drift_max = MAX_RETEST_DRIFT_ATR_15M * atr
                if is_bull:
                    if len(after_fvg) > 0 and ((after_fvg["close"] < fvg_bot).any() or (after_fvg["low"] <= structural_ext).any()):
                        rej["fvg_invalidated"] += 1
                        continue
                    if live_close < fvg_bot or live_low <= structural_ext:
                        rej["fvg_invalidated"] += 1
                        continue
                    sl_price = structural_ext - (SL_ATR_BUFFER_15M * atr)
                    # Sentuhan Limit Zone sebelum alert TIDAK lagi otomatis membuang setup:
                    #  - harga masih di dalam zona -> IN_ZONE (fill realistis = harga sekarang)
                    #  - harga sudah memantul tipis   -> RETEST (limit tetap valid)
                    #  - harga sudah lari > drift_max -> setup terlewat, skip
                    touched = (len(after_fvg) > 0 and (after_fvg["low"] <= fill_edge).any()) or (
                        has_live_candle and live_low <= fill_edge
                    )
                    if touched:
                        if live_close <= fill_edge:
                            fill_edge = max(live_close, fvg_bot)
                            entry_price = min(entry_price, fill_edge)
                            limit_high = fill_edge
                            limit_low = min(limit_low, entry_price)
                            entry_mode = "IN_ZONE"
                        elif (live_close - fill_edge) > drift_max:
                            rej["moved_away_after_touch"] += 1
                            continue
                        else:
                            entry_mode = "RETEST"
                    risk = entry_price - sl_price
                    if risk <= 0 or live_close <= sl_price:
                        rej["sl_invalid"] += 1
                        continue
                else:
                    if len(after_fvg) > 0 and ((after_fvg["close"] > fvg_top).any() or (after_fvg["high"] >= structural_ext).any()):
                        rej["fvg_invalidated"] += 1
                        continue
                    if live_close > fvg_top or live_high >= structural_ext:
                        rej["fvg_invalidated"] += 1
                        continue
                    # SL SELL tereksekusi di harga ASK -> tambahkan spread broker
                    sl_price = structural_ext + (SL_ATR_BUFFER_15M * atr) + SPREAD_USD
                    touched = (len(after_fvg) > 0 and (after_fvg["high"] >= fill_edge).any()) or (
                        has_live_candle and live_high >= fill_edge
                    )
                    if touched:
                        if live_close >= fill_edge:
                            fill_edge = min(live_close, fvg_top)
                            entry_price = max(entry_price, fill_edge)
                            limit_low = fill_edge
                            limit_high = max(limit_high, entry_price)
                            entry_mode = "IN_ZONE"
                        elif (fill_edge - live_close) > drift_max:
                            rej["moved_away_after_touch"] += 1
                            continue
                        else:
                            entry_mode = "RETEST"
                    risk = sl_price - entry_price
                    if risk <= 0 or live_close >= sl_price:
                        rej["sl_invalid"] += 1
                        continue

                if _is_fvg_already_used(
                    closed_df, after_fvg, live_candle, has_live_candle,
                    fvg_bot, fvg_top, fib_eval["ce_fvg"], atr, direction,
                ):
                    rej["fvg_already_used"] += 1
                    continue

                # Filter RR & pemilihan TP memakai tepi fill TERBURUK (sentuhan pertama limit zone),
                # bukan harga optimal, agar RR yang dikirim tetap valid untuk trader yang terisi di tepi zona.
                edge_risk = (fill_edge - sl_price) if is_bull else (sl_price - fill_edge)
                if edge_risk <= 0:
                    rej["sl_invalid"] += 1
                    continue
                c3_ext = float(c3["high"]) if is_bull else float(c3["low"])
                targets = _select_targets(
                    direction=direction,
                    entry_price=fill_edge,
                    risk=edge_risk,
                    min_rr=MIN_RR_TP1_15M,
                    is_bos_cont=(bos_cont and not valid_sweep),
                    last_closed_close=float(last_closed["close"]),
                    c3_extreme=c3_ext,
                    struct_opp_level=opp_level,
                    fib=fib,
                    htf_ctx=htf_ctx,
                )
                if targets is None:
                    rej["no_target"] += 1
                    continue
                tp1_price, tp1_label, tp2_price, tp2_label = targets

                if _is_front_run(after_fvg, live_candle, has_live_candle, fill_edge, tp1_price, direction):
                    rej["front_run"] += 1
                    continue

                # Hindari chased entry di pucuk range lama kecuali sedang BOS continuation yang punya room ke DOL
                if is_bull and htf_zone == "PREMIUM" and htf_ctx["bull_retracement"] < 0.15 and not bos_cont:
                    rej["premium_chase"] += 1
                    continue
                if not is_bull and htf_zone == "DISCOUNT" and htf_ctx["bear_retracement"] < 0.15 and not bos_cont:
                    rej["discount_chase"] += 1
                    continue

                has_ob = _has_ob_confluence(closed_df, origin_idx, i, fvg_bot, fvg_top, atr, direction)
                fvg_age_bars = last_bar_idx - (i + 2)
                c2_id = c2["datetime"].strftime("%Y%m%d_%H%M")
                c3_ts_iso = c3["datetime"].isoformat()

                # Skor seleksi: prioritaskan golden zone (0.618-0.886) + OB confluence + FVG lebih ekstrem jika berdekatan
                score = (
                    (100 if fib_eval["has_golden"] else 0)
                    + (30 if has_ob else 0)
                    + (20 if valid_sweep else 0)
                    + (HTF_ALIGN_SCORE_BONUS if direction == htf_bias else 0)
                    - fvg_age_bars
                )

                candidates.append(
                    {
                        "direction": direction,
                        "c2_id": c2_id,
                        "c3_ts": c3_ts_iso,
                        "fvg_age_bars": fvg_age_bars,
                        "is_fresh": fvg_age_bars <= MAX_POI_AGE_BARS_15M,
                        "fvg_bot": fvg_bot,
                        "fvg_top": fvg_top,
                        "ce_fvg": fib_eval["ce_fvg"],
                        "entry_price": entry_price,
                        "limit_low": limit_low,
                        "limit_high": limit_high,
                        "entry_mode": entry_mode,
                        "sl_price": sl_price,
                        "risk": risk,
                        "fill_edge": fill_edge,
                        "edge_risk": edge_risk,
                        "tp1_price": tp1_price,
                        "tp1_label": tp1_label,
                        "tp2_price": tp2_price,
                        "tp2_label": tp2_label,
                        "fib": fib,
                        "fib_eval": fib_eval,
                        "has_ob": has_ob,
                        "valid_sweep": valid_sweep,
                        "swept_names": swept_names,
                        "bos_cont": bos_cont and not valid_sweep,
                        "structural_ext": structural_ext,
                        "score": score,
                    }
                )

        if not candidates:
            return None

        # Ambil kandidat terbaik; jika skor sama pada leg sama, pilih yang lebih baru/ekstrem
        # Prioritaskan kandidat fresh (yang benar-benar bisa dikirim), lalu skor tertinggi
        candidates.sort(key=lambda c: (c["is_fresh"], c["score"], -c["fvg_age_bars"]), reverse=True)
        return candidates[0]

    # Scan DUA arah: arah bias 1H mendapat bonus skor, arah berlawanan / saat HTF range tetap
    # dipertimbangkan sebagai Grade B (sebelumnya hanya 1 arah & CONSOLIDATION = tanpa scan sama sekali).
    dir_candidates = [c for c in (_scan_direction("BULLISH"), _scan_direction("BEARISH")) if c is not None]
    if not dir_candidates:
        default_setup["reject_stats"] = dict(rej)
        if htf_bias not in ("BULLISH", "BEARISH"):
            default_setup["note"] = f"HTF dalam fase {htf_bias} ({htf_ctx['model']}) • scan dua arah, belum ada konfluensi."
        return default_setup
    dir_candidates.sort(key=lambda c: (c["is_fresh"], c["score"], -c["fvg_age_bars"]), reverse=True)
    best = dir_candidates[0]

    direction = best["direction"]
    is_bull = direction == "BULLISH"
    entry_price = best["entry_price"]
    sl_price = best["sl_price"]
    tp1_price = best["tp1_price"]
    tp2_price = best["tp2_price"]
    risk = best["risk"]

    rr_tp1 = abs(tp1_price - entry_price) / risk
    rr_tp2 = abs(tp2_price - entry_price) / risk
    edge_risk = best["edge_risk"]
    rr_tp1_edge = abs(tp1_price - best["fill_edge"]) / edge_risk
    rr_tp2_edge = abs(tp2_price - best["fill_edge"]) / edge_risk
    sl_pips = int(round(risk / pip_size))
    tp1_pips = int(round(abs(tp1_price - entry_price) / pip_size))
    tp2_pips = int(round(abs(tp2_price - entry_price) / pip_size))

    fib_eval = best["fib_eval"]
    htf_aligned_zone = (htf_zone == "DISCOUNT") if is_bull else (htf_zone == "PREMIUM")
    in_htf_pd = htf_ctx["in_htf_bull_pd"] if is_bull else htf_ctx["in_htf_bear_pd"]
    has_session_sweep = any(n in ("PDL", "PDH", "ASIA_LOW", "ASIA_HIGH", "LONDON_LOW", "LONDON_HIGH", "EQL", "EQH") for n in best["swept_names"])

    # Setup melawan arah struktur 4H tetap dikirim, tetapi diturunkan ke Grade B + label HIGH RISK
    bias_4h = htf_ctx.get("bias_4h", "CONSOLIDATION")
    counter_htf = bias_4h in ("BULLISH", "BEARISH") and bias_4h != direction
    htf_range_mode = htf_bias not in ("BULLISH", "BEARISH")
    counter_1h = not htf_range_mode and htf_bias != direction

    is_aplus = fib_eval["has_golden"] and (
        htf_aligned_zone or in_htf_pd or has_session_sweep or win_info["in_silver_bullet"]
    )
    if counter_htf:
        grade_tier = "B • ⚠️ HIGH RISK (Counter-HTF 4H)"
    elif counter_1h:
        grade_tier = "B • ⚠️ Counter-Bias 1H"
    elif htf_range_mode:
        grade_tier = "B • HTF Range"
    else:
        grade_tier = "A+" if is_aplus else ("A" if fib_eval["has_golden"] else "B-Grade ⚠️")
    grade = f"{grade_tier} {win_info['kz_label']}"
    if counter_htf or counter_1h or htf_range_mode:
        grade_key = "B"
    else:
        grade_key = "A+" if is_aplus else ("A" if fib_eval["has_golden"] else "B")

    sweep_desc = ", ".join(dict.fromkeys(best["swept_names"])) if best["swept_names"] else "15M Swing"
    ob_tag = " + OB" if best["has_ob"] else ""
    if best["valid_sweep"]:
        model_tag = f"Sweep ({sweep_desc}) @ {best['structural_ext']:.{digits}f} + CISD/MSS{ob_tag}"
    else:
        model_tag = f"15M BOS Continuation + FVG{ob_tag} (SL @ {best['structural_ext']:.{digits}f})"
    if counter_htf:
        model_tag += f" | Melawan bias 4H {bias_4h}"
    elif counter_1h:
        model_tag += f" | Melawan bias 1H {htf_bias}"
    if best["entry_mode"] == "IN_ZONE":
        model_tag += " | ⚡ Harga sedang di dalam POI"
    elif best["entry_mode"] == "RETEST":
        model_tag += " | ↩️ Limit retest (zona sudah disentuh 1x)"

    prefix = "BUY" if is_bull else "SELL"
    emoji = "🟢" if is_bull else "🔴"
    setup_id = f"{pair}_POI_{'BULL' if is_bull else 'BEAR'}_{best['c2_id']}"

    lim_low_s = f"{best['limit_low']:.{digits}f}"
    lim_high_s = f"{best['limit_high']:.{digits}f}"
    limit_zone_str = lim_low_s if lim_low_s == lim_high_s else f"{lim_low_s} - {lim_high_s}"

    return {
        "has_setup": True,
        "setup_type": "POI_15M",
        "raw_direction": direction,
        "direction": f"{prefix} POI / LIMIT {emoji}",
        "grade": grade,
        "grade_key": grade_key,
        "counter_htf": counter_htf,
        "counter_1h": counter_1h,
        "entry_mode": best["entry_mode"],
        "order": f"{prefix} POI {emoji} [{grade}]",
        "entry_val": f"{entry_price:.{digits}f}",
        "entry_price": entry_price,
        "limit_low": best["limit_low"],
        "limit_high": best["limit_high"],
        "limit_zone": limit_zone_str,
        "fill_edge": best["fill_edge"],
        "rr_edge": f"TP1 1:{rr_tp1_edge:.1f}R • TP2 1:{rr_tp2_edge:.1f}R (jika terisi di {best['fill_edge']:.{digits}f})",
        "fvg_bot": best["fvg_bot"],
        "fvg_top": best["fvg_top"],
        "fvg_zone": f"{best['fvg_bot']:.{digits}f} - {best['fvg_top']:.{digits}f}",
        "fib_tag": fib_eval["fib_tag"],
        "fib_ext": f"{best['fib']['ext_neg272']:.{digits}f} (-0.272)",
        "fib_info": f"{fib_eval['fib_tag']} | Ext -0.272: {best['fib']['ext_neg272']:.{digits}f}",
        "sl_price": sl_price,
        "sl": f"{sl_price:.{digits}f} (-{sl_pips} Pips)",
        "tp1_price": tp1_price,
        "tp1_label": best["tp1_label"],
        "tp1": f"{tp1_price:.{digits}f} (+{tp1_pips} Pips • 1:{rr_tp1:.1f}R • {best['tp1_label']})",
        "tp2_price": tp2_price,
        "tp2_label": best["tp2_label"],
        "tp2": f"{tp2_price:.{digits}f} (+{tp2_pips} Pips • 1:{rr_tp2:.1f}R • {best['tp2_label']})",
        "range_15m": range_str,
        "setup_id": setup_id,
        "c3_ts": best["c3_ts"],
        "kz_id": win_info["kz_id"],
        "kz_label": win_info["kz_label"],
        "session_tag": win_info["session_tag"],
        "in_silver_bullet": win_info["in_silver_bullet"],
        "in_ny_pre_news": win_info["in_ny_pre_news"],
        "is_fresh": best["is_fresh"],
        "htf_info": htf_summary,
        "note": model_tag,
        "reject_stats": dict(rej),
    }


def scan_m5_confirmation(
    pair: str,
    poi: dict,
    df_5m: pd.DataFrame,
    cfg: dict,
    now_utc: datetime | None = None,
) -> dict | None:
    """
    Stage 2 (Hybrid): Memantau konfirmasi M5 (Tap POI 15M -> M5 CISD/MSS + M5 Displacement FVG)
    untuk menembak sinyal Sniper Execution berisiko jauh lebih tipis.
    """
    if df_5m is None or len(df_5m) < 20:
        return None

    now_utc = ensure_utc(now_utc)
    digits = cfg["digits"]
    pip_size = cfg["pip"]
    win_info = get_ict_window_info(now_utc)

    closed_5m, live_5m, has_live_5m = split_closed_and_live(df_5m, 5, now_utc)
    if len(closed_5m) < 20:
        return None

    direction = poi["direction"]
    is_bull = direction == "BULLISH"
    zone_low = float(poi["zone_low"])
    zone_high = float(poi["zone_high"])
    poi_sl = float(poi["sl"])
    tp1_price = float(poi["tp1"])
    tp2_price = float(poi["tp2"])
    c3_close_ts = pd.Timestamp(poi["c3_ts"]) + pd.Timedelta(minutes=15)

    atr_5m = float(closed_5m.iloc[-1]["atr"])
    tol = 0.15 * atr_5m

    after_poi = closed_5m[closed_5m["datetime"] >= c3_close_ts].copy()
    if len(after_poi) < 4:
        return None

    # Cari sentuhan pertama ke zona POI 15M
    if is_bull:
        touch_mask = after_poi["low"] <= (zone_high + tol)
    else:
        touch_mask = after_poi["high"] >= (zone_low - tol)

    if not touch_mask.any():
        return None

    first_touch_idx = int(touch_mask.idxmax())
    after_poi_first_idx = int(after_poi.index[0])
    live_close = float(live_5m["close"])
    live_low = float(live_5m["low"])
    live_high = float(live_5m["high"])

    last_bar_idx = len(closed_5m) - 1
    best_m5 = None

    start_loop_idx = max(2, after_poi_first_idx, first_touch_idx - 1)
    for i in range(start_loop_idx, last_bar_idx - 1):
        c1 = closed_5m.iloc[i]
        c2 = closed_5m.iloc[i + 1]
        c3 = closed_5m.iloc[i + 2]

        c2_range = float(c2["high"] - c2["low"])
        c2_body = abs(float(c2["close"] - c2["open"]))
        c2_atr = float(c2["atr"]) if "atr" in c2 else atr_5m
        if c2_range <= 0:
            continue

        is_disp = _is_displacement(
            c2_body, c2_range, c2_atr, DISPLACEMENT_ATR_MULT_5M, DISPLACEMENT_BODY_RATIO_5M
        )
        if not is_disp:
            continue

        # Tap ekstrem dari first_touch_idx hingga c2
        tap_slice = closed_5m.loc[first_touch_idx:i + 1]
        if is_bull:
            if float(c2["close"]) <= float(c2["open"]):
                continue
            fvg_bot = float(c1["high"])
            fvg_top = float(c3["low"])
            if (fvg_top - fvg_bot) < (MIN_FVG_ATR_MULT_5M * c2_atr):
                continue

            tap_idx = int(tap_slice["low"].idxmin())
            tap_extreme = float(closed_5m.loc[tap_idx, "low"])
            if tap_extreme < poi_sl:
                continue

            cisd_5m, mss_5m = _compute_cisd_and_mss(closed_5m, tap_idx, "BULLISH")
            max_brk = float(closed_5m.iloc[i + 1:i + 3]["close"].max())
            if not ((max_brk > cisd_5m) or (mss_5m is not None and max_brk > mss_5m)):
                continue

            after_fvg = closed_5m.iloc[i + 3:]
            if len(after_fvg) > 0 and ((after_fvg["close"] < fvg_bot).any() or (after_fvg["low"] <= tap_extreme).any()):
                continue
            if live_close < fvg_bot or live_low <= tap_extreme:
                continue

            ce_5m = (fvg_bot + fvg_top) / 2.0
            # Harga sudah menyentuh entry M5 sebelum alert dikirim -> skip (Q4 / anti phantom fill)
            if (len(after_fvg) > 0 and (after_fvg["low"] <= ce_5m).any()) or (has_live_5m and live_low <= ce_5m):
                continue
            if _is_fvg_already_used(
                closed_5m, after_fvg, live_5m, has_live_5m,
                fvg_bot, fvg_top, ce_5m, atr_5m, "BULLISH",
            ):
                continue

            sl_m5 = max(poi_sl, tap_extreme - (SL_ATR_BUFFER_5M * atr_5m))
            risk_m5 = ce_5m - sl_m5
            if risk_m5 <= 0 or live_close <= sl_m5:
                continue
            if (tp1_price - ce_5m) < (MIN_RR_TP1_5M * risk_m5):
                continue
            if _is_front_run(after_fvg, live_5m, has_live_5m, fvg_top, tp1_price, "BULLISH"):
                continue
        else:
            if float(c2["close"]) >= float(c2["open"]):
                continue
            fvg_bot = float(c3["high"])
            fvg_top = float(c1["low"])
            if (fvg_top - fvg_bot) < (MIN_FVG_ATR_MULT_5M * c2_atr):
                continue

            tap_idx = int(tap_slice["high"].idxmax())
            tap_extreme = float(closed_5m.loc[tap_idx, "high"])
            if tap_extreme > poi_sl:
                continue

            cisd_5m, mss_5m = _compute_cisd_and_mss(closed_5m, tap_idx, "BEARISH")
            min_brk = float(closed_5m.iloc[i + 1:i + 3]["close"].min())
            if not ((min_brk < cisd_5m) or (mss_5m is not None and min_brk < mss_5m)):
                continue

            after_fvg = closed_5m.iloc[i + 3:]
            if len(after_fvg) > 0 and ((after_fvg["close"] > fvg_top).any() or (after_fvg["high"] >= tap_extreme).any()):
                continue
            if live_close > fvg_top or live_high >= tap_extreme:
                continue

            ce_5m = (fvg_bot + fvg_top) / 2.0
            if (len(after_fvg) > 0 and (after_fvg["high"] >= ce_5m).any()) or (has_live_5m and live_high >= ce_5m):
                continue
            if _is_fvg_already_used(
                closed_5m, after_fvg, live_5m, has_live_5m,
                fvg_bot, fvg_top, ce_5m, atr_5m, "BEARISH",
            ):
                continue

            # SL SELL tereksekusi di harga ASK -> tambahkan spread broker
            sl_m5 = min(poi_sl, tap_extreme + (SL_ATR_BUFFER_5M * atr_5m) + SPREAD_USD)
            risk_m5 = sl_m5 - ce_5m
            if risk_m5 <= 0 or live_close >= sl_m5:
                continue
            if (ce_5m - tp1_price) < (MIN_RR_TP1_5M * risk_m5):
                continue
            if _is_front_run(after_fvg, live_5m, has_live_5m, fvg_bot, tp1_price, "BEARISH"):
                continue

        age_5m = last_bar_idx - (i + 2)
        if age_5m > MAX_FVG_AGE_BARS_5M:
            continue

        c2_id = c2["datetime"].strftime("%Y%m%d_%H%M")
        rr_tp1 = abs(tp1_price - ce_5m) / risk_m5
        rr_tp2 = abs(tp2_price - ce_5m) / risk_m5
        sl_pips = int(round(risk_m5 / pip_size))
        tp1_pips = int(round(abs(tp1_price - ce_5m) / pip_size))
        tp2_pips = int(round(abs(tp2_price - ce_5m) / pip_size))

        prefix = "BUY" if is_bull else "SELL"
        emoji = "🟢" if is_bull else "🔴"
        counter_htf = bool(poi.get("counter_htf"))
        if counter_htf:
            m5_grade = f"B • ⚠️ HIGH RISK (Counter-HTF 4H) • M5 Confirmation • {win_info['kz_label']}"
            m5_grade_key = "B"
        else:
            m5_grade = f"A+ M5 Confirmation • {win_info['kz_label']}"
            m5_grade_key = "A+"

        note = f"Tap POI 15M ({zone_low:.{digits}f}-{zone_high:.{digits}f}) → M5 CISD/MSS + FVG"
        if counter_htf:
            note += " | ⚠️ HIGH RISK (Counter-HTF 4H)"

        best_m5 = {
            "has_setup": True,
            "setup_type": "M5_SNIPER",
            "poi_id": poi["poi_id"],
            "signal_id": f"{pair}_M5_{'BULL' if is_bull else 'BEAR'}_{c2_id}",
            "raw_direction": direction,
            "direction": f"{prefix} LIMIT M5 SNIPER {emoji}",
            "grade": m5_grade,
            "grade_key": m5_grade_key,
            "counter_htf": counter_htf,
            "entry_price": ce_5m,
            "entry_val": f"{ce_5m:.{digits}f}",
            "fvg_bot": fvg_bot,
            "fvg_top": fvg_top,
            "fvg_zone": f"{fvg_bot:.{digits}f} - {fvg_top:.{digits}f}",
            "poi_zone": f"{zone_low:.{digits}f} - {zone_high:.{digits}f}",
            "sl_price": sl_m5,
            "sl": f"{sl_m5:.{digits}f} (-{sl_pips} Pips)",
            "tp1_price": tp1_price,
            "tp1": f"{tp1_price:.{digits}f} (+{tp1_pips} Pips • 1:{rr_tp1:.1f}R)",
            "tp2_price": tp2_price,
            "tp2": f"{tp2_price:.{digits}f} (+{tp2_pips} Pips • 1:{rr_tp2:.1f}R)",
            "kz_id": poi.get("kz_id") or win_info["kz_id"],
            "in_silver_bullet": win_info["in_silver_bullet"],
            "in_ny_pre_news": win_info["in_ny_pre_news"],
            "created_at": c3["datetime"].isoformat(),
            "htf_info": poi.get("htf_info", "-"),
            "note": note,
        }

    return best_m5
