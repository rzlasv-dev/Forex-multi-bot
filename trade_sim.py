from __future__ import annotations

"""
State machine trade tunggal yang dipakai bersama oleh lifecycle live (lifecycle.py)
dan backtester (backtest.py) agar hasil live dan backtest konsisten.

Konvensi harga: OHLC = harga BID. ASK = BID + spread.
Urutan konservatif di dalam satu bar:
  - PENDING : fill dicek lebih dulu. Bila bar yang sama juga menyentuh SL -> FILLED lalu SL_HIT (loss).
              TP tidak dihitung pada bar fill (urutan intrabar tidak diketahui).
  - FILLED  : SL dicek sebelum TP.
  - TP1_HIT : Breakeven dicek sebelum TP2 (kecuali bar yang sama dengan bar TP1).
"""

from dataclasses import dataclass

from risk_config import SLIPPAGE_USD, SPREAD_USD

OPEN_STATUSES = ("PENDING", "FILLED", "TP1_HIT")
TERMINAL_STATUSES = (
    "TP2_HIT",
    "SL_HIT",
    "CLOSED_BE",
    "CANCELLED_FRONTRUN",
    "CANCELLED_INVALIDATED",
    "CANCELLED_BIAS_FLIP",
    "EXPIRED_KZ",
)


@dataclass(frozen=True)
class CostModel:
    spread: float = SPREAD_USD
    slippage: float = SLIPPAGE_USD


DEFAULT_COST = CostModel()


def _rr(trade: dict, target: float) -> float:
    risk = abs(float(trade["entry"]) - float(trade["sl"]))
    if risk <= 0:
        return 0.0
    return abs(float(target) - float(trade["entry"])) / risk


def _sl_pnl(trade: dict, cost: CostModel) -> float:
    risk = abs(float(trade["entry"]) - float(trade["sl"]))
    if risk <= 0:
        return -1.0
    return -1.0 - (cost.slippage / risk)


def step_trade_bar(
    trade: dict,
    bar_low: float,
    bar_high: float,
    bar_ts: str | None = None,
    cost: CostModel = DEFAULT_COST,
) -> list[str]:
    """
    Memajukan status trade satu bar. Mengubah `trade` in-place
    (status, pnl_r, filled_bar_ts, tp1_bar_ts) dan mengembalikan daftar event.
    """
    status = trade.get("status")
    if status not in OPEN_STATUSES:
        return []

    is_bull = trade["direction"] == "BULLISH"
    entry = float(trade["entry"])
    sl = float(trade["sl"])
    tp1 = float(trade["tp1"])
    tp2 = float(trade["tp2"])
    spr = cost.spread
    low = float(bar_low)
    high = float(bar_high)

    if is_bull:
        fill_hit = (low + spr) <= entry          # ASK menyentuh limit BUY
        sl_hit = low <= sl                       # BID menyentuh SL
        tp1_hit = high >= tp1
        tp2_hit = high >= tp2
        be_hit = low <= entry
    else:
        fill_hit = high >= entry                 # BID menyentuh limit SELL
        sl_hit = (high + spr) >= sl              # ASK menyentuh SL
        tp1_hit = (low + spr) <= tp1
        tp2_hit = (low + spr) <= tp2
        be_hit = (high + spr) >= entry

    events: list[str] = []
    trade.setdefault("pnl_r", 0.0)

    if status == "PENDING":
        if fill_hit:
            trade["status"] = "FILLED"
            trade["filled_bar_ts"] = bar_ts
            events.append("ENTRY_FILLED")
            if sl_hit:
                trade["status"] = "SL_HIT"
                trade["pnl_r"] = _sl_pnl(trade, cost)
                events.append("SL_HIT")
            return events
        if tp1_hit:
            trade["status"] = "CANCELLED_FRONTRUN"
            events.append("CANCELLED_FRONTRUN")
            return events
        if sl_hit:
            trade["status"] = "CANCELLED_INVALIDATED"
            events.append("CANCELLED_INVALIDATED")
        return events

    if status == "FILLED":
        if sl_hit:
            trade["status"] = "SL_HIT"
            trade["pnl_r"] = _sl_pnl(trade, cost)
            return ["SL_HIT"]
        if bar_ts is not None and bar_ts == trade.get("filled_bar_ts"):
            return []  # bar fill: urutan intrabar tidak diketahui -> jangan klaim TP
        if tp1_hit:
            trade["status"] = "TP1_HIT"
            trade["tp1_bar_ts"] = bar_ts
            trade["pnl_r"] = 0.5 * _rr(trade, tp1)
            events.append("TP1_HIT")
            if tp2_hit:
                trade["status"] = "TP2_HIT"
                trade["pnl_r"] = 0.5 * _rr(trade, tp1) + 0.5 * _rr(trade, tp2)
                events.append("TP2_HIT")
        return events

    # TP1_HIT
    same_bar_as_tp1 = bar_ts is not None and bar_ts == trade.get("tp1_bar_ts")
    if not same_bar_as_tp1 and be_hit:
        trade["status"] = "CLOSED_BE"
        trade["pnl_r"] = 0.5 * _rr(trade, tp1)
        return ["CLOSED_BE"]
    if tp2_hit:
        trade["status"] = "TP2_HIT"
        trade["pnl_r"] = 0.5 * _rr(trade, tp1) + 0.5 * _rr(trade, tp2)
        return ["TP2_HIT"]
    return []
