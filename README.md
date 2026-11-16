# XAU/USD ICT Hybrid Signal Engine

Sistem sinyal trading otomatis untuk **XAU/USD** dengan arsitektur **ICT Top-Down + Hybrid Confirmation** (1D/4H/1H Narrative → Stage 1 POI 15M → Stage 2 Sniper M5), dijalankan via **GitHub Actions 5.5-hour relay** dan dikirim ke Telegram.

## Fitur Utama
- **Top-Down HTF Narrative (`htf_engine.py`)**: Pemetaan `PDH/PDL` (rollover `17:00 NY`), `PWH/PWL`, `Asia High/Low`, `London High/Low`, `EQH/EQL`, *Dealing Range* berbasis BOS struktural, dan unmitigated FVG `4H`/`1H`.
- **Stage 1 — 15M POI + Limit Zone (`setup_engine.py`)**: Deteksi `Sweep Likuiditas → Kausal CISD/MSS + Displacement FVG → Fib 0.618–0.886` tanpa batasan kaku 8 bar, disertai pelindung *news spike* (`c2_range <= 3.2 * ATR`).
- **Stage 2 — Hybrid M5 Sniper Confirmation (`setup_engine.py`)**: Saat harga menyentuh POI 15M aktif, bot mengambil data `5min` dan menunggu `M5 CISD/MSS + M5 Displacement FVG` berisiko lebih tipis.
- **Sesi Spot Gold & Silver Bullet (`ict_time.py`)**: Mendukung jeda pre-open Spot Gold Minggu `17:00–17:59 NY`, penandaan **ICT Silver Bullet** (`03:00–04:00 NY` & `10:00–11:00 NY`), serta peringatan `⚠️ Pre-News 08:30 NY`.
- **Lifecycle State Tracking (`lifecycle.py`)**: Pelacakan otomatis dan notifikasi Telegram untuk `ENTRY_FILLED`, `TP1_HIT`, `TP2_HIT`, `SL_HIT`, `CLOSED_BE`, `CANCELLED_FRONTRUN`, `CANCELLED_INVALIDATED`, dan `EXPIRED_KZ`.
- **Walk-Forward Backtester (`backtest.py`)**: Perbandingan historis *zero-lookahead* antara mode `15M Limit Zone` vs `Hybrid M5 Confirmation`.

## Struktur Modul
- `bot.py` — Entrypoint utama loop 5,5 jam & relay GitHub Actions.
- `ict_time.py` — Utilitas zona waktu `America/New_York` (DST-safe) & `Asia/Jakarta`, sesi Killzone/Silver Bullet, dan jam pasar Spot Gold.
- `market_data.py` — Klien Twelve Data dengan TTL cache (`4h` & `1day`), rate-limit guard, resample lokal `1h`, serta indikator Wilder ATR/RSI.
- `htf_engine.py` — Confirmed swings, dealing range, session liquidity pools, PD arrays, dan narasi HTF / Draw on Liquidity.
- `setup_engine.py` — Scanner POI 15M (Stage 1) dan konfirmasi Sniper M5 (Stage 2).
- `lifecycle.py` — Manajemen state `triggered_setups.json` (skema v2, kompatibel v1) dan transisi lifecycle sinyal.
- `notifier.py` — Formatter pesan HTML Telegram yang terstruktur dan aman.
- `backtest.py` — CLI backtesting historis (`--csv-15m`, `--csv-5m`, `--mode`, `--self-test`).

## Menjalankan Pengujian & Backtest
```bash
# Menjalankan unit test
python -m unittest discover -s tests -v

# Dry-run simulasi backtester pada dataset sintetis
python backtest.py --self-test

# Backtest pada data CSV/JSON historis milik Anda
python backtest.py --csv-15m data_15m.csv --csv-5m data_5m.csv --mode both
```

## Konfigurasi GitHub Secrets
Pastikan secrets berikut terpasang pada repository GitHub:
- `TWELVE_API_KEY` — API key Twelve Data
- `TELEGRAM_TOKEN` — Token bot Telegram
- `TELEGRAM_CHAT_ID` — ID chat/channel tujuan
- `GH_PAT` — Personal Access Token untuk memicu event `repository_dispatch` (`next-relay`)