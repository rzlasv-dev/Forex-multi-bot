# XAU/USD ICT Hybrid Signal Engine

Sistem sinyal trading otomatis untuk **XAU/USD** dengan arsitektur **ICT Top-Down + Hybrid Confirmation** (1D/4H/1H Narrative → Stage 1 POI 15M → Stage 2 Sniper M5), dijalankan via **GitHub Actions 5.5-hour relay** dan dikirim ke Telegram.

## Fitur Utama
- **Top-Down HTF Narrative (`htf_engine.py`)**: Pemetaan `PDH/PDL` (rollover `17:00 NY`), `PWH/PWL`, `Asia High/Low`, `London High/Low`, `EQH/EQL`, *Dealing Range* berbasis BOS struktural, dan unmitigated FVG `4H`/`1H`.
- **Stage 1 — 15M POI + Limit Zone (`setup_engine.py`)**: Deteksi `Sweep Likuiditas → Kausal CISD/MSS + Displacement FVG → Fib 0.618–0.886` dengan validasi temporal pool, jarak FVG dari origin, skip otomatis jika harga sudah menyentuh entry sebelum alert, validasi RR pada tepi fill terburuk, serta pelabelan **Grade B • ⚠️ HIGH RISK** jika melawan bias 4H (tetap dikirim).
- **Stage 2 — Hybrid M5 Sniper Confirmation (`setup_engine.py`)**: Saat harga menyentuh POI 15M aktif, bot mengambil data `5min` dan menunggu `M5 CISD/MSS + M5 Displacement FVG` berisiko lebih tipis (dengan buffer spread broker pada SL SELL dan skip bila CE sudah tersentuh sebelum alert).
- **Sesi Spot Gold, Silver Bullet & Rekap Harian (`ict_time.py`, `bot.py`)**: Mendukung jeda pre-open Spot Gold Minggu `17:00–17:59 NY`, penandaan **ICT Silver Bullet** (`03:00–04:00 NY` & `10:00–11:00 NY`), peringatan `⚠️ Pre-News 08:30 NY` (tetap kirim setup saat news), serta **Rekap Harian otomatis 1x/hari** saat istirahat market ~05:00 WIB (`17:00 NY` Senin–Kamis & penutupan Jumat) berisi jumlah setup valid vs kena SL.
- **Shared Execution State Machine & Lifecycle (`trade_sim.py`, `lifecycle.py`)**: State machine Bid/Ask tunggal (default **Exness XAU/USD**: spread `$0.25/oz`, slippage `$0.05/oz`) dipakai bersama oleh live engine & backtester untuk `ENTRY_FILLED`, `TP1_HIT`, `TP2_HIT`, `SL_HIT`, `CLOSED_BE`, `CANCELLED_FRONTRUN`, `CANCELLED_INVALIDATED`, `CANCELLED_BIAS_FLIP`, dan `EXPIRED_KZ`, dengan proteksi anti *phantom fill* berbasis `sent_at`.
- **Walk-Forward Backtester (`backtest.py`)**: Perbandingan historis *zero-lookahead* antara mode `15M Limit Zone` vs `Hybrid M5 Confirmation` lengkap dengan simulasi spread/slippage (`--spread`, `--slippage`) dan breakdown per sesi & grade.

## Perbaikan Frekuensi Sinyal
- **Sentuhan Limit Zone bukan lagi alasan buang otomatis**: bila harga masih di dalam zona → alert `⚡ IN_ZONE` (fill = harga sekarang); bila baru memantul tipis (≤ `0.8 ATR`) → `↩️ RETEST`; hanya dibuang bila harga sudah lari.
- **Scan dua arah**: setup searah bias 1H mendapat bonus skor; setup berlawanan bias 1H atau saat HTF `CONSOLIDATION` tetap dikirim sebagai **Grade B**.
- **Bias flip hanya dari struktur 4H** (bukan wick live 1H), dan POI counter-4H tidak dibatalkan oleh flip.
- **POI hidup lintas Killzone**: kedaluwarsa setelah `POI_TTL_MINUTES` (default 240) sejak c3 tutup atau saat rollover 17:00 NY; Limit M5 `PENDING` setelah `SIGNAL_PENDING_TTL_MINUTES` (default 120). Konfirmasi M5 dipantau juga di luar Killzone selama POI aktif.
- **Fallback TP model sweep**: Fib -0.272 atau proyeksi 2R bila tidak ada DOL nyata ≥ 1.4R.
- **Funnel counter**: setiap hasil scan memuat `reject_stats` dan log `[FUNNEL]` dicetak tiap ~30 menit di Killzone untuk melihat filter mana yang paling banyak menolak kandidat.
- Usia POI segar `6 → 12` bar 15M, usia FVG M5 `4 → 6` bar.

## Struktur Modul
- `bot.py` — Entrypoint utama loop 5,5 jam, retry Telegram aman, rekap harian saat rollover, & relay GitHub Actions.
- `risk_config.py` — Konfigurasi biaya eksekusi broker (`SPREAD_USD`, `SLIPPAGE_USD`), batas jarak FVG-origin, dan retensi jurnal harian.
- `trade_sim.py` — State machine trade Bid/Ask konservatif yang dipakai bersama oleh `lifecycle.py` dan `backtest.py`.
- `ict_time.py` — Utilitas zona waktu `America/New_York` (DST-safe) & `Asia/Jakarta`, sesi Killzone/Silver Bullet, jam pasar Spot Gold, dan jadwal rekap rollover.
- `market_data.py` — Klien Twelve Data dengan TTL cache (`4h` 15 menit & `1day` 4 jam), rate-limit guard, resample lokal `1h`, serta indikator Wilder ATR/RSI.
- `htf_engine.py` — Confirmed swings, dealing range (anti-drift BOS), session liquidity pools bertimestamp (`formed_at`), PWH/PWL (bebas candle open Minggu), PD arrays, dan narasi HTF / Draw on Liquidity.
- `setup_engine.py` — Scanner POI 15M (Stage 1) dan konfirmasi Sniper M5 (Stage 2).
- `lifecycle.py` — Manajemen state `triggered_setups.json` (skema v2, kompatibel v1), jurnal harian, dan transisi lifecycle sinyal.
- `notifier.py` — Formatter pesan HTML Telegram terstruktur dengan pemotongan HTML aman (`truncate_telegram_html`) dan template rekap harian.
- `backtest.py` — CLI backtesting historis (`--csv-15m`, `--csv-5m`, `--mode`, `--spread`, `--slippage`, `--self-test`).

## Menjalankan Pengujian & Backtest
```bash
# Menjalankan unit test
python -m unittest discover -s tests -v

# Dry-run simulasi backtester pada dataset sintetis (default spread Exness $0.25 / slippage $0.05)
python backtest.py --self-test

# Backtest pada data CSV/JSON historis milik Anda (contoh Exness Pro spread $0.15)
python backtest.py --csv-15m data_15m.csv --csv-5m data_5m.csv --mode both --spread 0.15 --slippage 0.05
```

## Konfigurasi GitHub Secrets & Environment
Pastikan secrets berikut terpasang pada repository GitHub:
- `TWELVE_API_KEY` — API key Twelve Data
- `TELEGRAM_TOKEN` — Token bot Telegram
- `TELEGRAM_CHAT_ID` — ID chat/channel tujuan
- `GH_PAT` — Personal Access Token untuk memicu event `repository_dispatch` (`next-relay`)

Opsional (env override di `risk_config.py`):
- `SPREAD_USD` — Spread rata-rata XAU/USD dalam USD/oz (default: `0.25` untuk Exness Standard; sesuaikan mis. `0.15` untuk Pro / `0.10` untuk Raw Spread)
- `SLIPPAGE_USD` — Estimasi slippage stop order dalam USD/oz (default: `0.05`)
- `POI_TTL_MINUTES` — Masa hidup POI 15M menunggu konfirmasi M5 (default: `240`)
- `SIGNAL_PENDING_TTL_MINUTES` — Masa hidup Limit M5 yang belum terisi (default: `120`)