# -*- coding: utf-8 -*-
"""
XAUUSD Daytrading Signalscanner

Analysiert Gold (XAUUSD) auf zwei Zeitebenen (15 Minuten Einstieg, 1 Stunde Trend)
und meldet Kauf und Verkaufssignale mit Einstieg, Stopp Loss, drei Kurszielen
und Positionsgröße nach deinem Risiko.

Start:
  python gold_signalscanner.py live       laufende Überwachung mit Alarmen
  python gold_signalscanner.py once       einmalige Analyse
  python gold_signalscanner.py backtest   Test der Strategie auf Historie
  python gold_signalscanner.py dashboard  Live Dashboard im Browser (Datei dashboard.html)
  python gold_signalscanner.py demo       Testlauf mit künstlichen Daten (ohne Internet)

Im Notebook (Colab, iPad):
  import gold_signalscanner as g
  g.run_notebook()

Installation:
  pip install yfinance pandas numpy requests

Hinweis: Keine Anlageberatung. Daytrading mit Hebel birgt ein hohes Verlustrisiko.
Kein Signal ist eine Garantie. Teste immer zuerst mit einem Demokonto.
"""

import os
import sys
import csv
import time
import html
import webbrowser
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None
try:
    import requests
except ImportError:
    requests = None

TZ = "Europe/Berlin"

# =====================================================================
# EINSTELLUNGEN
# =====================================================================
CONFIG = {
    # Datenquelle: "yahoo" (kostenlos, leicht verzögert) oder "mt5" (Broker, nur Windows)
    "data_source": "yahoo",
    "symbol_candidates": ["XAUUSD=X", "GC=F"],   # GC=F ist der Goldfuture als Ersatz
    "entry_interval": "15m",
    "entry_period": "30d",
    "trend_interval": "1h",
    "trend_period": "120d",
    "backtest_period": "59d",                    # Yahoo erlaubt bei 15m maximal 60 Tage

    # MetaTrader 5 (nur wenn data_source = "mt5")
    "mt5_symbol": "XAUUSD",
    "mt5_time_offset_hours": 2,                  # Serverzeit des Brokers gegenüber UTC

    # Ablauf
    "refresh_seconds": 60,
    "sound": True,
    "log_file": "signale_log.csv",

    # Telegram (optional): Token von @BotFather, Chat ID deines Chats
    "telegram_token": "",
    "telegram_chat_id": "",

    # Risikomanagement
    "account_balance": 10000.0,
    "risk_percent": 1.0,                         # Risiko pro Trade in Prozent vom Konto
    "contract_size": 100.0,                      # 1 Lot Gold = 100 Unzen
    "min_sl_atr": 1.0,                           # kleinster Stopp in ATR
    "max_sl_atr": 2.5,                           # größter Stopp in ATR
    "rr_targets": (1.0, 2.0, 3.0),               # Kursziele als Vielfaches des Risikos

    # Signalqualität
    "min_score": 55,                             # ab diesem Score (0 bis 100) gibt es ein Signal
    "min_adx": 18,                               # Mindest Trendstärke
    "min_atr_usd": 1.5,                          # Mindest Schwankung pro 15 Minuten Kerze
    "max_extension_atr": 2.5,                    # nicht hinterherlaufen, wenn Kurs zu weit von EMA21
    "trade_hours_berlin": (8, 21),               # Handelszeit (London und New York)
    "cooldown_minutes": 60,

    # Wichtige Nachrichten (Berlin Zeit, Format TT.MM.JJJJ HH:MM), z. B. "16.12.2026 20:00"
    "news_times": [],
    "news_minutes": 30,                          # Sperre davor und danach

    # Backtest
    "backtest_rr": 2.0,
    "spread_usd": 0.30,                          # Kosten pro Trade in Dollar je Unze
    "max_bars_in_trade": 32,                     # 8 Stunden
}

# Farben
G, R, Y, C, B, E = "\033[92m", "\033[91m", "\033[93m", "\033[96m", "\033[1m", "\033[0m"

COMPS = ["htf", "ema", "macd", "rsi", "stoch", "vwap", "bb", "breakout", "pivot", "candle"]
COMP_NAMES = {
    "htf": "Trend 1 Stunde", "ema": "EMA Ausrichtung", "macd": "MACD Momentum",
    "rsi": "RSI", "stoch": "Stochastik", "vwap": "VWAP", "bb": "Bollinger Band",
    "breakout": "Ausbruch 20 Kerzen", "pivot": "Pivot Lage", "candle": "Kerzenmuster",
}


# =====================================================================
# DATEN
# =====================================================================
def _clean(df):
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda x: str(x).lower())
    need = ["open", "high", "low", "close"]
    if not all(x in df.columns for x in need):
        return None
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[need + ["volume"]].dropna(subset=need)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(TZ)
    df.index.name = "time"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def load_yahoo(cfg, period=None):
    if yf is None:
        raise RuntimeError("yfinance fehlt. Installiere mit: pip install yfinance")
    last_err = None
    for sym in cfg["symbol_candidates"]:
        try:
            e = _clean(yf.download(sym, period=period or cfg["entry_period"],
                                   interval=cfg["entry_interval"], progress=False, auto_adjust=False))
            h = _clean(yf.download(sym, period=cfg["trend_period"],
                                   interval=cfg["trend_interval"], progress=False, auto_adjust=False))
            if e is not None and h is not None and len(e) > 250 and len(h) > 210:
                return e, h, sym
        except Exception as ex:
            last_err = ex
    raise RuntimeError("Keine Daten von Yahoo erhalten. Letzter Fehler: %s" % last_err)


def load_mt5(cfg):
    try:
        import MetaTrader5 as mt5
    except ImportError:
        raise RuntimeError("MetaTrader5 fehlt. Installiere mit: pip install MetaTrader5")
    if not mt5.initialize():
        raise RuntimeError("MetaTrader 5 konnte nicht gestartet werden. Terminal geöffnet?")
    sym = cfg["mt5_symbol"]
    mt5.symbol_select(sym, True)

    def get(tf, n):
        rates = mt5.copy_rates_from_pos(sym, tf, 0, n)
        if rates is None or len(rates) == 0:
            raise RuntimeError("Keine MT5 Daten für %s" % sym)
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s") - pd.Timedelta(hours=cfg["mt5_time_offset_hours"])
        df = df.set_index("time")
        df["volume"] = df["tick_volume"]
        return _clean(df)

    return get(mt5.TIMEFRAME_M15, 4000), get(mt5.TIMEFRAME_H1, 3000), "MT5 " + sym


def make_demo(days=40, seed=None):
    """Künstliche Kursdaten, nur zum Testen des Programms. Kein Zusammenhang zum echten Markt."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now(tz=TZ).floor("15min"), periods=days * 96, freq="15min")
    idx = idx[idx.dayofweek < 5]
    n = len(idx)
    drift = np.repeat(rng.normal(0, 0.25, n // 64 + 1), 64)[:n]
    close = 4000 + np.cumsum(drift + rng.normal(0, 2.0, n))
    openp = np.r_[close[0], close[:-1]]
    high = np.maximum(openp, close) + np.abs(rng.normal(0, 1.2, n))
    low = np.minimum(openp, close) - np.abs(rng.normal(0, 1.2, n))
    df = pd.DataFrame({"open": openp, "high": high, "low": low, "close": close,
                       "volume": rng.integers(100, 1000, n).astype(float)}, index=idx)
    df.index.name = "time"
    h = df.resample("1h").agg({"open": "first", "high": "max", "low": "min",
                               "close": "last", "volume": "sum"}).dropna()
    h.index.name = "time"
    return df, h, "DEMO"


def load_data(cfg, period=None):
    if cfg["data_source"] == "mt5":
        return load_mt5(cfg)
    return load_yahoo(cfg, period)


# =====================================================================
# INDIKATOREN
# =====================================================================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    delta = s.diff()
    up = delta.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def true_range(d):
    pc = d["close"].shift(1)
    return pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)


def adx_calc(d, n=14):
    up = d["high"].diff()
    dn = -d["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    atr_w = true_range(d).ewm(alpha=1.0 / n, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_w
    mdi = 100 * minus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean(), pdi, mdi


def analyze(entry, htf, cfg):
    """Berechnet alle Indikatoren, den Score und die Filter für jede Kerze."""
    d = entry.copy()
    c, h, l, o = d["close"], d["high"], d["low"], d["open"]

    for n in (9, 21, 50, 200):
        d["ema%d" % n] = ema(c, n)
    d["rsi"] = rsi(c, 14)
    macd_line = ema(c, 12) - ema(c, 26)
    d["macd_hist"] = macd_line - ema(macd_line, 9)
    d["atr"] = true_range(d).ewm(alpha=1.0 / 14, adjust=False).mean()
    d["adx"], d["pdi"], d["mdi"] = adx_calc(d)

    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["bb_up"], d["bb_low"] = mid + 2 * sd, mid - 2 * sd
    d["pctb"] = (c - d["bb_low"]) / (d["bb_up"] - d["bb_low"])

    lowest, highest = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - lowest) / (highest - lowest).replace(0, np.nan)
    d["stoch_k"] = k.rolling(3).mean()
    d["stoch_d"] = d["stoch_k"].rolling(3).mean()

    key = pd.Series(d.index.date, index=d.index)
    tp = (h + l + c) / 3
    vol = d["volume"].replace(0, np.nan)
    if vol.isna().all():
        vol = pd.Series(1.0, index=d.index)
    else:
        vol = vol.fillna(vol.median())
    d["vwap"] = (tp * vol).groupby(key).cumsum() / vol.groupby(key).cumsum()

    daily = d.groupby(key).agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
    prev = daily.shift(1)
    d["pd_high"], d["pd_low"], d["pd_close"] = key.map(prev["dh"]), key.map(prev["dl"]), key.map(prev["dc"])
    d["pivot"] = (d["pd_high"] + d["pd_low"] + d["pd_close"]) / 3
    d["r1"], d["s1"] = 2 * d["pivot"] - d["pd_low"], 2 * d["pivot"] - d["pd_high"]
    rng_prev = d["pd_high"] - d["pd_low"]
    d["r2"], d["s2"] = d["pivot"] + rng_prev, d["pivot"] - rng_prev

    d["hh20"], d["ll20"] = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    d["swing_low"], d["swing_high"] = l.rolling(10).min(), h.rolling(10).max()

    # Trend der 1 Stunden Ebene. Der Wert gilt erst nach Schluss der Stundenkerze (kein Blick in die Zukunft).
    t = htf.copy()
    t["e50"], t["e200"] = ema(t["close"], 50), ema(t["close"], 200)
    t["trend"] = 0.6 * np.sign(t["e50"] - t["e200"]) + 0.4 * np.sign(t["close"] - t["e50"])
    t.index = t.index + pd.Timedelta(hours=1)
    t.index.name = "time"
    d["htf_trend"] = t["trend"].reindex(d.index, method="ffill").fillna(0.0)

    # ---------------- Score Bausteine (Summe maximal 96, begrenzt auf 100) ----------------
    idx = d.index
    S = lambda arr: pd.Series(arr, index=idx).astype(float)

    d["s_htf"] = 25 * d["htf_trend"]

    bull = (d["ema9"] > d["ema21"]) & (d["ema21"] > d["ema50"])
    bear = (d["ema9"] < d["ema21"]) & (d["ema21"] < d["ema50"])
    d["s_ema"] = S(np.select([bull, bear, d["ema9"] > d["ema21"]], [15, -15, 4], -4))

    hist = d["macd_hist"]
    rising = hist > hist.shift(1)
    d["s_macd"] = S(np.select([(hist > 0) & rising, hist > 0, (hist < 0) & ~rising, hist < 0],
                              [10, 4, -10, -4], 0))

    r = d["rsi"]
    d["s_rsi"] = S(np.select([r >= 75, r >= 50, r <= 25, r < 50], [-6, 8, 6, -8], 0))

    kk, dd = d["stoch_k"], d["stoch_d"]
    cross_up = (kk > dd) & (kk.shift(1) <= dd.shift(1))
    cross_dn = (kk < dd) & (kk.shift(1) >= dd.shift(1))
    d["s_stoch"] = S(np.select([cross_up & (kk < 80), cross_dn & (kk > 20), kk > dd, kk < dd],
                               [6, -6, 2, -2], 0))

    d["s_vwap"] = S(np.select([c > d["vwap"], c < d["vwap"]], [8, -8], 0))

    pb = d["pctb"]
    d["s_bb"] = S(np.select([pb > 1, pb < 0, pb >= 0.5, pb < 0.5], [-3, 3, 4, -4], 0))

    d["s_breakout"] = S(np.select([c > d["hh20"], c < d["ll20"]], [10, -10], 0))
    d["s_pivot"] = S(np.select([c > d["pivot"], c < d["pivot"]], [4, -4], 0))

    body = (c - o).abs()
    rng_c = h - l
    up_w = h - np.maximum(c, o)
    lo_w = np.minimum(c, o) - l
    bull_eng = (c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))
    bear_eng = (c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))
    hammer = (lo_w > 2 * body) & (up_w <= body) & (rng_c > 0.5 * d["atr"])
    star = (up_w > 2 * body) & (lo_w <= body) & (rng_c > 0.5 * d["atr"])
    d["s_candle"] = S(np.select([bull_eng, bear_eng, hammer, star], [6, -6, 5, -5], 0))

    d["score"] = d[["s_" + x for x in COMPS]].sum(axis=1).clip(-100, 100)

    # ---------------- Filter ----------------
    hour = d.index.hour + d.index.minute / 60.0
    d["hour"] = hour
    start, end = cfg["trade_hours_berlin"]
    d["f_session"] = (hour >= start) & (hour < end) & (d.index.dayofweek < 5)
    d["f_adx"] = d["adx"] >= cfg["min_adx"]
    d["f_atr"] = d["atr"] >= cfg["min_atr_usd"]
    d["f_ext"] = (c - d["ema21"]).abs() <= cfg["max_extension_atr"] * d["atr"]
    d["f_htf_long"] = d["htf_trend"] > 0
    d["f_htf_short"] = d["htf_trend"] < 0
    d["f_rsi_long"] = d["rsi"] < 78
    d["f_rsi_short"] = d["rsi"] > 22
    base = d["f_session"] & d["f_adx"] & d["f_atr"] & d["f_ext"]
    d["long_sig"] = (d["score"] >= cfg["min_score"]) & base & d["f_htf_long"] & d["f_rsi_long"]
    d["short_sig"] = (d["score"] <= -cfg["min_score"]) & base & d["f_htf_short"] & d["f_rsi_short"]
    return d


# =====================================================================
# HANDELSPLAN
# =====================================================================
def sl_distance(atr_v, swing, price, direction, cfg):
    if not np.isfinite(atr_v) or atr_v <= 0:
        return None
    if np.isfinite(swing):
        raw = price - (swing - 0.2 * atr_v) if direction > 0 else (swing + 0.2 * atr_v) - price
    else:
        raw = 1.5 * atr_v
    return float(min(max(raw, cfg["min_sl_atr"] * atr_v), cfg["max_sl_atr"] * atr_v))


def trade_plan(row, price, direction, cfg):
    swing = row["swing_low"] if direction > 0 else row["swing_high"]
    dist = sl_distance(float(row["atr"]), float(swing), price, direction, cfg)
    if dist is None:
        return None
    sl = price - direction * dist
    tps = [price + direction * dist * rr for rr in cfg["rr_targets"]]
    risk_money = cfg["account_balance"] * cfg["risk_percent"] / 100.0
    lots = max(0.01, round(risk_money / (dist * cfg["contract_size"]), 2))
    return {"entry": price, "sl": sl, "dist": dist, "tps": tps, "lots": lots, "risk_money": risk_money}


def in_blackout(now, cfg):
    for s in cfg["news_times"]:
        try:
            t = pd.Timestamp(datetime.strptime(s, "%d.%m.%Y %H:%M")).tz_localize(TZ)
        except Exception:
            continue
        if abs((now - t).total_seconds()) / 60.0 <= cfg["news_minutes"]:
            return s
    return None


# =====================================================================
# BERICHT UND ALARM
# =====================================================================
def build_report(d, cfg, symbol, demo=False):
    last, live = d.iloc[-2], d.iloc[-1]
    price = float(live["close"])
    score = float(last["score"])
    now = pd.Timestamp.now(tz=TZ)

    direction = 1 if last["long_sig"] else (-1 if last["short_sig"] else 0)
    blocked = []
    if abs(score) >= cfg["min_score"] and direction == 0:
        dn = 1 if score > 0 else -1
        checks = [
            ("außerhalb der Handelszeit", last["f_session"]),
            ("Trendstärke (ADX) zu gering", last["f_adx"]),
            ("Schwankung zu gering", last["f_atr"]),
            ("Kurs schon zu weit gelaufen", last["f_ext"]),
            ("gegen den Trend der 1 Stunde", last["f_htf_long"] if dn > 0 else last["f_htf_short"]),
            ("RSI extrem", last["f_rsi_long"] if dn > 0 else last["f_rsi_short"]),
        ]
        blocked = [name for name, ok in checks if not ok]

    stale = False
    if not demo:
        age_min = (now - d.index[-1]).total_seconds() / 60.0
        if age_min > 45:
            stale = True
            direction = 0

    news = in_blackout(now, cfg)
    if news:
        direction = 0
        blocked.append("Nachrichtensperre um %s" % news)

    plan = trade_plan(last, price, direction, cfg) if direction != 0 else None
    if direction != 0 and plan is None:
        direction = 0

    side = direction if direction != 0 else (1 if score > 0 else -1)
    reasons = []
    for comp in COMPS:
        v = float(last["s_" + comp])
        if v * side > 0 and abs(v) >= 4:
            reasons.append((abs(v), "%s %+d" % (COMP_NAMES[comp], round(v))))
    reasons = [txt for _, txt in sorted(reasons, reverse=True)]

    ht = float(last["htf_trend"])
    if ht >= 0.99:
        trend_txt = "Aufwärtstrend (stark)"
    elif ht > 0:
        trend_txt = "Aufwärtstrend (schwach)"
    elif ht <= -0.99:
        trend_txt = "Abwärtstrend (stark)"
    else:
        trend_txt = "Abwärtstrend (schwach)"

    pb = float(last["pctb"])
    cd = float(last["s_candle"])
    vals = {
        "htf": trend_txt,
        "ema": "EMA 9: %s, 21: %s, 50: %s" % (fmt(last["ema9"]), fmt(last["ema21"]), fmt(last["ema50"])),
        "macd": "Histogramm %+.2f" % float(last["macd_hist"]),
        "rsi": "RSI %.0f" % float(last["rsi"]),
        "stoch": "K %.0f, D %.0f" % (float(last["stoch_k"]), float(last["stoch_d"])),
        "vwap": "VWAP %s" % fmt(last["vwap"]),
        "bb": ("Lage im Band %.0f Prozent" % (pb * 100)) if np.isfinite(pb) else "n/a",
        "breakout": "Hoch %s, Tief %s" % (fmt(last["hh20"]), fmt(last["ll20"])),
        "pivot": "Pivot %s" % fmt(last["pivot"]),
        "candle": "bullisch" if cd > 0 else ("bärisch" if cd < 0 else "kein Muster"),
    }

    return {
        "side": side, "comps": {x: float(last["s_" + x]) for x in COMPS}, "vals": vals,
        "symbol": symbol, "now": now, "bar_time": last.name, "price": price, "score": score,
        "direction": direction, "plan": plan, "blocked": blocked, "stale": stale,
        "reasons": reasons, "trend_txt": trend_txt, "htf": ht,
        "atr": float(last["atr"]), "adx": float(last["adx"]), "rsi": float(last["rsi"]),
        "vwap": float(last["vwap"]), "session": bool(last["f_session"]),
        "levels": {k: float(last[k]) for k in ("pd_high", "pd_low", "pivot", "r1", "r2", "s1", "s2")},
    }


def fmt(x):
    return "n/a" if x is None or not np.isfinite(x) else "%.2f" % x


def print_report(r, cfg):
    line = "=" * 62
    print("\n" + line)
    print(" %sXAUUSD%s | %s Berlin | Quelle: %s" % (B, E, r["now"].strftime("%d.%m.%Y %H:%M"), r["symbol"]))
    print(line)
    print(" Kurs: %s%s%s   ATR: %s   ADX: %s   RSI: %s" % (B, fmt(r["price"]), E, fmt(r["atr"]), fmt(r["adx"]), fmt(r["rsi"])))
    tcol = G if r["htf"] > 0 else R
    print(" Trend 1 Stunde: %s%s%s   VWAP: %s" % (tcol, r["trend_txt"], E, fmt(r["vwap"])))

    sc = r["score"]
    filled = int(round(abs(sc) / 10))
    col = G if sc > 0 else R
    bar = "█" * filled + "░" * (10 - filled)
    print(" Score: %s%+.0f%s von 100  %s%s%s" % (B, sc, E, col, bar, E))
    print(" Handelszeit: %s" % ("aktiv" if r["session"] else "nicht aktiv"))

    lv = r["levels"]
    print(" Vortag Hoch/Tief: %s / %s | Pivot %s | R1 %s | S1 %s" % (
        fmt(lv["pd_high"]), fmt(lv["pd_low"]), fmt(lv["pivot"]), fmt(lv["r1"]), fmt(lv["s1"])))
    print(line)

    if r["stale"]:
        print(" %sDaten nicht aktuell, der Markt ist vermutlich geschlossen.%s" % (Y, E))
    elif r["direction"] != 0 and r["plan"]:
        p = r["plan"]
        name = "KAUFEN (BUY)" if r["direction"] > 0 else "VERKAUFEN (SELL)"
        c = G if r["direction"] > 0 else R
        print(" %s%s>>> SIGNAL: %s%s" % (B, c, name, E))
        print("   Einstieg:   %s" % fmt(p["entry"]))
        print("   Stopp Loss: %s  (Abstand %s)" % (fmt(p["sl"]), fmt(p["dist"])))
        for i, (tp, rr) in enumerate(zip(p["tps"], cfg["rr_targets"]), 1):
            print("   Ziel %d:     %s  (%.1f zu 1)" % (i, fmt(tp), rr))
        print("   Lotgröße:   %.2f  (Risiko %.2f Dollar bei %.1f Prozent)" % (p["lots"], p["risk_money"], cfg["risk_percent"]))
        print("   Gründe:     %s" % ", ".join(r["reasons"][:5]))
        print("   Tipp: Bei Ziel 1 die Hälfte schließen und den Stopp auf Einstieg ziehen.")
    else:
        print(" %sKEIN SIGNAL, abwarten.%s" % (Y, E))
        if r["blocked"]:
            print(" Starker Score, aber blockiert: %s" % ", ".join(r["blocked"]))
    print(line)


def beep():
    try:
        import winsound
        winsound.Beep(1200, 300)
        winsound.Beep(1600, 300)
    except Exception:
        print("\a", end="")


def telegram(cfg, text):
    if not (cfg["telegram_token"] and cfg["telegram_chat_id"]) or requests is None:
        return
    try:
        requests.post("https://api.telegram.org/bot%s/sendMessage" % cfg["telegram_token"],
                      data={"chat_id": cfg["telegram_chat_id"], "text": text}, timeout=10)
    except Exception as ex:
        print("Telegram Fehler:", ex)


def log_signal(r, cfg):
    p = r["plan"]
    new = not os.path.exists(cfg["log_file"])
    with open(cfg["log_file"], "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(["Zeit", "Richtung", "Einstieg", "Stopp", "Ziel1", "Ziel2", "Ziel3", "Lot", "Score"])
        w.writerow([r["now"].strftime("%d.%m.%Y %H:%M"), "BUY" if r["direction"] > 0 else "SELL",
                    round(p["entry"], 2), round(p["sl"], 2)] + [round(x, 2) for x in p["tps"]] +
                   [p["lots"], round(r["score"])])


def send_alert(r, cfg):
    p = r["plan"]
    side = "BUY" if r["direction"] > 0 else "SELL"
    text = ("XAUUSD %s Signal\nZeit: %s\nEinstieg: %s\nStopp Loss: %s\nZiel 1: %s\nZiel 2: %s\nZiel 3: %s\n"
            "Lot: %.2f\nScore: %+.0f\nGründe: %s") % (
        side, r["now"].strftime("%d.%m.%Y %H:%M"), fmt(p["entry"]), fmt(p["sl"]),
        fmt(p["tps"][0]), fmt(p["tps"][1]), fmt(p["tps"][2]), p["lots"], r["score"], ", ".join(r["reasons"][:4]))
    if cfg["sound"]:
        beep()
    telegram(cfg, text)
    log_signal(r, cfg)


# =====================================================================
# BACKTEST
# =====================================================================
def run_backtest(d, cfg):
    n = len(d)
    o, h, l, c = (d[x].values for x in ("open", "high", "low", "close"))
    atr, sw_lo, sw_hi = d["atr"].values, d["swing_low"].values, d["swing_high"].values
    longs, shorts = d["long_sig"].values, d["short_sig"].values
    hours, score = d["hour"].values, d["score"].values
    end_hour = cfg["trade_hours_berlin"][1] - 0.25
    rr = cfg["backtest_rr"]
    trades = []
    i = 60
    while i < n - 2:
        if not (longs[i] or shorts[i]):
            i += 1
            continue
        dirn = 1 if longs[i] else -1
        entry = o[i + 1]
        dist = sl_distance(atr[i], sw_lo[i] if dirn > 0 else sw_hi[i], entry, dirn, cfg)
        if dist is None:
            i += 1
            continue
        sl, tp = entry - dirn * dist, entry + dirn * dist * rr
        j, ex, why = i + 1, None, "Zeit"
        while j < n and j - (i + 1) < cfg["max_bars_in_trade"]:
            hit_sl = l[j] <= sl if dirn > 0 else h[j] >= sl
            hit_tp = h[j] >= tp if dirn > 0 else l[j] <= tp
            if hit_sl:
                ex, why = sl, "Stopp"
                break
            if hit_tp:
                ex, why = tp, "Ziel"
                break
            if hours[j] >= end_hour:
                ex, why = c[j], "Handelsende"
                break
            j += 1
        if ex is None:
            j = min(j, n - 1)
            ex = c[j]
        r_mult = dirn * (ex - entry) / dist - cfg["spread_usd"] / dist
        trades.append({"Zeit": d.index[i + 1].strftime("%d.%m.%Y %H:%M"),
                       "Richtung": "BUY" if dirn > 0 else "SELL", "Einstieg": round(entry, 2),
                       "Ausstieg": round(ex, 2), "Grund": why, "R": round(r_mult, 3),
                       "Score": round(float(score[i]))})
        i = j + 1
    return pd.DataFrame(trades)


def print_backtest(t, cfg):
    line = "=" * 62
    print("\n" + line)
    print(" BACKTEST XAUUSD | Ziel %.1f zu 1 | Kosten %.2f Dollar" % (cfg["backtest_rr"], cfg["spread_usd"]))
    print(line)
    if t.empty:
        print(" Keine Trades im Zeitraum. Senke min_score oder min_adx testweise.")
        return
    wins = t[t["R"] > 0]["R"].sum()
    losses = -t[t["R"] <= 0]["R"].sum()
    pf = wins / losses if losses > 0 else float("inf")
    cum = t["R"].cumsum()
    max_dd_r = (cum.cummax() - cum).max()
    eq = (1 + t["R"] * cfg["risk_percent"] / 100.0).cumprod()
    dd_pct = ((eq.cummax() - eq) / eq.cummax()).max() * 100
    print(" Trades:            %d (BUY %d, SELL %d)" % (len(t), (t["Richtung"] == "BUY").sum(), (t["Richtung"] == "SELL").sum()))
    print(" Trefferquote:      %.1f Prozent" % ((t["R"] > 0).mean() * 100))
    print(" Durchschnitt:      %+.2f R pro Trade" % t["R"].mean())
    print(" Profitfaktor:      %.2f" % pf)
    print(" Summe:             %+.1f R" % t["R"].sum())
    print(" Max Drawdown:      %.1f R (%.1f Prozent Konto)" % (max_dd_r, dd_pct))
    print(" Kontoentwicklung:  %+.1f Prozent bei %.1f Prozent Risiko" % ((eq.iloc[-1] - 1) * 100, cfg["risk_percent"]))
    print(" Ausstiege:         %s" % ", ".join("%s %d" % (k, v) for k, v in t["Grund"].value_counts().items()))
    print(line)
    t.to_csv("backtest_trades.csv", sep=";", index=False, encoding="utf-8")
    print(" Alle Trades gespeichert in backtest_trades.csv")
    print(" Achtung: Vergangenheit ist keine Garantie. Teste auf einem Demokonto weiter.")


# =====================================================================
# BETRIEB
# =====================================================================
def run_live(cfg):
    state = {"bar": None, "dir": 0, "time": None}
    print("Live Überwachung gestartet. Beenden mit Strg+C.")
    try:
        while True:
            try:
                entry, htf, sym = load_data(cfg)
                d = analyze(entry, htf, cfg)
                r = build_report(d, cfg, sym)
                print_report(r, cfg)
                if r["direction"] != 0:
                    mins = None if state["time"] is None else (r["now"] - state["time"]).total_seconds() / 60.0
                    fresh = r["bar_time"] != state["bar"]
                    if fresh and (mins is None or mins >= cfg["cooldown_minutes"] or r["direction"] != state["dir"]):
                        send_alert(r, cfg)
                        state.update({"bar": r["bar_time"], "dir": r["direction"], "time": r["now"]})
            except Exception as ex:
                print("Fehler:", ex)
            time.sleep(cfg["refresh_seconds"])
    except KeyboardInterrupt:
        print("\nBeendet.")


def main():
    os.system("")  # aktiviert Farben unter Windows
    cfg = CONFIG
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "hilfe"

    if cmd == "live":
        run_live(cfg)
    elif cmd == "once":
        entry, htf, sym = load_data(cfg)
        print_report(build_report(analyze(entry, htf, cfg), cfg, sym), cfg)
    elif cmd == "backtest":
        entry, htf, sym = load_data(cfg, cfg["backtest_period"])
        print("Daten geladen: %d Kerzen (%s)" % (len(entry), sym))
        print_backtest(run_backtest(analyze(entry, htf, cfg), cfg), cfg)
    elif cmd == "demo":
        entry, htf, sym = make_demo(seed=42)
        d = analyze(entry, htf, cfg)
        print_report(build_report(d, cfg, sym, demo=True), cfg)
        print("\nBacktest auf künstlichen Zufallsdaten (nur zum Test der Technik):")
        print_backtest(run_backtest(d, cfg), cfg)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
