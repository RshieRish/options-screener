#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hedge-Fund-Grade Options Scanner + Streamlit GUI
(yfinance + advanced regime + Monte-Carlo + Groq explanations + REAL-TIME quotes)

NEW IN THIS BUILD
- Live quotes via pluggable provider:
  * Polygon WebSockets (underlyings + options) when POLYGON_API_KEY is set
  * YFinance polling fallback (no key) for watched legs/underlyings
- Live repricing of the currently viewed idea and optional ‘auto-refresh’

Requirements:
  pip install yfinance pandas numpy requests beautifulsoup4 pytz python-dateutil tabulate streamlit matplotlib openai websocket-client

Optional env:
  export GROQ_API_KEY="YOUR_GROQ_KEY"
  export POLYGON_API_KEY="YOUR_POLYGON_KEY"

Notes:
- Yahoo doesn't provide WS. True live options quotes require a market data vendor (e.g. Polygon).
- Polygon symbols for options use OCC w/ 'O:' prefix, e.g. O:AAPL241018C00175000
"""

import os, sys, re, math, time, json, pickle, argparse, warnings, hashlib, random, threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import concurrent.futures as cf

import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from tabulate import tabulate

warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------- Config -----------------
APP_VERSION = "4.1-rt"
TIMEZONE = "America/New_York"
REQUEST_SLEEP = 0.10
OPTIONS_TTL_MIN = 10
MAX_EXPS_PER_SYMBOL_DEFAULT = 2
PREMIUM_CAP = 100.0
TOP_N = 60
RISK_FREE = 0.045
DIV_YIELD_DEFAULT = 0.0
MIN_OI = 20
MIN_VOL = 1
MIN_BID = 0.01
MAX_WIDTH = 2.0
MNY_BOUNDS = (0.85, 1.15)
PER_STRAT_CAP = 3
THREAD_WORKERS = 10
MC_SIMS = 1200
MC_TOP = 180
BREADTH_SAMPLE = 250
BETA_LOOKBACK = 60
MOM_LOOKBACK = 20
HV_LOOKBACK = 20

# Strategy names
STRAT_LONG_CALL = "Long Call"
STRAT_LONG_PUT  = "Long Put"
STRAT_BULL_CALL = "Bull Call (debit)"
STRAT_BEAR_CALL = "Bear Call (credit)"
STRAT_BULL_PUT  = "Bull Put (credit)"
STRAT_BEAR_PUT  = "Bear Put (debit)"
ALL_STRATS = [STRAT_LONG_CALL, STRAT_LONG_PUT, STRAT_BULL_CALL, STRAT_BEAR_CALL, STRAT_BULL_PUT, STRAT_BEAR_PUT]

# ----------------- Utils -----------------
def log(msg): print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
def now_et(): return datetime.now(pytz.timezone(TIMEZONE))
def safe_float(x, default=np.nan):
    try:
        if x is None: return default
        if isinstance(x, str) and x.strip()=="":
            return default
        return float(x)
    except Exception:
        return default
def clean_symbol(sym: str) -> str: 
    return sym.replace(".", "-").strip().upper()

def _to_text(x):
    # Always return a plain string for display
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    if isinstance(x, (list, tuple)):
        # join bullets nicely
        return " • " + "\n • ".join(str(i) for i in x) if len(x) else ""
    if isinstance(x, dict):
        return json.dumps(x, ensure_ascii=False)
    return str(x)

def pct(x, y):
    if y == 0 or not np.isfinite(x) or not np.isfinite(y): return np.nan
    return x / y

# ----------------- Disk caches -----------------
CACHE_DIR = Path(".options_cache"); CACHE_DIR.mkdir(exist_ok=True)
LLM_CACHE_DIR = Path(".llm_cache"); LLM_CACHE_DIR.mkdir(exist_ok=True)
STATE_DIR = Path(".state"); STATE_DIR.mkdir(exist_ok=True)

def _chain_key(symbol: str, exp: str) -> Path:
    h = hashlib.sha1(f"{symbol}-{exp}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"{symbol}_{exp}_{h}.pkl"

def cache_chain_load(symbol: str, exp: str):
    p = _chain_key(symbol, exp)
    if not p.exists(): return None
    age_min = (datetime.utcnow() - datetime.utcfromtimestamp(p.stat().st_mtime)).total_seconds()/60.0
    if age_min > OPTIONS_TTL_MIN: return None
    try:
        with open(p, "rb") as f: return pickle.load(f)
    except Exception: return None

def cache_chain_save(symbol: str, exp: str, data):
    p = _chain_key(symbol, exp)
    try:
        with open(p, "wb") as f: pickle.dump(data, f)
    except Exception: pass

def _llm_key(s: str) -> Path:
    h = hashlib.sha1(s.encode()).hexdigest()
    return LLM_CACHE_DIR / f"{h}.json"

def llm_cache_get(key: str, ttl_min=240) -> Optional[dict]:
    p = _llm_key(key)
    if not p.exists(): return None
    age_min = (datetime.utcnow() - datetime.utcfromtimestamp(p.stat().st_mtime)).total_seconds()/60.0
    if age_min > ttl_min: return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None

def llm_cache_put(key: str, obj: dict):
    p = _llm_key(key)
    try:
        p.write_text(json.dumps(obj, ensure_ascii=False))
    except Exception: pass

# ----------------- Universe (Wikipedia) -----------------
def fetch_url(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent":"Mozilla/5.0"})
            r.raise_for_status()
            return r.text
        except Exception as e:
            log(f"Fetch error {url}: {e} (try {attempt+1}/3)")
            time.sleep(1.0+attempt)
    return None

def fetch_sp500_symbols():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = fetch_url(url)
    out = []
    if html:
        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table", {"id":"constituents"}) or soup.find("table", {"class":"wikitable"})
        if table:
            for row in table.find_all("tr")[1:]:
                tds = row.find_all("td")
                if not tds: continue
                sym = clean_symbol(tds[0].get_text(strip=True))
                if sym: out.append(sym)
    return list(dict.fromkeys(out))

def fetch_nasdaq100_symbols():
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    html = fetch_url(url)
    out = []
    if html:
        soup = BeautifulSoup(html, "html.parser")
        for table in soup.find_all("table", {"class":"wikitable"}):
            headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
            if not headers: continue
            if any("ticker" in h or "symbol" in h for h in headers):
                for row in table.find_all("tr")[1:]:
                    tds = row.find_all("td")
                    if not tds: continue
                    cand = clean_symbol(tds[0].get_text(strip=True))
                    if not cand or not cand.isupper() or len(cand) > 6:
                        if len(tds) > 1:
                            cand2 = clean_symbol(tds[1].get_text(strip=True))
                            if cand2 and cand2.isupper(): cand = cand2
                    if cand and cand.isupper(): out.append(cand)
    return list(dict.fromkeys(out))

def fetch_universe(limit=None):
    log("Fetching S&P 500 from Wikipedia…")
    spx = fetch_sp500_symbols(); log(f"S&P 500 symbols fetched: {len(spx)}")
    time.sleep(REQUEST_SLEEP)
    log("Fetching NASDAQ-100 from Wikipedia…")
    ndx = fetch_nasdaq100_symbols(); log(f"NASDAQ-100 symbols fetched: {len(ndx)}")
    u = sorted(list(dict.fromkeys(spx + ndx)))
    return u[:limit] if limit else u

# ----------------- History & indicators -----------------
def fetch_hist(tk: yf.Ticker, days="180d", interval="1d") -> pd.DataFrame:
    try:
        df = tk.history(period=days, interval=interval, auto_adjust=False)
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def sma(series, n): return series.rolling(n).mean()

def rsi(series, n=14):
    d = series.diff()
    gain = d.clip(lower=0); loss = -d.clip(upper=0)
    avg_gain = gain.rolling(n).mean(); avg_loss = loss.rolling(n).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    return (100 - 100 / (1 + rs)).fillna(50)

def realized_vol(series, n=20):
    try:
        ret = np.log(pd.Series(series).astype(float)).diff()
        if ret.dropna().shape[0] < n:
            return np.nan
        rv = ret.rolling(n).std().iloc[-1]
        if pd.isna(rv):
            return np.nan
        return float(rv * np.sqrt(252.0))
    except Exception:
        return np.nan

def linear_slope(x: np.ndarray):
    if len(x) < 3: return np.nan
    y = np.asarray(x, float)
    t = np.arange(len(y))
    b = np.polyfit(t, y, 1)[0]
    return float(b / max(1e-8, y[-1]))

def beta_vs_spy(sym_hist: pd.DataFrame, spy_hist: pd.DataFrame, n=BETA_LOOKBACK):
    try:
        a = np.log(sym_hist["Close"]).diff().dropna().tail(n)
        b = np.log(spy_hist["Close"]).diff().dropna().tail(n)
        m = min(len(a), len(b))
        if m < 10: return np.nan
        a = a.tail(m); b = b.tail(m)
        cov = np.cov(a, b)[0,1]; var = np.var(b)
        return float(cov/var) if var>0 else np.nan
    except Exception:
        return np.nan

# ----------------- Greeks & POP (BS) -----------------
def _norm_cdf(x): return 0.5*(1.0+math.erf(x/math.sqrt(2)))
def _norm_pdf(x): return math.exp(-0.5*x*x)/math.sqrt(2*math.pi)
def _d1_d2(S, K, T, r, q, sigma):
    if S<=0 or K<=0 or T<=0 or sigma<=0: 
        return np.nan, np.nan
    d1 = (math.log(S/K)+ (r - q + 0.5*sigma*sigma)*T)/(sigma*math.sqrt(T))
    d2 = d1 - sigma*math.sqrt(T)
    return d1, d2
def bs_greeks(S, K, T, r, q, sigma, opt_type):
    d1, d2 = _d1_d2(S,K,T,r,q,sigma)
    if np.isnan(d1): 
        return dict(delta=np.nan,gamma=np.nan,theta=np.nan,vega=np.nan,rho=np.nan)
    Nd1 = _norm_cdf(d1); Nd2 = _norm_cdf(d2); nd1 = _norm_pdf(d1)
    disc_q = math.exp(-q*T); disc_r = math.exp(-r*T)
    if opt_type=="call":
        delta = disc_q * Nd1
        rho = K*T*disc_r*Nd2
        theta = (- (S*disc_q*nd1*sigma)/(2*math.sqrt(T))
                 - r*K*disc_r*Nd2 + q*S*disc_q*Nd1)
    else:
        delta = disc_q * (Nd1 - 1.0)
        rho = -K*T*disc_r*_norm_cdf(-d2)
        theta = (- (S*disc_q*nd1*sigma)/(2*math.sqrt(T))
                 + r*K*disc_r*_norm_cdf(-d2) - q*S*disc_q*_norm_cdf(-d1))
    gamma = disc_q * nd1/(S*sigma*math.sqrt(T))
    vega = S*disc_q*nd1*math.sqrt(T)
    return dict(delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)
def pop_above(S0, BE, T, r, q, sigma):
    if S0<=0 or BE<=0 or T<=0 or sigma<=0: return np.nan
    mu = (r - q - 0.5*sigma*sigma)*T
    z = (math.log(BE/S0) - mu)/(sigma*math.sqrt(T))
    return 1.0 - _norm_cdf(z)
def pop_below(S0, BE, T, r, q, sigma):
    p = pop_above(S0, BE, T, r, q, sigma)
    return 1.0 - p if not np.isnan(p) else np.nan

def mid_price(bid, ask, last):
    xs = [x for x in [bid, ask, last] if pd.notna(x) and x and x>0]
    if not xs: return np.nan
    if pd.notna(bid) and pd.notna(ask) and bid>0 and ask>0:
        return (bid+ask)/2.0
    return xs[0]

def liquidity_score(oi, vol, bid, ask):
    oi = safe_float(oi, 0.0); vol = safe_float(vol, 0.0)
    bid = safe_float(bid, np.nan); ask = safe_float(ask, np.nan)
    spread = (ask - bid) if (pd.notna(ask) and pd.notna(bid) and ask>bid) else 0.5
    base = 0.0
    base += min(oi/500.0, 1.0) * 0.6
    base += min(vol/200.0, 1.0) * 0.3
    base += (1.0 - min(spread/0.5, 1.0)) * 0.1
    return max(0.0, min(base, 1.0))

def expected_move_pct(iv_frac, days):
    if not iv_frac or iv_frac<=0 or days<=0: return np.nan
    return iv_frac * math.sqrt(days/365.0)

def sigmoid(x):
    try: return 1/(1+math.exp(-x))
    except OverflowError: return 0.0 if x<0 else 1.0

def greeks_fit_score(strat, legs_greeks):
    total = {"delta":0,"gamma":0,"theta":0,"vega":0,"rho":0}
    for g in legs_greeks:
        for k in total: total[k] += g.get(k,0.0)
    gamma = abs(total["gamma"]); vega = abs(total["vega"]); theta = total["theta"]
    if "credit" in strat:
        score = 0.5*sigmoid(theta/50) + 0.25*sigmoid(1.0/(1.0+gamma*10)) + 0.25*sigmoid(1.0/(1.0+vega/50))
    else:
        score = 0.5*sigmoid(gamma*50) + 0.25*sigmoid(vega/50) + 0.25*sigmoid(-theta/50)
    return float(max(0.0, min(1.0, score)))

def leg_line(side, sym, typ, exp_dt, strike, px_est, bid, ask):
    exp_str = exp_dt.astimezone(pytz.timezone(TIMEZONE)).date().isoformat()
    typ_name = "Call" if typ=="call" else "Put"
    approx = f"~{px_est:.2f}" if pd.notna(px_est) else "n/a"
    return f"{'BUY' if side>0 else 'SELL'} {sym} {typ_name} expiring {exp_str} strike {strike:.2f} @ {approx} (bid {safe_float(bid,0):.2f} / ask {safe_float(ask,0):.2f})"

# ----------------- Macro regime (advanced) -----------------
def _trend(sym, days="180d"):
    tk = yf.Ticker(sym)
    df = fetch_hist(tk, days=days, interval="1d")
    if df.empty: 
        return dict(up=None, rv=np.nan, slope=np.nan, price=np.nan)
    close = df["Close"].astype(float)
    s20 = sma(close,20); s50 = sma(close,50)
    up = bool(s20.iloc[-1] > s50.iloc[-1]) if len(close)>=50 else None
    rv = realized_vol(close, 20) if len(close)>=21 else np.nan
    sl = linear_slope(close.tail(30).values) if len(close)>=30 else np.nan
    return dict(up=up, rv=rv, slope=sl, price=float(close.iloc[-1]))

def market_regime_advanced(sample_symbols: List[str]):
    res = {}
    res["SPY"] = _trend("SPY")
    res["QQQ"] = _trend("QQQ")
    res["IWM"] = _trend("IWM")
    res["VIX"] = _trend("^VIX")
    try:
        res["VIX9D"] = _trend("^VIX9D")
    except Exception:
        res["VIX9D"] = dict(up=None, rv=np.nan, slope=np.nan, price=np.nan)
    hyg = yf.Ticker("HYG"); lqd = yf.Ticker("LQD")
    h = fetch_hist(hyg, days="180d"); l = fetch_hist(lqd, days="180d")
    if not h.empty and not l.empty:
        ratio = (h["Close"]/l["Close"]).dropna()
        r20 = ratio.rolling(20).mean()
        res["HYG_LQD_up"] = bool(ratio.iloc[-1] > r20.iloc[-1]) if len(ratio)>=20 else None
        res["HYG_LQD_slope"] = linear_slope(ratio.tail(30).values) if len(ratio)>=30 else np.nan
    else:
        res["HYG_LQD_up"] = None; res["HYG_LQD_slope"] = np.nan
    dx = _trend("DX-Y.NYB")
    res["DX"] = dx
    res["TNX"] = _trend("^TNX")
    res["FVX"] = _trend("^FVX")
    curve_slope = np.nan
    if np.isfinite(safe_float(res["TNX"]["price"])) and np.isfinite(safe_float(res["FVX"]["price"])):
        curve_slope = safe_float(res["TNX"]["price"]) - safe_float(res["FVX"]["price"])
    res["curve_slope"] = curve_slope
    sample = sample_symbols[:BREADTH_SAMPLE]
    breadth_hits = 0; breadth_total = 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for sym in sample:
            futs.append(ex.submit(_trend, sym))
        for f in cf.as_completed(futs):
            try:
                t = f.result()
                if t["up"] is not None:
                    breadth_total += 1
                    if t["up"]: breadth_hits += 1
            except Exception:
                pass
    breadth = pct(breadth_hits, max(1, breadth_total))
    res["breadth"] = breadth

    bullish_votes = 0; bearish_votes = 0; items = 0
    def vote(cond_bull, cond_bear):
        nonlocal bullish_votes, bearish_votes, items
        if cond_bull is None and cond_bear is None: return
        items += 1
        if cond_bull: bullish_votes += 1
        if cond_bear: bearish_votes += 1

    for k in ["SPY","QQQ","IWM"]:
        up = res[k]["up"]
        vote(cond_bull=True if up is True else None,
             cond_bear=True if up is False else None)
    vix_up = res["VIX"]["up"]
    vote(cond_bull=True if vix_up is False else None,
         cond_bear=True if vix_up is True else None)
    try:
        v9 = res["VIX9D"]["price"]; v30 = res["VIX"]["price"]
        if np.isfinite(v9) and np.isfinite(v30):
            contango = v9 < v30
            vote(cond_bull=contango, cond_bear=(not contango))
    except Exception:
        pass
    if res["HYG_LQD_up"] is not None:
        vote(cond_bull=res["HYG_LQD_up"], cond_bear=(not res["HYG_LQD_up"]))
    dx_up = res["DX"]["up"]
    if dx_up is not None:
        vote(cond_bull=(not dx_up), cond_bear=dx_up)
    if np.isfinite(res["breadth"]):
        vote(cond_bull=bool(res["breadth"]>0.55), cond_bear=bool(res["breadth"]<0.45))

    score = (bullish_votes - bearish_votes)/max(1, items)
    if score >= 0.3: label = "bullish"
    elif score <= -0.3: label = "bearish"
    else: label = "neutral"

    return dict(label=label, score=score, details=res)

def regime_align_bonus(strat: str, label: str) -> float:
    if label=="neutral": return 0.5
    bulls = {STRAT_LONG_CALL, STRAT_BULL_CALL, STRAT_BULL_PUT}
    bears = {STRAT_LONG_PUT, STRAT_BEAR_CALL, STRAT_BEAR_PUT}
    if label=="bullish" and strat in bulls: return 1.0
    if label=="bearish" and strat in bears: return 1.0
    return 0.0

# ----------------- Build strategies -----------------
def _T_years(exp_dt_utc):
    T = (exp_dt_utc - datetime.now(timezone.utc)).total_seconds()/86400.0/365.0
    return max(T, 1e-6)

def _common_filters_row(row):
    oi = safe_float(row.get("openInterest"), 0.0)
    vol = safe_float(row.get("volume"), 0.0)
    bid = safe_float(row.get("bid"), 0.0)
    ask = safe_float(row.get("ask"), 0.0)
    if oi < MIN_OI or vol < MIN_VOL or bid < MIN_BID or ask < MIN_BID: 
        return False
    return True

def _iv_skew_proxy(calls, puts, S):
    if calls.empty or puts.empty: return np.nan
    call_iv = np.nan; put_iv = np.nan
    try:
        call = calls.iloc[(calls["strike"] - 1.05*S).abs().argsort()[:3]]
        put  = puts.iloc[(puts["strike"] - 0.95*S).abs().argsort()[:3]]
        call_iv = np.nanmean(pd.to_numeric(call["impliedVolatility"], errors="coerce"))
        put_iv  = np.nanmean(pd.to_numeric(put["impliedVolatility"],  errors="coerce"))
        if not np.isfinite(call_iv) or not np.isfinite(put_iv): return np.nan
        return float(put_iv - call_iv)
    except Exception:
        return np.nan

def build_candidates_for_exp(symbol, tk, spot, calls, puts, exp_dt_utc, div_yield, hist90, earn_dt, div_dt, cfg, regime):
    tz_et = pytz.timezone(TIMEZONE)
    if cfg["guard_events"]:
        if earn_dt and abs((exp_dt_utc - earn_dt).total_seconds()) <= 2*24*3600: return []
        if div_dt  and abs((exp_dt_utc - div_dt ).total_seconds()) <= 2*24*3600: return []

    S = spot; T = _T_years(exp_dt_utc); r = RISK_FREE; q = div_yield

    calls = calls[(calls["bid"]>=MIN_BID) & (calls["ask"]>=MIN_BID)].copy()
    puts  = puts[(puts["bid"]>=MIN_BID) & (puts["ask"]>=MIN_BID)].copy()
    if calls.empty and puts.empty: return []

    for df, typ in [(calls,"call"), (puts,"put")]:
        if df.empty: continue
        df["_type"] = typ
        df["_exp_dt"] = exp_dt_utc

    trend = {"sma5_gt_sma20": None, "rsi": None, "flow": None}
    if not hist90.empty:
        close = hist90["Close"].astype(float)
        vol = hist90["Volume"] if "Volume" in hist90 else pd.Series(index=close.index, data=np.nan)
        s5, s20 = sma(close,5), sma(close,20)
        trend["sma5_gt_sma20"] = bool(safe_float(s5.iloc[-1]) > safe_float(s20.iloc[-1])) if len(close)>=20 else None
        trend["rsi"] = safe_float(rsi(close,14).iloc[-1], 50.0)
        trend["flow"] = safe_float((vol/vol.rolling(20).mean()).iloc[-1], np.nan) if len(vol)>=20 else np.nan

    beta = np.nan
    try:
        spy = yf.Ticker("SPY"); spy90 = fetch_hist(spy, days="120d")
        if not spy90.empty and not hist90.empty:
            beta = beta_vs_spy(hist90, spy90, n=BETA_LOOKBACK)
    except Exception:
        pass

    mom_slope = np.nan; gap20 = np.nan; hv20 = np.nan
    if not hist90.empty:
        cl = hist90["Close"].astype(float)
        if len(cl)>=MOM_LOOKBACK+2:
            mom_slope = linear_slope(cl.tail(MOM_LOOKBACK).values)
        if len(cl)>=20:
            gap20 = float((cl.iloc[-1] - cl.rolling(20).mean().iloc[-1]) / cl.iloc[-1])
        hv20 = realized_vol(cl, HV_LOOKBACK) if len(cl)>=HV_LOOKBACK+2 else np.nan

    skew_proxy = _iv_skew_proxy(calls, puts, S)

    def _make_rec(strat, legs_struct, debit_or_credit, iv_ref, BE, POP, max_profit, max_risk, liq, greeks_sum):
        regime_bonus = regime_align_bonus(strat, regime["label"])
        momentum_align = 0.5
        if np.isfinite(mom_slope):
            if mom_slope>0 and strat in {STRAT_LONG_CALL, STRAT_BULL_CALL, STRAT_BULL_PUT}: momentum_align = 1.0
            elif mom_slope<0 and strat in {STRAT_LONG_PUT, STRAT_BEAR_CALL, STRAT_BEAR_PUT}: momentum_align = 1.0
            else: momentum_align = 0.0
        skew_align = 0.5
        if np.isfinite(skew_proxy):
            if skew_proxy>0 and strat in {STRAT_LONG_PUT, STRAT_BEAR_CALL, STRAT_BEAR_PUT}: skew_align = 1.0
            elif skew_proxy<0 and strat in {STRAT_LONG_CALL, STRAT_BULL_CALL, STRAT_BULL_PUT}: skew_align = 1.0
            else: skew_align = 0.0

        em = expected_move_pct(iv_ref, cfg["horizon_days"]) if iv_ref else np.nan
        cost = abs(debit_or_credit)
        if isinstance(max_profit, (float,int)) and cost>0:
            ROR = max_profit / cost
        else:
            ROR = (em*100)/max(cost,0.05) if (pd.notna(em) and cost>0) else 1.0
        ROR_scaled = min(ROR, 5.0)

        greeks_fit = greeks_fit_score(strat, greeks_sum)

        pre_edge = (0.20*(POP or 0) + 0.20*(ROR_scaled/5.0) + 0.15*liq + 0.10*greeks_fit
                    + 0.15*regime_bonus + 0.10*momentum_align + 0.10*skew_align)

        leg_lines = []
        for leg in legs_struct:
            leg_lines.append(leg_line(leg["side"], symbol, leg["type"], leg["exp_dt"], leg["strike"], leg["mid"], leg["bid"], leg["ask"]))

        return dict(
            symbol=symbol, spot=round(S,2), strategy=strat,
            expiry=legs_struct[0]["exp_dt"].astimezone(pytz.timezone(TIMEZONE)).date().isoformat(),
            legs="\n".join(leg_lines), legs_struct=legs_struct,
            net_premium=round(debit_or_credit,2), max_profit=(round(max_profit,2) if isinstance(max_profit,(int,float)) else max_profit),
            max_risk=round(max_risk,2) if isinstance(max_risk,(int,float)) else max_risk,
            breakeven=round(BE,2) if BE is not None else None,
            delta=sum(g["delta"] for g in greeks_sum),
            gamma=sum(g["gamma"] for g in greeks_sum),
            theta=sum(g["theta"] for g in greeks_sum),
            vega=sum(g["vega"] for g in greeks_sum),
            rho=sum(g["rho"] for g in greeks_sum),
            iv=iv_ref*100.0 if iv_ref else np.nan,
            pop=POP, edge_pre=pre_edge, liquidity=liq,
            beta=beta, momentum=mom_slope, gap20=gap20, hv20=hv20, skew_proxy=skew_proxy,
            pack_cost=round(max(0.0, debit_or_credit),2),
        )

    out = []

    # Singles
    for df in [calls, puts]:
        if df.empty: continue
        for _, o in df.iterrows():
            if not _common_filters_row(o): continue
            K = safe_float(o["strike"])
            iv = safe_float(o.get("impliedVolatility"), np.nan)
            if not pd.notna(iv) or iv<=0: continue
            ratio = K/S if o["_type"]=="call" else S/K
            if not (MNY_BOUNDS[0] <= ratio <= MNY_BOUNDS[1]): continue
            est = mid_price(o["bid"], o["ask"], o.get("lastPrice"))
            if not pd.notna(est) or est*100 > PREMIUM_CAP: continue
            g = bs_greeks(S, K, T, RISK_FREE, div_yield, iv, o["_type"])
            occ = o.get("contractSymbol")  # yfinance contract symbol
            if o["_type"]=="call":
                strat = STRAT_LONG_CALL; BE = K + est
                POP = pop_above(S, BE, T, RISK_FREE, div_yield, iv)
                max_profit = "unlimited"; max_risk = est*100
                legs_struct=[{"side":+1,"type":"call","strike":K,"exp_dt":exp_dt_utc,"mid":est,"bid":o["bid"],"ask":o["ask"],"contract":occ}]
                rec = _make_rec(strat, legs_struct, est*100, iv, BE, POP, max_profit, max_risk,
                                liquidity_score(o.get("openInterest"), o.get("volume"), o.get("bid"), o.get("ask")),
                                [g])
                out.append(rec)
            else:
                strat = STRAT_LONG_PUT; BE = K - est
                POP = pop_below(S, BE, T, RISK_FREE, div_yield, iv)
                max_profit = "large"; max_risk = est*100
                legs_struct=[{"side":+1,"type":"put","strike":K,"exp_dt":exp_dt_utc,"mid":est,"bid":o["bid"],"ask":o["ask"],"contract":occ}]
                rec = _make_rec(strat, legs_struct, est*100, iv, BE, POP, max_profit, max_risk,
                                liquidity_score(o.get("openInterest"), o.get("volume"), o.get("bid"), o.get("ask")),
                                [g])
                out.append(rec)

    # Verticals helper
    def _liq2(a, b):
        return liquidity_score((a.openInterest or 0)+(b.openInterest or 0),
                               (a.volume or 0)+(b.volume or 0),
                               min(safe_float(a.bid,0), safe_float(b.bid,0)),
                               max(safe_float(a.ask,0), safe_float(b.ask,0)))

    # Bull Call (debit)
    cs = calls.sort_values("strike").reset_index(drop=True) if not calls.empty else calls
    for i in range(len(cs)-1):
        buy = cs.iloc[i]
        for j in range(i+1, min(len(cs), i+8)):
            sell = cs.iloc[j]
            width = safe_float(sell.strike) - safe_float(buy.strike)
            if width<=0 or width>MAX_WIDTH: continue
            ratio = safe_float(buy.strike)/S
            if not (MNY_BOUNDS[0] <= ratio <= MNY_BOUNDS[1]): continue
            buy_mid = mid_price(buy.bid, buy.ask, buy.get("lastPrice"))
            sell_mid= mid_price(sell.bid, sell.ask, sell.get("lastPrice"))
            if not (pd.notna(buy_mid) and pd.notna(sell_mid)): continue
            debit = (buy_mid - sell_mid)*100
            if debit<=0 or debit>PREMIUM_CAP: continue
            iv = safe_float(buy.impliedVolatility, np.nan)
            if not pd.notna(iv) or iv<=0: continue
            BE = safe_float(buy.strike) + debit/100.0
            POP = pop_above(S, BE, T, RISK_FREE, div_yield, iv)
            max_profit = width*100 - debit; max_risk = debit
            g_buy  = bs_greeks(S, safe_float(buy.strike), T, RISK_FREE, div_yield, iv, "call")
            g_sell = bs_greeks(S, safe_float(sell.strike), T, RISK_FREE, div_yield, safe_float(sell.impliedVolatility,iv), "call")
            legs_struct=[
                {"side":+1,"type":"call","strike":safe_float(buy.strike),"exp_dt":exp_dt_utc,"mid":buy_mid,"bid":buy.bid,"ask":buy.ask,"contract":buy.get("contractSymbol")},
                {"side":-1,"type":"call","strike":safe_float(sell.strike),"exp_dt":exp_dt_utc,"mid":sell_mid,"bid":sell.bid,"ask":sell.ask,"contract":sell.get("contractSymbol")}]
            rec = _make_rec(STRAT_BULL_CALL, legs_struct, debit, iv, BE, POP, max_profit, max_risk, _liq2(buy, sell),
                            [g_buy, {k:-v for k,v in g_sell.items()}])
            out.append(rec)

    # Bear Call (credit)
    for i in range(len(cs)-1):
        sell = cs.iloc[i]
        for j in range(i+1, min(len(cs), i+8)):
            buy = cs.iloc[j]
            width = safe_float(buy.strike) - safe_float(sell.strike)
            if width<=0 or width>MAX_WIDTH: continue
            ratio = safe_float(sell.strike)/S
            if not (MNY_BOUNDS[0] <= ratio <= MNY_BOUNDS[1]): continue
            sell_mid = mid_price(sell.bid, sell.ask, sell.get("lastPrice"))
            buy_mid  = mid_price(buy.bid, buy.ask, buy.get("lastPrice"))
            if not (pd.notna(sell_mid) and pd.notna(buy_mid)): continue
            credit = (sell_mid - buy_mid)*100
            if credit<=0 or credit>PREMIUM_CAP: continue
            iv = safe_float(sell.impliedVolatility, np.nan)
            if not pd.notna(iv) or iv<=0: continue
            BE = safe_float(sell.strike) + credit/100.0
            POP = pop_below(S, BE, T, RISK_FREE, div_yield, iv)
            max_loss = width*100 - credit
            g_sell = bs_greeks(S, safe_float(sell.strike), T, RISK_FREE, div_yield, iv, "call")
            g_buy  = bs_greeks(S, safe_float(buy.strike),  T, RISK_FREE, div_yield, safe_float(buy.impliedVolatility,iv), "call")
            legs_struct=[
                {"side":-1,"type":"call","strike":safe_float(sell.strike),"exp_dt":exp_dt_utc,"mid":sell_mid,"bid":sell.bid,"ask":sell.ask,"contract":sell.get("contractSymbol")},
                {"side":+1,"type":"call","strike":safe_float(buy.strike), "exp_dt":exp_dt_utc,"mid":buy_mid,"bid":buy.bid,"ask":buy.ask,"contract":buy.get("contractSymbol")}]
            rec = _make_rec(STRAT_BEAR_CALL, legs_struct, -credit, iv, BE, POP, credit, max_loss, _liq2(buy, sell),
                            [{k:-v for k,v in g_sell.items()}, g_buy])
            out.append(rec)

    # Puts
    ps = puts.sort_values("strike").reset_index(drop=True) if not puts.empty else puts

    # Bull Put (credit)
    for j in range(1, len(ps)):
        sell = ps.iloc[j]; buy = ps.iloc[j-1]
        width = safe_float(sell.strike) - safe_float(buy.strike)
        if width<=0 or width>MAX_WIDTH: continue
        ratio = S/safe_float(sell.strike)
        if not (MNY_BOUNDS[0] <= ratio <= MNY_BOUNDS[1]): continue
        sell_mid = mid_price(sell.bid, sell.ask, sell.get("lastPrice"))
        buy_mid  = mid_price(buy.bid, buy.ask, buy.get("lastPrice"))
        if not (pd.notna(sell_mid) and pd.notna(buy_mid)): continue
        credit = (sell_mid - buy_mid)*100
        if credit<=0 or credit>PREMIUM_CAP: continue
        iv = safe_float(sell.impliedVolatility, np.nan)
        if not pd.notna(iv) or iv<=0: continue
        BE = safe_float(sell.strike) - credit/100.0
        POP = pop_above(S, BE, T, RISK_FREE, div_yield, iv)
        max_loss = width*100 - credit
        g_sell = bs_greeks(S, safe_float(sell.strike), T, RISK_FREE, div_yield, iv, "put")
        g_buy  = bs_greeks(S, safe_float(buy.strike),  T, RISK_FREE, div_yield, safe_float(buy.impliedVolatility,iv), "put")
        legs_struct=[
            {"side":-1,"type":"put","strike":safe_float(sell.strike),"exp_dt":exp_dt_utc,"mid":sell_mid,"bid":sell.bid,"ask":sell.ask,"contract":sell.get("contractSymbol")},
            {"side":+1,"type":"put","strike":safe_float(buy.strike), "exp_dt":exp_dt_utc,"mid":buy_mid,"bid":buy.bid,"ask":buy.ask,"contract":buy.get("contractSymbol")}]
        rec = _make_rec(STRAT_BULL_PUT, legs_struct, -credit, iv, BE, POP, credit, max_loss, _liq2(buy, sell),
                        [{k:-v for k,v in g_sell.items()}, g_buy])
        out.append(rec)

    # Bear Put (debit)
    for j in range(1, len(ps)):
        buy = ps.iloc[j]; sell = ps.iloc[j-1]
        width = safe_float(buy.strike) - safe_float(sell.strike)
        if width<=0 or width>MAX_WIDTH: continue
        ratio = S/safe_float(buy.strike)
        if not (MNY_BOUNDS[0] <= ratio <= MNY_BOUNDS[1]): continue
        buy_mid  = mid_price(buy.bid, buy.ask, buy.get("lastPrice"))
        sell_mid = mid_price(sell.bid, sell.ask, sell.get("lastPrice"))
        if not (pd.notna(buy_mid) and pd.notna(sell_mid)): continue
        debit = (buy_mid - sell_mid)*100
        if debit<=0 or debit>PREMIUM_CAP: continue
        iv = safe_float(buy.impliedVolatility, np.nan)
        if not pd.notna(iv) or iv<=0: continue
        BE = safe_float(buy.strike) - debit/100.0
        POP = pop_below(S, BE, T, RISK_FREE, div_yield, iv)
        max_profit = width*100 - debit; max_risk = debit
        g_buy  = bs_greeks(S, safe_float(buy.strike),  T, RISK_FREE, div_yield, iv, "put")
        g_sell = bs_greeks(S, safe_float(sell.strike), T, RISK_FREE, div_yield, safe_float(sell.impliedVolatility,iv), "put")
        legs_struct=[
            {"side":+1,"type":"put","strike":safe_float(buy.strike), "exp_dt":exp_dt_utc,"mid":buy_mid,"bid":buy.bid,"ask":buy.ask,"contract":buy.get("contractSymbol")},
            {"side":-1,"type":"put","strike":safe_float(sell.strike),"exp_dt":exp_dt_utc,"mid":sell_mid,"bid":sell.bid,"ask":sell.ask,"contract":sell.get("contractSymbol")}]
        rec = _make_rec(STRAT_BEAR_PUT, legs_struct, debit, iv, BE, POP, max_profit, max_risk, _liq2(buy, sell),
                        [g_buy, {k:-v for k,v in g_sell.items()}])
        out.append(rec)

    # Singles cap per symbol
    singles_by_strat = {s:[] for s in [STRAT_LONG_CALL, STRAT_LONG_PUT]}
    singles = [r for r in out if r["strategy"] in singles_by_strat]
    out2 = []
    for r in singles:
        s = r["strategy"]
        if len(singles_by_strat[s]) < PER_STRAT_CAP:
            singles_by_strat[s].append(r); out2.append(r)
    others = [r for r in out if r["strategy"] not in singles_by_strat]
    return out2 + others

# ----------------- Symbol scan -----------------
def scan_symbol(symbol, cfg, regime, spy_hist):
    try:
        tk = yf.Ticker(symbol)
        spot = safe_float((tk.fast_info or {}).get("last_price"))
        if not pd.notna(spot) or spot<=0:
            hist = fetch_hist(tk, days="5d", interval="1d")
            if not hist.empty: spot = safe_float(hist["Close"].iloc[-1])
        if not pd.notna(spot) or spot<=0: return []

        hist90 = fetch_hist(tk, days="180d", interval="1d")
        earn_dt = next_earnings_date(tk)
        div_dt = next_dividend_date(tk)

        exps = list(tk.options or [])
        if not exps: return []
        exps = _filter_exps(exps, cfg["expiry_mode"], cfg["specific_expiries"], cfg["max_dte_days"])

        div_yield = DIV_YIELD_DEFAULT
        try:
            info = tk.get_info()
            dy = safe_float(info.get("dividendYield"))
            if pd.notna(dy) and 0 < dy < 1: div_yield = dy
        except Exception: pass

        all_cands = []
        for exp in exps:
            cached = cache_chain_load(symbol, exp)
            chain = cached if cached else tk.option_chain(exp)
            if not cached: cache_chain_save(symbol, exp, chain)
            exp_dt_utc = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            calls = chain.calls.copy(); puts = chain.puts.copy()
            for df in [calls, puts]:
                if df.empty: continue
                for col in ["bid","ask","lastPrice","impliedVolatility","openInterest","volume","strike"]:
                    if col in df: df[col] = pd.to_numeric(df[col], errors="coerce")
            all_cands += build_candidates_for_exp(symbol, tk, spot, calls, puts, exp_dt_utc, div_yield, hist90, earn_dt, div_dt, cfg, regime)
            time.sleep(REQUEST_SLEEP)
        return all_cands
    except Exception as e:
        log(f"[{symbol}] ERROR: {e}")
        return []

def next_earnings_date(tk: yf.Ticker):
    try:
        df = tk.get_earnings_dates(limit=1)
        if isinstance(df, pd.DataFrame) and not df.empty:
            ts = df.index[0].to_pydatetime()
            return ts.replace(tzinfo=pytz.UTC)
    except Exception: pass
    try:
        cal = tk.calendar
        if isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            ts = pd.to_datetime(cal.loc["Earnings Date"].values[0]).to_pydatetime()
            return ts.replace(tzinfo=pytz.UTC)
    except Exception: pass
    return None

def next_dividend_date(tk: yf.Ticker):
    try:
        divs = tk.dividends
        if isinstance(divs, pd.Series) and not divs.empty:
            return divs.index[-1].to_pydatetime().replace(tzinfo=pytz.UTC)
    except Exception: pass
    return None

def _filter_exps(exps: List[str], mode: str, specific: List[str], max_dte_days: int):
    exps_sorted = sorted(exps)
    if mode == "nearest":   return exps_sorted[:1]
    if mode == "next2":     return exps_sorted[:2]
    if mode == "up_to_days":
        out = []; now_utc = datetime.now(timezone.utc)
        for e in exps_sorted:
            try:
                edt = datetime.strptime(e, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if (edt - now_utc).days <= max_dte_days:
                    out.append(e)
            except Exception: pass
        return out or exps_sorted[:2]
    if mode == "specific" and specific:
        want = set(specific)
        return [e for e in exps_sorted if e in want] or exps_sorted[:2]
    return exps_sorted[:MAX_EXPS_PER_SYMBOL_DEFAULT]

# ----------------- Monte-Carlo refinement -----------------
def payoff_from_legs(S_T, legs_struct, net_prem):
    intrinsic = 0.0
    for leg in legs_struct:
        K = leg["strike"]
        if leg["type"]=="call": leg_val = max(0.0, S_T - K)
        else:                    leg_val = max(0.0, K - S_T)
        intrinsic += leg["side"] * leg_val
    return intrinsic*100.0 - net_prem

def mc_refine_rows(rows: List[Dict], regime_label: str, sims=MC_SIMS):
    if not rows: return rows
    regime_mu = {"bullish": +0.06, "neutral": 0.00, "bearish": -0.06}.get(regime_label, 0.0)
    out = []
    rng = np.random.default_rng(seed=42)
    for r in rows:
        S0 = safe_float(r.get("spot"), np.nan)
        if not np.isfinite(S0) or S0<=0:
            r.update(mc_pop=np.nan, ev=np.nan, cvar=np.nan, ev_norm=np.nan); out.append(r); continue
        legs = r["legs_struct"]; net = safe_float(r["net_premium"], 0.0)
        exp = r["expiry"]
        try:
            T_days = (datetime.strptime(exp, "%Y-%m-%d") - datetime.now()).days
        except Exception:
            T_days = 7
        T_years = max(T_days/365.0, 1e-6)
        iv = safe_float(r.get("iv"), np.nan)/100.0
        hv = safe_float(r.get("hv20"), np.nan)
        if not np.isfinite(iv) or iv<=0:
            iv = hv if np.isfinite(hv) else 0.25
        sigma = float(0.65*iv + 0.35*(hv if np.isfinite(hv) else iv))
        mom = safe_float(r.get("momentum"), 0.0)
        mu_mom = np.clip(mom*5.0, -0.10, 0.10)
        mu = RISK_FREE - DIV_YIELD_DEFAULT + mu_mom + regime_mu
        if T_years <= 0: T_years = 1/365
        z = rng.standard_normal(sims)
        ST = S0 * np.exp((mu - 0.5*sigma*sigma)*T_years + sigma*np.sqrt(T_years)*z)
        pnl = np.array([payoff_from_legs(x, legs, net) for x in ST])
        mc_pop = float(np.mean(pnl > 0))
        ev = float(np.mean(pnl))
        q05 = np.percentile(pnl, 5)
        cvar = float(np.mean(pnl[pnl<=q05])) if np.any(pnl<=q05) else float(np.min(pnl))
        denom = max(50.0, abs(net), np.std(pnl))
        ev_norm = float(ev/denom)
        r.update(mc_pop=mc_pop, ev=ev, cvar=cvar, ev_norm=ev_norm)
        out.append(r)
    return out

# ----------------- Ranking & packaging -----------------
def diversify_and_rank(rows: List[Dict], top_n=TOP_N) -> pd.DataFrame:
    if not rows: return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in ["iv","pop","liquidity","edge_pre","mc_pop","ev_norm","delta","gamma","theta","vega","rho"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")
    df["pop"] = df["pop"].clip(0,1)
    df["liquidity"] = df["liquidity"].clip(0,1)

    mc_pop = df["mc_pop"].fillna(df["pop"])
    evn = df["ev_norm"].fillna(0.0)
    greeks_fit_proxy = (np.tanh(df["gamma"].abs()*50) + np.tanh(df["vega"].abs()/50) + np.tanh(-df["theta"]/50))/3.0
    df["edge_score"] = (0.22*mc_pop + 0.18*evn + 0.15*df["pop"] + 0.12*df["liquidity"]
                        + 0.10*greeks_fit_proxy + 0.10*0.5 + 0.08*0.5 + 0.05*0.5)

    df.sort_values(by=["edge_score","liquidity"], ascending=False, inplace=True)

    picked = []
    by_strat = {s: df[df["strategy"]==s].copy() for s in ALL_STRATS}
    while len(picked) < min(top_n, len(df)):
        advanced = False
        for s in ALL_STRATS:
            if len(picked) >= top_n: break
            if not by_strat[s].empty:
                picked.append(by_strat[s].iloc[0]); by_strat[s] = by_strat[s].iloc[1:]; advanced = True
        if not advanced: break
    return pd.DataFrame(picked) if picked else df.head(top_n)

def pack_under_budget(df: pd.DataFrame, budget: float) -> pd.DataFrame:
    if df.empty: return df
    costs = df["net_premium"].astype(float).values
    costs = np.array([max(0.0, c) for c in costs])
    scores = df["edge_score"].astype(float).values
    n = len(costs); cap = int(round(budget))
    dp = np.zeros((n+1, cap+1)); keep = np.zeros((n+1, cap+1), dtype=bool)
    for i in range(1, n+1):
        c = int(round(costs[i-1])); v = scores[i-1]
        for w in range(cap+1):
            if c<=w and dp[i-1, w-c] + v > dp[i-1, w]:
                dp[i,w] = dp[i-1, w-c] + v; keep[i,w] = True
            else:
                dp[i,w] = dp[i-1, w]
    w = cap; idxs = []
    for i in range(n,0,-1):
        if keep[i,w]:
            idxs.append(i-1); w -= int(round(costs[i-1]))
    idxs = sorted(idxs)
    return df.iloc[idxs] if idxs else df.head(1)

def suggest_contracts(net_premium, budget, risk_frac=0.25):
    max_spend = max(0.0, budget * risk_frac)
    if net_premium <= 0: return 1
    k = int(max_spend // net_premium)
    return int(max(1, k))

# ----------------- LLM (Groq via OpenAI-compatible) -----------------
def _groq_client():
    try:
        from openai import OpenAI
    except Exception:
        return None
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key: return None
    return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)

LLM_MODEL = "openai/gpt-oss-120b"

def llm_explain_pick(row: dict, regime: dict) -> dict:
    key = json.dumps({
        "symbol": row.get("symbol"), "expiry": row.get("expiry"),
        "strategy": row.get("strategy"), "legs": row.get("legs"),
        "spot": row.get("spot"), "iv": row.get("iv"),
        "pop": row.get("pop"), "edge": row.get("edge_score"),
        "mc_pop": row.get("mc_pop"), "ev": row.get("ev"),
        "regime": regime["label"], "regime_score": regime["score"]
    }, sort_keys=True)
    cached = llm_cache_get(key, ttl_min=240)
    if cached: return cached

    cli = _groq_client()
    if cli is None:
        return {"sentiment":"unknown","thesis":"LLM disabled (no GROQ_API_KEY or openai).",
                "risks":"n/a","confidence":0.0,"horizon":"1-3 days"}

    news_lines = []
    try:
        tk = yf.Ticker(row["symbol"])
        if hasattr(tk, "news") and tk.news:
            for n in tk.news[:5]:
                ttl = n.get("title",""); src = n.get("publisher","")
                news_lines.append(f"- {ttl} ({src})")
    except Exception:
        pass

    prompt = f"""
You are an options desk assistant. Analyze this candidate and return strict JSON.
Market regime: {regime}
Candidate:
- Symbol: {row.get('symbol')}
- Spot: {row.get('spot')}
- Strategy: {row.get('strategy')}
- Expiry: {row.get('expiry')}
- Legs:
{row.get('legs')}
- IV%: {row.get('iv')}
- POP(analytical): {row.get('pop')}
- POP(MC): {row.get('mc_pop')}
- EV(MC): {row.get('ev')}
- Liquidity: {row.get('liquidity')}
- Greeks: Δ={row.get('delta'):.4f}, Γ={row.get('gamma'):.6f}, Θ={row.get('theta'):.4f}, ν={row.get('vega'):.4f}, ρ={row.get('rho'):.4f}
Recent headlines:
{os.linesep.join(news_lines) if news_lines else '(no recent headlines)'}

Return JSON:
{{
  "sentiment": "bullish|bearish|neutral",
  "thesis": "bulleted, concise",
  "risks": "bulleted, concise",
  "confidence": 0.0-1.0,
  "horizon": "intraday|1-2 days|3-5 days"
}}
STRICT JSON ONLY.
""".strip()

    try:
        rsp = cli.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role":"user","content": prompt}],
            temperature=0.1,
            response_format={"type":"json_object"}
        )
        txt = rsp.choices[0].message.content
        data = json.loads(txt)
    except Exception as e:
        data = {"sentiment":"neutral","thesis":f"LLM error: {e}",
                "risks":"n/a","confidence":0.4,"horizon":"1-2 days"}

    llm_cache_put(key, data)
    return data

def enrich_with_llm(df: pd.DataFrame, regime: dict, top_k=12) -> pd.DataFrame:
    if df.empty: return df
    k = min(top_k, len(df))
    rows = []
    for i in range(len(df)):
        r = df.iloc[i].to_dict()
        if i < k:
            info = llm_explain_pick(r, regime)
            r.update({
                "llm_sentiment": info.get("sentiment"),
                "llm_thesis": info.get("thesis"),
                "llm_risks": info.get("risks"),
                "llm_confidence": info.get("confidence"),
                "llm_horizon": info.get("horizon"),
            })
        else:
            r.update({"llm_sentiment":None,"llm_thesis":None,"llm_risks":None,"llm_confidence":None,"llm_horizon":None})
        rows.append(r)
    return pd.DataFrame(rows)

# ----------------- REAL-TIME QUOTES LAYER -----------------
class QuoteProviderBase:
    def start(self, underlyings: List[str], contracts: List[str]): ...
    def get_underlying(self, sym: str) -> Optional[float]: ...
    def get_option_quote(self, contract: str) -> Optional[dict]: ...
    def stop(self): ...

def _occ_to_polygon(contract_symbol: str) -> Optional[str]:
    # yfinance already uses OCC like AAPL241018C00175000
    if not contract_symbol: return None
    return f"O:{contract_symbol}"

class YFPollingQuoteProvider(QuoteProviderBase):
    """
    Fallback provider (no key). Polls:
      - Underlying via fast_info last_price every few seconds
      - Option legs via chain snapshot for the exact expiry/symbol groups
    """
    def __init__(self, poll_sec=5):
        self.poll_sec = max(3, int(poll_sec))
        self._u_set = set()
        self._c_info = {}  # contract -> (symbol, expiry)
        self._u_prices = {}
        self._opt_quotes = {}
        self._stop = False
        self._th = None
        self._lock = threading.Lock()

    def start(self, underlyings: List[str], contracts: List[Tuple[str,str,str]]):
        # contracts: list of dicts with keys: contract, symbol, expiry
        self._u_set = set(underlyings or [])
        self._c_info = {}
        for c in contracts or []:
            if isinstance(c, dict):
                self._c_info[c["contract"]] = (c["symbol"], c["expiry"])
            else:
                # (contract, symbol, expiry) tuple
                self._c_info[c[0]] = (c[1], c[2])
        self._stop = False
        self._th = threading.Thread(target=self._loop, daemon=True); self._th.start()

    def _loop(self):
        while not self._stop:
            try:
                # Underlyings
                for sym in list(self._u_set):
                    try:
                        tk = yf.Ticker(sym)
                        px = safe_float((tk.fast_info or {}).get("last_price"))
                        if not pd.notna(px):
                            h = tk.history(period="1d", interval="1m")
                            if not h.empty: px = safe_float(h["Close"].iloc[-1])
                        if pd.notna(px):
                            with self._lock:
                                self._u_prices[sym] = float(px)
                    except Exception:
                        pass
                    time.sleep(0.02)
                # Group option contracts by (symbol, expiry)
                groups: Dict[Tuple[str,str], List[str]] = {}
                for occ, (sym, exp) in self._c_info.items():
                    groups.setdefault((sym, exp), []).append(occ)
                # Refresh each group snapshot and pull quotes for watched contracts
                for (sym, exp), occs in groups.items():
                    try:
                        tk = yf.Ticker(sym)
                        chain = tk.option_chain(exp)
                        cc = chain.calls; pp = chain.puts
                        # index by contract
                        cc = cc.set_index("contractSymbol") if not cc.empty else cc
                        pp = pp.set_index("contractSymbol") if not pp.empty else pp
                        for occ in occs:
                            row = None
                            if not cc.empty and occ in cc.index: row = cc.loc[occ]
                            elif not pp.empty and occ in pp.index: row = pp.loc[occ]
                            if row is not None:
                                bid = safe_float(row.get("bid")); ask = safe_float(row.get("ask"))
                                last= safe_float(row.get("lastPrice"))
                                ts = time.time()
                                with self._lock:
                                    self._opt_quotes[occ] = {"bid":bid,"ask":ask,"last":last,"ts":ts}
                    except Exception:
                        pass
                    time.sleep(0.05)
            except Exception:
                pass
            time.sleep(self.poll_sec)

    def get_underlying(self, sym: str) -> Optional[float]:
        with self._lock:
            return self._u_prices.get(sym)

    def get_option_quote(self, contract: str) -> Optional[dict]:
        with self._lock:
            return self._opt_quotes.get(contract)

    def stop(self):
        self._stop = True
        if self._th: 
            try: self._th.join(timeout=1.0)
            except Exception: pass

class PolygonWSQuoteProvider(QuoteProviderBase):
    """
    Polygon unified sockets for stocks & options:
    - Stocks WS:   wss://socket.polygon.io/stocks  (subscribe Q.AAPL for quotes)
    - Options WS:  wss://socket.polygon.io/options (subscribe Q.O:<OCC>)

    Requires:
      export POLYGON_API_KEY=...
    """
    def __init__(self):
        self.key = os.environ.get("POLYGON_API_KEY")
        if not self.key:
            raise RuntimeError("POLYGON_API_KEY not set")
        import websocket  # websocket-client
        self.ws_mod = websocket
        self._u_prices = {}
        self._opt_quotes = {}
        self._lock = threading.Lock()
        self._stop = False
        self._th_u = None
        self._th_o = None
        self._underlyings = set()
        self._contracts = set()

    def _ws_loop(self, url, auth_msg, sub_msg_fn):
        ws = None
        while not self._stop:
            try:
                ws = self.ws_mod.WebSocketApp(
                    url,
                    on_open=lambda w: w.send(auth_msg),
                    on_message=lambda w, m: self._on_msg(m),
                    on_error=lambda w, e: None,
                    on_close=lambda w, c, r: None,
                )
                def _open_and_sub():
                    ws.send(auth_msg)
                    subs = sub_msg_fn()
                    if isinstance(subs, list):
                        for s in subs: ws.send(s); time.sleep(0.01)
                    else:
                        ws.send(subs)
                ws.on_open = lambda w: _open_and_sub()
                ws.run_forever(ping_interval=15, ping_timeout=5)
            except Exception:
                pass
            time.sleep(1.0)

    def _on_msg(self, msg: str):
        try:
            data = json.loads(msg)
            if isinstance(data, dict):
                data = [data]
            for ev in data:
                evt = ev.get("ev") or ev.get("event") or ev.get("T")  # compat
                # Quote event for stocks/options (Polygon sends 'Q' for quotes)
                if ev.get("ev") == "Q":
                    sym = ev.get("sym")
                    bid = safe_float(ev.get("bid")); ask = safe_float(ev.get("ask"))
                    last = safe_float(ev.get("bp"))  # not always present; ignore
                    ts = time.time()
                    if sym and sym.startswith("O:"):
                        # Option
                        with self._lock:
                            self._opt_quotes[sym[2:]] = {"bid":bid, "ask":ask, "last":last, "ts":ts}
                    else:
                        # Underlying
                        if pd.notna(bid) and pd.notna(ask) and bid>0 and ask>0:
                            mid = (bid+ask)/2.0
                        else:
                            mid = safe_float(ev.get("ap"))  # fallback
                        if pd.notna(mid):
                            with self._lock:
                                self._u_prices[sym] = float(mid)
                # Some feeds send aggregate or trade; ignore for now
        except Exception:
            pass

    def start(self, underlyings: List[str], contracts: List[Dict]):
        self._underlyings = set(underlyings or [])
        self._contracts = set()
        for c in contracts or []:
            occ = c["contract"] if isinstance(c, dict) else c[0]
            pg = _occ_to_polygon(occ)
            if pg: self._contracts.add(pg)
        stocks_url = "wss://socket.polygon.io/stocks"
        options_url = "wss://socket.polygon.io/options"
        auth = json.dumps({"action":"auth","params":self.key})
        def subs_u():
            # subscribe to quotes for each underlying
            if not self._underlyings: return json.dumps({"action":"subscribe","params":"Q.SPY"})
            params = ",".join([f"Q.{s}" for s in self._underlyings])
            return json.dumps({"action":"subscribe","params":params})
        def subs_o():
            if not self._contracts: return json.dumps({"action":"subscribe","params":"Q.O:AAPL241018C00175000"})
            params = ",".join([f"Q.{s}" for s in sorted(self._contracts)])
            return json.dumps({"action":"subscribe","params":params})
        self._stop = False
        self._th_u = threading.Thread(target=self._ws_loop, args=(stocks_url, auth, subs_u), daemon=True)
        self._th_o = threading.Thread(target=self._ws_loop, args=(options_url, auth, subs_o), daemon=True)
        self._th_u.start(); self._th_o.start()

    def get_underlying(self, sym: str) -> Optional[float]:
        with self._lock:
            return self._u_prices.get(sym)

    def get_option_quote(self, contract: str) -> Optional[dict]:
        # contract is OCC (no prefix)
        with self._lock:
            return self._opt_quotes.get(contract)

    def stop(self):
        self._stop = True
        for th in [self._th_u, self._th_o]:
            if th:
                try: th.join(timeout=1.0)
                except Exception: pass

class QuoteHub:
    def __init__(self, backend: str, poll_sec=5):
        self.backend_name = backend
        self.provider: Optional[QuoteProviderBase] = None
        self.poll_sec = poll_sec

    def start(self, df_top: pd.DataFrame):
        underlyings = sorted(set(df_top["symbol"].tolist()))
        contracts = []
        for _, row in df_top.iterrows():
            legs = row.get("legs_struct", [])
            for leg in legs:
                occ = leg.get("contract")
                exp = leg.get("exp_dt")
                if occ and exp:
                    contracts.append({"contract": occ, "symbol": row["symbol"], "expiry": exp.astimezone(timezone.utc).strftime("%Y-%m-%d")})
        if self.backend_name == "polygon":
            try:
                self.provider = PolygonWSQuoteProvider()
            except Exception as e:
                log(f"Polygon init failed: {e}. Falling back to yfinance polling.")
                self.provider = YFPollingQuoteProvider(self.poll_sec)
        else:
            self.provider = YFPollingQuoteProvider(self.poll_sec)
        self.provider.start(underlyings, contracts)

    def get_underlying(self, sym: str) -> Optional[float]:
        if not self.provider: return None
        return self.provider.get_underlying(sym)

    def get_option_quote(self, contract: str) -> Optional[dict]:
        if not self.provider: return None
        return self.provider.get_option_quote(contract)

    def stop(self):
        if self.provider:
            self.provider.stop()

# ----------------- Universe scan -----------------
def scan_universe(limit=None, budget=100.0, horizon_days=2, expiry_mode="next2",
                  specific_expiries=None, max_dte_days=14, guard_events=True,
                  restrict_underlying_by_budget=False, workers=THREAD_WORKERS,
                  mc_sims=MC_SIMS, mc_top=MC_TOP):
    cfg = dict(
        horizon_days=horizon_days, budget=budget, expiry_mode=expiry_mode,
        specific_expiries=specific_expiries or [], max_dte_days=max_dte_days,
        guard_events=guard_events, restrict_underlying_by_budget=restrict_underlying_by_budget
    )
    syms = fetch_universe(limit=limit)
    log(f"Universe size: {len(syms)}")

    regime = market_regime_advanced(syms)
    log(f"Regime: {regime['label']} (score {regime['score']:+.2f}, breadth {regime['details'].get('breadth',np.nan):.2%})")

    spy = yf.Ticker("SPY"); spy_hist = fetch_hist(spy, days="180d")

    all_rows = []
    with cf.ThreadPoolExecutor(max_workers=int(max(1, workers))) as ex:
        futs = [ex.submit(scan_symbol, sym, cfg, regime, spy_hist) for sym in syms]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                rows = fut.result()
                all_rows += rows
            except Exception as e:
                log(f"[worker] {e}")
            if i % 10 == 0: time.sleep(0.05)

    if not all_rows: return pd.DataFrame(), pd.DataFrame(), regime

    pre_df = pd.DataFrame(all_rows)
    pre_df["edge_pre"] = pd.to_numeric(pre_df["edge_pre"], errors="coerce").fillna(0.0)
    pre_df.sort_values("edge_pre", ascending=False, inplace=True)
    refine_set = pre_df.head(mc_top).to_dict(orient="records")
    refined = mc_refine_rows(refine_set, regime_label=regime["label"], sims=mc_sims)
    refined_df = pd.DataFrame(refined)
    pre_df = pre_df.merge(refined_df[["symbol","expiry","strategy","legs","mc_pop","ev","cvar","ev_norm"]],
                          on=["symbol","expiry","strategy","legs"], how="left")

    df = diversify_and_rank(pre_df.to_dict(orient="records"), top_n=TOP_N)
    pack = pack_under_budget(df, budget)
    df["contracts"] = df["net_premium"].apply(lambda c: suggest_contracts(c, budget))
    return df, pack, regime

# ----------------- Payoff curve -----------------
def payoff_points(candidate, n=180):
    legs = candidate.get("legs_struct")
    S = safe_float(candidate.get("spot"), 0.0)
    if not legs or S<=0:
        xs = np.linspace(1, 2, n)
        return xs, np.zeros_like(xs)
    xs = np.linspace(max(0.05, 0.5*S), 1.6*S, n)
    net = safe_float(candidate.get("net_premium"), 0.0)
    pnl = np.array([payoff_from_legs(x, legs, net) for x in xs])
    return xs, pnl

# ----------------- Calibration log -----------------
LOG_CSV = Path("picks_log.csv")

def append_log(df: pd.DataFrame):
    if df.empty: return
    log_df = df.copy()
    log_df["run_ts"] = datetime.utcnow().isoformat()
    cols_keep = ["run_ts","symbol","spot","strategy","expiry","legs","net_premium","pop","mc_pop","ev","edge_score","contracts"]
    log_df = log_df[[c for c in cols_keep if c in log_df.columns]]
    if LOG_CSV.exists():
        base = pd.read_csv(LOG_CSV)
        out = pd.concat([base, log_df], ignore_index=True)
    else:
        out = log_df
    out.to_csv(LOG_CSV, index=False)

def evaluate_log():
    if not LOG_CSV.exists(): return pd.DataFrame(), {}
    df = pd.read_csv(LOG_CSV)
    if df.empty: return df, {}
    res = []
    for _, row in df.iterrows():
        try:
            exp = datetime.strptime(str(row["expiry"]), "%Y-%m-%d").date()
            if datetime.utcnow().date() < exp:
                continue
            sym = str(row["symbol"])
            tk = yf.Ticker(sym)
            h = tk.history(start=str(exp), end=str(exp+timedelta(days=2)), interval="1d")
            if h.empty: continue
            ST = float(h["Close"].iloc[0])
            legs = []
            for line in str(row["legs"]).splitlines():
                m = re.search(r'^(BUY|SELL)\s+([A-Z0-9.\-]+)\s+(Call|Put)\s+expiring\s+(\d{4}-\d{2}-\d{2})\s+strike\s+([0-9]+(?:\.[0-9]+)?)', line, re.I)
                if m:
                    side = +1 if m.group(1).upper()=="BUY" else -1
                    typ  = m.group(3).lower()
                    K    = float(m.group(5)); legs.append((side, typ, K))
            pnl = 0.0
            for side, typ, K in legs:
                intrinsic = max(0.0, ST - K) if typ=="call" else max(0.0, K - ST)
                pnl += side * intrinsic*100.0
            pnl -= float(row["net_premium"])
            win = 1.0 if pnl>0 else 0.0
            res.append(dict(symbol=sym, expiry=str(exp), pnl=pnl, win=win, pop=row.get("mc_pop", row.get("pop", np.nan))))
        except Exception:
            pass
    if not res: return df, {}
    ev = pd.DataFrame(res)
    ev["pop"] = pd.to_numeric(ev["pop"], errors="coerce").clip(0,1)
    brier = float(np.mean((ev["win"] - ev["pop"].fillna(ev["win"].mean()))**2))
    bias = float(ev["win"].mean() - ev["pop"].mean())
    stats = {"brier": brier, "bias": bias, "n_eval": int(len(ev))}
    return df, stats

# ----------------- CLI print -----------------
def print_table(df: pd.DataFrame, title="Top ideas"):
    if df.empty:
        print("\n(empty)\n"); return
    cols = ["symbol","spot","strategy","expiry","legs","net_premium","max_profit","max_risk",
            "breakeven","delta","gamma","theta","vega","rho","iv","pop","mc_pop","ev","edge_score","liquidity","contracts"]
    for c in cols:
        if c in df: df[c] = pd.to_numeric(df[c], errors="ignore")
    print(f"\n{title}\n")
    print(tabulate(df[cols], headers="keys", tablefmt="fancy_grid", floatfmt=".4f", showindex=False))

# ----------------- Streamlit GUI -----------------
def run_streamlit():
    import streamlit as st
    import matplotlib.pyplot as plt
    try:
        from streamlit_autorefresh import st_autorefresh
    except Exception:
        # Fallback: no-op if the add-on isn't installed
        def st_autorefresh(*args, **kwargs):
            return None

    st.set_page_config(page_title="HF Options Scanner (Real-Time)", layout="wide")
    st.title(f"HF Options Scanner v{APP_VERSION}")
    
    # Initialize persistent state
    st.session_state.setdefault("scan_df", None)
    st.session_state.setdefault("pack_df", None)
    st.session_state.setdefault("regime", None)
    st.session_state.setdefault("quote_hub", None)
    st.session_state.setdefault("hub_key", None)   # to know when to rebuild hub

    with st.sidebar:
        st.write("**Scan Settings**")
        budget = st.number_input("Total budget ($)", min_value=25, max_value=20000, value=100, step=25)
        horizon_days = st.slider("Horizon (days)", min_value=1, max_value=10, value=2)
        limit = st.number_input("Ticker limit (debug)", min_value=0, max_value=800, value=160, step=20,
                                help="Set 0 for full universe (can take time).")
        expiry_mode = st.selectbox("Expiry scope", ["nearest","next2","up_to_days","specific"], index=2)
        max_dte_days = st.slider("Max DTE (days) (when 'up_to_days')", 1, 45, 14)
        specific_text = st.text_input("Specific expiries (YYYY-MM-DD, comma sep)", "")
        guard_events = st.checkbox("Avoid earnings/div window (±1 day)", value=True)
        restrict_price = st.checkbox("Restrict underlyings by price (small budgets)", value=False)
        workers = st.slider("Parallel workers", 1, 16, THREAD_WORKERS)

        st.write("**Monte-Carlo**")
        mc_sims = st.slider("MC sims per idea", 400, 3000, MC_SIMS, step=200)
        mc_top = st.slider("MC refine top-N pre-ideas", 50, 400, MC_TOP, step=10)

        st.write("**Live Quotes**")
        quote_backend = st.selectbox("Backend", ["yfinance-polling","polygon"], index=0,
                                     help="Polygon requires POLYGON_API_KEY. yfinance uses frequent polls for watched legs.")
        live_mode = st.checkbox("Live mode (auto-refresh details)", value=True)
        refresh_sec = st.slider("UI refresh (seconds)", 2, 15, 5)

        use_llm = st.checkbox("Groq JSON explanations (top 12)", value=True)
        st.caption("Chains cached 10 min; spots live; options quotes via WS or polling.")
        run_btn = st.button("Run Scan", type="primary")
        
        if st.button("Clear results"):
            if st.session_state.quote_hub:
                try: st.session_state.quote_hub.stop()
                except Exception: pass
            for k in ["scan_df","pack_df","regime","hub_key","quote_hub"]:
                st.session_state[k] = None
            st.rerun()

    if run_btn:
        specific_list = [x.strip() for x in specific_text.split(",") if x.strip()]
        with st.spinner("Scanning…"):
            df, pack, regime = scan_universe(
                limit=int(limit) if limit>0 else None, budget=float(budget),
                horizon_days=int(horizon_days), expiry_mode=expiry_mode,
                specific_expiries=specific_list, max_dte_days=int(max_dte_days),
                guard_events=bool(guard_events),
                restrict_underlying_by_budget=bool(restrict_price),
                workers=int(workers), mc_sims=int(mc_sims), mc_top=int(mc_top)
            )
        if use_llm and not df.empty:
            with st.spinner("Groq explanations…"):
                df = enrich_with_llm(df, regime, top_k=12)
                pack = df[df.index.isin(pack.index)] if not pack.empty else pack

        # persist results for future reruns
        st.session_state.scan_df = df
        st.session_state.pack_df = pack
        st.session_state.regime = regime
    else:
        # reuse previous results on rerun / autorefresh
        df = st.session_state.scan_df
        pack = st.session_state.pack_df
        regime = st.session_state.regime

    if df is None:
        st.info("Click **Run Scan** to generate ideas.")
        return

    st.success(f"Done. Rows: {len(df)} | Budget pack: {len(pack)} | Regime: {regime['label']} (score {regime['score']:+.2f})")

    with st.expander("Macro regime details"):
        st.json(regime)

    if df.empty:
        st.warning("No candidates matched.")
        return

    # ----- Live quotes hub (persist) -----
    symbols_key = tuple(sorted(set(df["symbol"].tolist())))
    hub_key = ("polygon" if quote_backend=="polygon" else "yfinance", symbols_key, int(refresh_sec))

    if st.session_state.hub_key != hub_key:
        # tear down the old one (if any)
        if st.session_state.quote_hub:
            try: st.session_state.quote_hub.stop()
            except Exception: pass

        hub = QuoteHub("polygon" if quote_backend=="polygon" else "yfinance", poll_sec=refresh_sec)
        hub.start(df)
        st.session_state.quote_hub = hub
        st.session_state.hub_key = hub_key

    hub = st.session_state.quote_hub

    st.subheader("Top (diversified) ideas")
    view_df = df.copy()
    
    # Convert problematic/textual columns to strings for Arrow/Streamlit
    for col in ["llm_thesis", "llm_risks", "legs", "max_profit", "max_risk"]:
        if col in view_df.columns:
            view_df[col] = view_df[col].apply(_to_text).astype("string")
    
    # Avoid sending big nested objects; you still keep them in `df` for live repricing
    view_df = view_df.drop(columns=["legs_struct"], errors="ignore")
    
    st.dataframe(view_df.reset_index(drop=True))

    if not pack.empty:
        st.subheader(f"Budget Pack (<= ${budget})")
        tmp = pack.copy()
        tmp["contracts_suggested"] = tmp["net_premium"].apply(lambda c: suggest_contracts(c, budget))
        
        tmp_view = tmp.copy()
        for col in ["llm_thesis", "llm_risks", "legs", "max_profit", "max_risk"]:
            if col in tmp_view.columns:
                tmp_view[col] = tmp_view[col].apply(_to_text).astype("string")
        tmp_view = tmp_view.drop(columns=["legs_struct"], errors="ignore")
        
        st.dataframe(tmp_view.reset_index(drop=True))

    csv = view_df.to_csv(index=False).encode()
    st.download_button("Download CSV", csv, file_name=f"scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv")
    append_log(df)

    # ---------- Live Details ----------
    st.subheader("Idea Details (Live)")
    idx = st.number_input("Row index", min_value=0, max_value=max(0, len(df)-1), value=0, step=1)
    row = df.iloc[int(idx)].to_dict()

    # Live reprice function
    def reprice_live(row, hub: QuoteHub):
        legs = row.get("legs_struct", [])
        new_legs = []
        debit = 0.0
        live_rows = []
        for leg in legs:
            occ = leg.get("contract")
            q = hub.get_option_quote(occ) if occ else None
            bid = safe_float(q.get("bid")) if q else safe_float(leg.get("bid"))
            ask = safe_float(q.get("ask")) if q else safe_float(leg.get("ask"))
            last = safe_float(q.get("last")) if q else safe_float(leg.get("mid"))
            mid = mid_price(bid, ask, last)
            new = dict(leg)
            new.update({"bid":bid,"ask":ask,"mid":mid})
            new_legs.append(new)
            # debit (+ for buys, - for sells), *100
            if pd.notna(mid):
                debit += leg["side"] * mid * 100.0
            live_rows.append({
                "contract": occ, "side": "BUY" if leg["side"]>0 else "SELL",
                "type": leg["type"], "strike": leg["strike"],
                "bid": bid, "ask": ask, "mid": mid
            })
        live_net = round(debit,2)
        # recompute BE (approx) for simple verticals/singles
        BE = row.get("breakeven")
        try:
            if len(new_legs)==1:
                typ = new_legs[0]["type"]; K = new_legs[0]["strike"]; m = new_legs[0]["mid"]
                if typ=="call": BE = round(K + m, 2)
                else: BE = round(K - m, 2)
            elif len(new_legs)==2 and all(l["type"]==new_legs[0]["type"] for l in new_legs):
                # vertical approx: long lower call debit => K_long + debit/100
                typ = new_legs[0]["type"]
                longs = [l for l in new_legs if l["side"]>0]
                if len(longs)==1:
                    K_long = longs[0]["strike"]
                    if typ=="call": BE = round(K_long + live_net/100.0, 2)
                    else: BE = round(K_long - live_net/100.0, 2)
        except Exception:
            pass
        return new_legs, live_net, BE, pd.DataFrame(live_rows)

    if live_mode:
        st.caption("Live mode on. The details block auto-refreshes using the selected backend.")
        st_autorefresh(interval=int(refresh_sec) * 1000, key="live-refresh")

    new_legs, live_net, live_BE, live_tbl = reprice_live(row, hub)
    row["legs_struct"] = new_legs
    row["net_premium"] = live_net
    row["breakeven"] = live_BE

    st.code("\n".join([leg_line(l["side"], row["symbol"], l["type"], l["exp_dt"], l["strike"], l["mid"], l["bid"], l["ask"]) for l in new_legs]) or "(no legs)")
    st.dataframe(live_tbl)

    # Underlying live print
    u_px = hub.get_underlying(row["symbol"])
    if pd.notna(u_px):
        st.info(f"Live {row['symbol']} ~ {u_px:.2f}")

    # Underlying chart
    try:
        tk = yf.Ticker(row["symbol"])
        h = fetch_hist(tk, days="180d", interval="1d")
        if not h.empty:
            fig1, ax1 = plt.subplots()
            ax1.plot(h.index, h["Close"])
            ax1.set_title(f"{row['symbol']} Close (180d)")
            ax1.set_xlabel("Date"); ax1.set_ylabel("Price")
            st.pyplot(fig1)
    except Exception:
        pass

    # Payoff chart with live net
    xs, py = payoff_points(row)
    fig2, ax2 = plt.subplots()
    ax2.plot(xs, py); ax2.axhline(0, linestyle="--")
    ax2.set_title(f"Payoff at Expiry — {row['strategy']} (live priced)")
    ax2.set_xlabel("Underlying at Expiry"); ax2.set_ylabel("PnL per contract ($)")
    st.pyplot(fig2)

    cols = st.columns(3)
    with cols[0]:
            st.markdown("**Greeks (sum)**")
            st.write({k: round(safe_float(row.get(k), np.nan), 6) for k in ["delta","gamma","theta","vega","rho"]})
    with cols[1]:
        st.markdown("**MC metrics**")
        st.write({"MC_POP": round(safe_float(row.get("mc_pop"), np.nan), 4),
                    "EV": round(safe_float(row.get("ev"), np.nan), 2),
                    "CVaR(5%)": round(safe_float(row.get("cvar"), np.nan), 2)})
    with cols[2]:
        st.markdown("**Symbol signals**")
        st.write({"beta": round(safe_float(row.get("beta"), np.nan), 3),
                    "momentum": round(safe_float(row.get("momentum"), np.nan), 4),
                    "gap20": round(safe_float(row.get("gap20"), np.nan), 4),
                    "hv20": round(safe_float(row.get("hv20"), np.nan), 3),
                    "skew_proxy": round(safe_float(row.get("skew_proxy"), np.nan), 4)})

    if row.get("llm_thesis"):
        st.markdown("**Groq explanation**")
        st.json({
            "sentiment": row.get("llm_sentiment"),
            "confidence": row.get("llm_confidence"),
            "horizon": row.get("llm_horizon"),
            "thesis": row.get("llm_thesis"),
            "risks": row.get("llm_risks"),
        })

    st.caption("Tip: Change ‘Row index’ or refresh interval to see different legs repriced live.")

# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-once", action="store_true", help="Run a single scan now.")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of tickers (speed).")
    ap.add_argument("--budget", type=float, default=100.0, help="Total budget for packaging.")
    ap.add_argument("--horizon-days", type=int, default=2, help="Horizon in days for EM/POP.")
    ap.add_argument("--expiry-mode", type=str, default="up_to_days", choices=["nearest","next2","up_to_days","specific"])
    ap.add_argument("--max-dte", type=int, default=14, help="Max DTE days when expiry-mode=up_to_days.")
    ap.add_argument("--specific", type=str, default="", help="Comma list of YYYY-MM-DD expiries when expiry-mode=specific.")
    ap.add_argument("--no-guard-events", action="store_true", help="Disable earnings/div guard.")
    ap.add_argument("--restrict-underlying-by-budget", action="store_true", help="Skip very high priced underlyings for small budgets.")
    ap.add_argument("--workers", type=int, default=THREAD_WORKERS, help="Parallel workers.")
    ap.add_argument("--mc-sims", type=int, default=MC_SIMS)
    ap.add_argument("--mc-top", type=int, default=MC_TOP)
    ap.add_argument("--no-llm", action="store_true", help="Skip Groq explanations.")
    ap.add_argument("--quote-backend", type=str, default="yfinance-polling", choices=["yfinance-polling","polygon"],
                    help="CLI-only: affects live repricing in detail (Streamlit has its own selector).")
    ap.add_argument("--refresh-sec", type=int, default=5, help="Polling seconds for yfinance fallback.")
    args = ap.parse_args()

    log(f"Starting scan v{APP_VERSION} at {now_et().strftime('%Y-%m-%d %H:%M %Z')}")
    if args.run_once:
        df, pack, regime = scan_universe(
            limit=args.limit, budget=args.budget, horizon_days=args.horizon_days,
            expiry_mode=args.expiry_mode, specific_expiries=[x.strip() for x in args.specific.split(",") if x.strip()],
            max_dte_days=args.max_dte, guard_events=not args.no_guard_events,
            restrict_underlying_by_budget=bool(args.restrict_underlying_by_budget),
            workers=int(args.workers), mc_sims=int(args.mc_sims), mc_top=int(args.mc_top)
        )
        if df.empty:
            log("No candidates matched filters.")
            print("\n(empty)\n")
            return
        if not args.no_llm:
            df = enrich_with_llm(df, regime, top_k=12)
            pack = df[df.index.isin(pack.index)] if not pack.empty else pack
        print_table(df, title="Top (diversified) ideas")
        if not pack.empty:
            print_table(pack, title=f"Budget pack (<= ${args.budget:.0f})")
        out = f"scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        df.to_csv(out, index=False); log(f"Saved: {out}")
        append_log(df)

        # CLI quick live repricing preview (if desired)
        if args.quote_backend:
            hub = QuoteHub("polygon" if args.quote_backend=="polygon" else "yfinance", poll_sec=args.refresh_sec)
            hub.start(df.head(10))
            time.sleep(args.refresh_sec)
            # show one row repriced
            row = df.iloc[0].to_dict()
            legs = row.get("legs_struct", [])
            vals = []
            for leg in legs:
                q = hub.get_option_quote(leg.get("contract"))
                vals.append((leg.get("contract"), q))
            print("Live quotes (sample):", vals)
            hub.stop()
    else:
        log("Tip: for GUI, run: streamlit run morning_options_scanner.py")
        df, pack, regime = scan_universe(limit=100, budget=100.0, horizon_days=2)
        df = enrich_with_llm(df, regime, top_k=6)
        print_table(df, "Sample Top ideas (limit=100)")
        out = f"scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        df.to_csv(out, index=False); log(f"Saved: {out}")
        append_log(df)

def _running_in_streamlit() -> bool:
    try:
        import streamlit as st
        # Newer Streamlit (1.30+)
        if hasattr(st, "runtime") and callable(getattr(st.runtime, "exists", None)):
            return bool(st.runtime.exists())
        # Older Streamlit
        return bool(getattr(st, "_is_running_with_streamlit", False))
    except Exception:
        return False

if __name__ == "__main__":
    if _running_in_streamlit():
        run_streamlit()
    else:
        main()