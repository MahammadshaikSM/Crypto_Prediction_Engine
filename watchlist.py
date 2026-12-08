"""The stock watchlist: US-listed names that are also traded as USDT perpetuals on crypto exchanges.

SK hynix trades on exchanges as both SKHY and SKHYNIX; both follow the same company, tracked once as SKHY.
The weekly-call rule lives here so the backtest (backtest/watchlist_backtest.py) and the live tracker
(watchlist_tracker.py) score names the same way.
"""
import numpy as np
import pandas as pd

TICKERS = [
    "SNDK", "GOOGL", "MU", "INTC", "PLTR", "NVDA", "NFLX", "MRVL", "SKHY", "HOOD", "CBRS", "AMZN",
    "TSM", "QCOM", "IBM", "DELL", "MSTR", "MSFT", "SPCX", "AMD", "TSLA", "META", "DRAM",
]
BENCHMARKS = ["SPY", "QQQ"]
# ETFs: shown on the watchlist page with daily stats only. They never enter the weekly stock call.
# (ticker, fund, leverage: 1 = plain fund, 2 = 2x daily, -2 = -2x daily..., expense ratio or None, what it holds)
ETF_GROUPS = [
    ("Anthropic ecosystem and pre-IPO holders", [
        ("ANTW", "Harbor Anthropic AI Lab Ecosystem ETF", 1, .0059, "Public companies tied to Anthropic; holds no Anthropic shares"),
        ("LAZR", "Tema Photonics & Optical ETF", 1, .0075, "~15% Anthropic (pre-IPO, via SPV), the largest weight of any US ETF; rest photonics"),
        ("CNEQ", "Alger Concentrated Equity ETF", 1, None, "Anthropic 5.28% (reported)"),
        ("AGIX", "KraneShares Public-Private AI & Technology ETF", 1, None, "Anthropic 2.82% (Jul 31, 2026), held since Feb 2025"),
        ("ALAI", "Alger AI Enablers & Adopters ETF", 1, None, "Holds Anthropic (reported 1.28%-5.28%)"),
        ("ATFV", "Alger 35 ETF", 1, None, "Holds Anthropic (reported 1.28%-5.28%)"),
        ("VOLT", "Tema Electrification ETF", 1, None, "Holds Anthropic (reported 1.28%-5.28%)"),
        ("BAI", "iShares A.I. Innovation and Tech Active ETF", 1, None, "Anthropic 1.28% (reported)"),
    ]),
    ("MANGOS: Anthropic through swaps", [
        ("FRUT", "Yorkville America MANGOS Plus Index ETF", 1, .005, "Meta, Anthropic, NVIDIA, Alphabet, OpenAI, SpaceX; Anthropic via swaps"),
        ("MNGZ", "Yorkville 2X Long MANGOS Plus Daily Target ETF", 2, .009, "2x the daily move of FRUT"),
        ("MNGB", "Yorkville 2X Inverse MANGOS Plus Daily Target ETF", -2, None, "-2x the daily move of FRUT (bets against it)"),
        ("MN", "Corgi MANGOS ETF", 1, None, "MANGOS six; OpenAI and Anthropic via swaps"),
        ("MGOL", "Leverage Shares MANGOS ETF", 1, .0099, "MANGOS six; Anthropic tokenized-stock swap 7.45%"),
    ]),
    ("Leveraged on Anthropic (ANT)", [
        ("CLAU", "Direxion Daily Anthropic Bull 2X ETF", 2, None, "2x the daily move of ANT"),
        ("CLAD", "Direxion Daily Anthropic Bear 2X ETF", -2, None, "-2x the daily move of ANT"),
        ("ANUU", "Leverage Shares 2X Long Anthropic Daily ETF", 2, None, "2x the daily move of ANT"),
        ("ANDD", "Leverage Shares 2X Short Anthropic Daily ETF", -2, None, "-2x the daily move of ANT"),
        ("ANSS", "Leverage Shares 1X Short Anthropic Daily ETF", -1, None, "-1x the daily move of ANT"),
    ]),
    ("Other 2026 AI launches", [
        ("OAIW", "Harbor OpenAI Lab Ecosystem ETF", 1, .0059, "Public companies tied to OpenAI"),
        ("MTAW", "Harbor Meta AI Lab Ecosystem ETF", 1, .0059, "Public companies tied to Meta AI"),
        ("DEPW", "Harbor Google DeepMind AI Lab Ecosystem ETF", 1, .0059, "Google 19.9%, then Broadcom and NextEra"),
        ("XAIW", "Harbor SpaceXAI Lab Ecosystem ETF", 1, .0059, "SpaceX 22%, with Nvidia and Super Micro among the largest"),
        ("DISK", "Tema Memory ETF", 1, None, "Memory-chip companies; no Anthropic"),
        ("LLMA", "Global X LLM ETF", 1, None, "Public LLM developers; does not hold Anthropic or OpenAI"),
    ]),
    ("May add ANT after its IPO", [
        ("QQQ", "Invesco QQQ Trust", 1, .002, "Nasdaq-100; could add ANT ~15 trading days after listing"),
        ("QQQM", "Invesco Nasdaq 100 ETF", 1, None, "Nasdaq-100; could add ANT ~15 trading days after listing"),
        ("IPO", "Renaissance IPO ETF", 1, None, "Newly public companies; may add ANT"),
        ("AIQ", "Global X Artificial Intelligence & Technology ETF", 1, None, "Broad AI fund; may add ANT"),
        ("CHAT", "Roundhill Generative AI & Technology ETF", 1, None, "Generative AI fund; may add ANT"),
    ]),
    ("AI suppliers: chips and data centers", [
        ("SMH", "VanEck Semiconductor ETF", 1, .0035, "Chip stocks; NVDA, TSM, AVGO among the top"),
        ("SOXX", "iShares Semiconductor ETF", 1, .0034, "Chip stocks, more evenly weighted than SMH"),
        ("WGMI", "CoinShares Bitcoin Mining ETF", 1, .0075, "Miners turned data-center landlords: CIFR, CRWV, HUT, IREN, RIOT, WULF"),
        ("SOXL", "Direxion Daily Semiconductor Bull 3X ETF", 3, .0075, "3x the daily move of a chip index; short-term trading only"),
    ]),
    ("Healthcare", [
        ("XLV", "Health Care Select Sector SPDR ETF", 1, .0008, "S&P 500 healthcare giants; the biggest healthcare ETF"),
        ("VHT", "Vanguard Health Care ETF", 1, .0009, "Adds the mid- and small-cap healthcare XLV leaves out"),
        ("FHLC", "Fidelity MSCI Health Care Index ETF", 1, .0008, "Broad like VHT, slightly different weighting"),
        ("IBB", "iShares Biotechnology ETF", 1, .0044, "Biotech only; more risk than broad healthcare"),
        ("XBI", "SPDR S&P Biotech ETF", 1, .0035, "Smaller biotech companies; the most risk in this group"),
    ]),
    ("Technology", [
        ("XLK", "Technology Select Sector SPDR ETF", 1, .0008, "S&P 500 tech: NVDA, AAPL, MSFT on top"),
        ("VGT", "Vanguard Information Technology ETF", 1, .0009, "Broader tech including mid caps; the largest tech ETF"),
        ("FTEC", "Fidelity MSCI Information Technology Index ETF", 1, .0008, "Broad US tech at one of the lowest fees"),
    ]),
    ("Consumer staples (daily needs)", [
        ("XLP", "Consumer Staples Select Sector SPDR ETF", 1, .0008, "Walmart, Costco, Coca-Cola; ~2.6% yield, low volatility"),
        ("VDC", "Vanguard Consumer Staples ETF", 1, .0009, "Adds mid- and small-cap staples; ~2.1% yield"),
        ("FSTA", "Fidelity MSCI Consumer Staples Index ETF", 1, .0008, "Broad staples like VDC; smaller fund"),
    ]),
    ("Broad market", [
        ("VOO", "Vanguard S&P 500 ETF", 1, .0003, "All S&P 500 companies; the world's largest ETF"),
        ("IVV", "iShares Core S&P 500 ETF", 1, .0003, "Same S&P 500 as VOO at the same fee"),
        ("SPYM", "SPDR Portfolio S&P 500 ETF (formerly SPLG)", 1, .0002, "Cheapest S&P 500 ETF"),
        ("SPY", "SPDR S&P 500 ETF Trust", 1, .000945, "Same S&P 500; deepest options market, suits active traders"),
        ("VTI", "Vanguard Total Stock Market ETF", 1, .0003, "Whole US market: large, mid and small caps"),
        ("ITOT", "iShares Core S&P Total U.S. Stock Market ETF", 1, .0003, "Whole US market, iShares version of VTI"),
        ("SCHB", "Schwab U.S. Broad Market ETF", 1, .0003, "Whole US market, Schwab version of VTI"),
        ("VT", "Vanguard Total World Stock ETF", 1, .0006, "US plus international and emerging markets"),
    ]),
]
ETFS = list(dict.fromkeys(e[0] for _, g in ETF_GROUPS for e in g))  # unique tickers, page order
RULE = "combo"        # chosen on 2021-2024 data, before looking at 2024-2026 (see the backtest)
TOP, COST = 5, 0.001  # names per weekly call; round-trip cost per name


def scores(px, t):
    """Scores for every name with 6 months of history at row t of a daily close table (higher = better)."""
    hist = px.iloc[:t + 1]
    ok = hist.iloc[-127:].notna().all() if len(hist) > 127 else pd.Series(False, index=px.columns)
    p = hist.iloc[-1]
    s = {}
    s["mom_12_1"] = hist.iloc[-22] / hist.iloc[-253] - 1 if len(hist) > 253 else pd.Series(np.nan, index=px.columns)
    s["mom_3m"] = p / hist.iloc[-64] - 1
    s["rev_1w"] = -(p / hist.iloc[-6] - 1)
    s["low_vol"] = -np.log(hist.iloc[-64:]).diff().std()
    ma50, hi = hist.iloc[-50:].mean(), hist.iloc[-253:].max()
    s["trend"] = pd.Series(np.where(p > ma50, p / hi, -1 + p / hi), index=px.columns)
    ranks = {k: v[ok].rank(pct=True) for k, v in s.items()}
    s["combo"] = (ranks["mom_12_1"].fillna(.5) + ranks["rev_1w"] + ranks["trend"]) / 3
    return {k: v[ok].dropna() for k, v in s.items()}
