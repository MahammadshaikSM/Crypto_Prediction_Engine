"""Backtest the Pattern Watch rules (patterns.py) on 3 years of CoinMarketCap daily history.

Every day, every coin (stablecoins and Bitcoin left out) is checked against every rule, using only the
closes up to that day. A coin that fires a rule is not counted again for that rule for COOLDOWN_DAYS, so
one long episode counts once. For each case: the coin's return 7, 30 and 90 days later, the equal-weight
average of all coins over the same days, and whether it fell 30%+.

Caveat: the history holds the coins in today's top 200, so coins that collapsed and dropped out are missing.
That makes the falls here, if anything, milder than reality.

Usage: python backtest/pattern_backtest.py --dir <folder with daily.csv and coins.csv>
Writes backtest/pattern_results.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import backtest_weights as bw   # noqa: E402
import patterns as pt           # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
    dates, ids, sym, P, V, M = bw.load_matrices(argparse.Namespace(csv=str(Path(a.dir) / "daily.csv"), xlsx=None))
    btc = ids.index("1"); T = len(dates)
    last = {}            # (pattern, coin) -> last day it fired
    cases = {p["key"]: [] for p in pt.PATTERNS}
    for t in range(30, T):
        b = P[max(0, t - 90):t + 1, btc]
        mkt = {h: np.nanmean(P[t + h] / P[t] - 1) for h in pt.HORIZONS if t + h < T}
        for j in range(len(ids)):
            if j == btc:
                continue
            w = P[max(0, t - 90):t + 1, j]
            first = np.argmax(np.isfinite(w))          # a newer coin's history starts later in the window
            w = w[first:]
            if len(w) < 31 or not np.isfinite(w).all() or w[-1] <= 0:
                continue
            for key in pt.scan(list(w), list(b[-len(w):])):
                if t - last.get((key, j), -10**9) < pt.COOLDOWN_DAYS:
                    continue
                last[(key, j)] = t
                fwd = {h: (P[t + h, j] / P[t, j] - 1) for h in pt.HORIZONS if t + h < T and np.isfinite(P[t + h, j])}
                cases[key].append(dict(date=dates[t], symbol=sym[ids[j]], fwd=fwd, mkt=mkt))
    out = {}
    for p in pt.PATTERNS:
        cs = cases[p["key"]]; res = dict(rule=p["rule"], name=p["name"], cases=len(cs), horizons={})
        for h in pt.HORIZONS:
            f = np.array([c["fwd"][h] for c in cs if h in c["fwd"]]); m = np.array([c["mkt"][h] for c in cs if h in c["fwd"]])
            if len(f):
                res["horizons"][str(h)] = dict(n=int(len(f)), median=float(np.median(f)), rose=float((f > 0).mean()),
                                               fell30=float((f <= -0.30).mean()), beat_market=float((f > m).mean()))
        res["examples"] = [dict(date=c["date"], symbol=c["symbol"], r30=(round(c["fwd"][30] * 100) if 30 in c["fwd"] else None))
                           for c in cs[-12:]]
        out[p["key"]] = res
        line = " | ".join(f"{h}d n={v['n']} median {v['median']*100:+.0f}% rose {v['rose']:.0%} fell30+ {v['fell30']:.0%} beat mkt {v['beat_market']:.0%}"
                          for h, v in res["horizons"].items())
        print(f"{p['key']:<22} cases {len(cs):4d} | {line}")
    json.dump(dict(period=[dates[0], dates[-1]], cooldown_days=pt.COOLDOWN_DAYS, patterns=out),
              open(HERE / "pattern_results.json", "w"), indent=1)
    print("blowoff cases:", [(c["date"], c["symbol"], c["fwd"].get(30)) for c in cases["blowoff"]][:20])


if __name__ == "__main__":
    main()
