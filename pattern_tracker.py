#!/usr/bin/env python3
"""Pattern Watch: scan every top-200 coin daily for the setups in patterns.py, alert, and grade.

Daily run, after site/build_coins.py (it reads site/coins.json, so it costs no CMC credits):
  1. Check every coin's daily closes against every rule. A coin re-alerts for the same rule at most
     once every COOLDOWN_DAYS, exactly as in the backtest.
  2. Record each new alert with its date and price; send new alerts to your Telegram DM
     (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID; skipped when not set).
  3. Grade open alerts 7, 30 and 90 days later against the equal-weight average of all coins.
  4. Write pattern_data.json and pattern_watch.html.
"""
import html, json, os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import requests

import patterns as pt

ROOT = Path(__file__).resolve().parent
DATA, PAGE = ROOT / "pattern_data.json", ROOT / "pattern_watch.html"


def load(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def series(coin):
    """{date: close} from a coins.json entry."""
    start = date.fromisoformat(coin["start"])
    return {(start + timedelta(days=i)).isoformat(): v for i, v in enumerate(coin["closes"]) if v}


def market_return(coins, d0, d1):
    rs = []
    for c in coins:
        s = series(c)
        if d0 in s and d1 in s and s[d0] > 0:
            rs.append(s[d1] / s[d0] - 1)
    return float(np.mean(rs)) if len(rs) >= 50 else None


def scan(state, doc):
    coins = doc["coins"]
    btc = next(c for c in coins if c["symbol"] == "BTC")
    bclose = [x for x in btc["closes"] if x]
    day = (date.fromisoformat(btc["start"]) + timedelta(days=len(btc["closes"]) - 1)).isoformat()
    last = {(a["pattern"], a["cmc_id"]): a["date"] for a in state["alerts"]}
    new = []
    for c in coins:
        if c["symbol"] == "BTC":
            continue
        closes = [x for x in c["closes"] if x]
        if len(closes) < 31 or closes[-1] <= 0:
            continue
        for key in pt.scan(closes, bclose[-len(closes):]):
            prev = last.get((key, c["cmc_id"]))
            if prev and (date.fromisoformat(day) - date.fromisoformat(prev)).days < pt.COOLDOWN_DAYS:
                continue
            r = lambda k: closes[-1] / closes[-1 - k] - 1 if len(closes) > k else None
            a = dict(pattern=key, cmc_id=c["cmc_id"], id=c["id"], symbol=c["symbol"], name=c["name"], image=c["image"],
                     date=day, price=closes[-1], r7=r(7), r30=r(30), btc7=bclose[-1] / bclose[-8] - 1, sent=False)
            state["alerts"].append(a); new.append(a)
    return day, new


def grade(state, doc):
    by_id = {c["cmc_id"]: c for c in doc["coins"]}
    for a in state["alerts"]:
        c = by_id.get(a["cmc_id"])
        s = series(c) if c else {}
        for h in pt.HORIZONS:
            k = f"ret{h}"
            if a.get(k) is not None:
                continue
            d1 = (date.fromisoformat(a["date"]) + timedelta(days=h)).isoformat()
            if d1 in s:
                a[k] = s[d1] / a["price"] - 1
                a[f"mkt{h}"] = market_return(doc["coins"], a["date"], d1)
        if c and c.get("price"):
            a["now"] = c["price"] / a["price"] - 1


def primary(alerts):
    """One entry per coin and day: the most specific pattern (earliest in PATTERNS), others listed as 'also'."""
    order = {q["key"]: i for i, q in enumerate(pt.PATTERNS)}
    groups = {}
    for a in alerts:
        groups.setdefault((a["cmc_id"], a["date"]), []).append(a)
    out = []
    for g in groups.values():
        g.sort(key=lambda a: order[a["pattern"]])
        out.append(dict(g[0], also=[pt.BY_KEY[a["pattern"]]["name"] for a in g[1:]]))
    return out


def telegram(state, new, bt):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(), os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    todo = [a for a in new if not a["sent"]]
    if not (token and chat and todo):
        return
    lines = [f"🔎 Pattern Watch · {todo[0]['date']}"]
    for a in primary(todo):
        st = bt.get(a["pattern"], {}); h30 = st.get("horizons", {}).get("30")
        odds = (f"past {st['cases']} cases: 30d median {h30['median']*100:+.0f}%, {h30['rose']:.0%} rose" if h30 else "no past cases")
        lines.append(f"\n{a['symbol']} ({a['name']}) at ${a['price']:.4g}\n{pt.BY_KEY[a['pattern']]['name']}: "
                     f"{pt.verdict(st)} ({odds})")
    lines.append("\nA warning to look closer, not a trade signal. NFA.")
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": "\n".join(lines)[:4000]}, timeout=30)
        if r.ok:
            for a in todo:
                a["sent"] = True
        else:
            print("  Telegram:", r.status_code, r.text[:200])
    except requests.RequestException as e:
        print("  Telegram failed:", e)


# ---------- page ----------
def pct(x, d=0):
    return "&ndash;" if x is None else f"{x * 100:+.{d}f}%"


def esc(s):
    return html.escape(str(s))


def build_page(state, bt, day):
    alerts = state["alerts"]
    today = primary([a for a in alerts if a["date"] == day])
    open_ = sorted(primary([a for a in alerts if a.get("ret90") is None and a["date"] != day]), key=lambda a: a["date"], reverse=True)
    graded = sorted(primary([a for a in alerts if a.get("ret30") is not None]), key=lambda a: a["date"], reverse=True)[:40]
    vclass = lambda v: "r" if v.startswith("Usually falls") else "g" if v.startswith("Usually rises") else "o" if v.startswith("Mixed") else "n"

    def rule_row(p):
        st = bt.get(p["key"], {}); h30, h90 = st.get("horizons", {}).get("30"), st.get("horizons", {}).get("90")
        v = pt.verdict(st)
        rose = f"{h30['rose']:.0%}" if h30 else "&ndash;"
        fell = f"{h30['fell30']:.0%}" if h30 else "&ndash;"
        return (f"<tr><td><b>{esc(p['name'])}</b><small>{esc(p['rule'])}</small></td><td>{st.get('cases', 0)}</td>"
                f"<td>{pct(h30 and h30['median'])}</td><td>{rose}</td><td>{fell}</td>"
                f"<td>{pct(h90 and h90['median'])}</td><td><span class='pill p-{vclass(v)}'>{esc(v)}</span></td></tr>")

    def card(a):
        st = bt.get(a["pattern"], {}); v = pt.verdict(st)
        return (f"<div class='card'><div class='top'><img src='{esc(a['image'])}' alt='' loading='lazy' referrerpolicy='no-referrer'>"
                f"<div><b>{esc(a['symbol'])}</b><small>{esc(a['name'])}</small></div><span class='px'>${a['price']:.4g}</span></div>"
                f"<div class='pat'>{esc(pt.BY_KEY[a['pattern']]['name'])}</div>"
                + (f"<div class='also'>Also: {esc(', '.join(a['also']))}</div>" if a.get("also") else "") +
                f"<div class='row'><span>7 days</span><b>{pct(a.get('r7'))}</b></div><div class='row'><span>30 days</span><b>{pct(a.get('r30'))}</b></div>"
                f"<div class='row'><span>Bitcoin 7 days</span><b>{pct(a.get('btc7'))}</b></div>"
                f"<span class='pill p-{vclass(v)}'>{esc(v)}</span></div>")

    def alert_row(a, graded_view=False):
        cells = (f"<td><b>{esc(a['symbol'])}</b><small>{esc(a['name'])}</small></td><td>{esc(a['date'])}</td>"
                 f"<td>{esc(pt.BY_KEY[a['pattern']]['name'])}</td><td>${a['price']:.4g}</td>")
        if graded_view:
            return (f"<tr>{cells}<td class='{'up' if (a.get('ret30') or 0) > 0 else 'dn'}'>{pct(a.get('ret30'))}</td><td>{pct(a.get('mkt30'))}</td>"
                    f"<td class='{'up' if (a.get('ret90') or 0) > 0 else 'dn'}'>{pct(a.get('ret90'))}</td></tr>")
        return f"<tr>{cells}<td class='{'up' if (a.get('now') or 0) > 0 else 'dn'}'>{pct(a.get('now'))}</td><td>{pct(a.get('ret7'))}</td><td>{pct(a.get('ret30'))}</td></tr>"

    cards = "".join(card(a) for a in today) or "<p class='empty'>No coin matches a pattern today.</p>"
    opens = "".join(alert_row(a) for a in open_) or "<tr><td colspan='7' class='empty'>No open alerts yet.</td></tr>"
    grads = "".join(alert_row(a, True) for a in graded) or "<tr><td colspan='7' class='empty'>Alerts are graded 30 and 90 days after they fire.</td></tr>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pattern Watch · Ichnora</title>
<link rel="icon" href="brand/ichnora/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="brand/ichnora/apple-touch-icon.png">
<style>
:root{{--void:#020510;--glass:rgba(255,255,255,.025);--border:rgba(255,255,255,.06);--blue:#4facfe;--green:#00f5a0;--red:#ff4d6d;
  --gold:#ffd60a;--lime:#D4FF3A;--cyan:#3DE8FF;--text:#e8eaf6;--text2:#8b9cc8;--muted:#5a6b92;--font:'Inter',system-ui,sans-serif}}
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--void);color:var(--text);font-family:var(--font);line-height:1.6}}
.topnav{{display:flex;gap:8px;padding:20px 32px 0;border-bottom:1px solid rgba(255,255,255,.07);background:rgba(6,13,31,.95);position:sticky;top:0;z-index:100}}
.topnav a{{padding:10px 24px;border-radius:10px 10px 0 0;font-size:.85rem;font-weight:600;color:#8b9cc8;text-decoration:none}}
.topnav a.on{{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-bottom:1px solid #060d1f;color:#e8eaf6}}
.header{{border-bottom:1px solid var(--border);padding:18px 40px;display:flex;align-items:center;gap:16px}}
.logo-mark{{width:36px;height:36px;border-radius:11px}}
.logo-name{{font-size:1.05rem;font-weight:800;background:linear-gradient(135deg,var(--lime),var(--cyan));-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.logo-sub{{font-size:.6rem;color:var(--muted);text-transform:uppercase}}
.hdr-right{{margin-left:auto;font-size:.72rem;color:var(--muted)}}
.horizon-tabs{{display:flex;gap:8px;padding:18px 32px 0;max-width:1400px;margin:0 auto;flex-wrap:wrap}}
.htab{{padding:10px 20px;border-radius:999px;font-size:.85rem;font-weight:700;text-decoration:none;color:#8b9cc8;border:1px solid rgba(255,255,255,.08);background:rgba(255,255,255,.02)}}
.htab.active{{color:#020510;background:linear-gradient(135deg,var(--lime),var(--cyan));border-color:transparent}}
.wrap{{max-width:1320px;margin:0 auto;padding:36px 32px 80px}}
.label{{font-size:.62rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;color:var(--blue);margin-bottom:10px}}
h1{{font-size:2rem;font-weight:900;letter-spacing:-.04em;line-height:1.15}} h2{{font-size:1.35rem;font-weight:800;margin:40px 0 4px}}
.sub{{font-size:.86rem;color:var(--text2);max-width:820px;margin:8px 0 18px}}
.panel{{background:var(--glass);border:1px solid var(--border);border-radius:18px;padding:6px 16px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:.78rem;font-variant-numeric:tabular-nums}}
th{{color:var(--muted);font-size:.6rem;text-transform:uppercase;letter-spacing:.08em;font-weight:700;padding:12px 8px;text-align:left;border-bottom:1px solid var(--border);white-space:nowrap}}
td{{padding:9px 8px;border-bottom:1px solid rgba(255,255,255,.03);color:var(--text2);white-space:nowrap}}
td b{{color:var(--text)}} td small{{display:block;color:var(--muted);font-size:.66rem;white-space:normal;max-width:330px}}
tr:last-child td{{border-bottom:none}}
.pill{{font-size:.66rem;font-weight:700;padding:3px 9px;border-radius:20px;border:1px solid;white-space:nowrap;display:inline-block}}
.p-r{{background:rgba(255,77,109,.1);color:var(--red);border-color:rgba(255,77,109,.25)}} .p-g{{background:rgba(0,245,160,.1);color:var(--green);border-color:rgba(0,245,160,.25)}}
.p-o{{background:rgba(255,214,10,.08);color:var(--gold);border-color:rgba(255,214,10,.22)}} .p-n{{background:rgba(255,255,255,.05);color:var(--text2);border-color:var(--border)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}}
.card{{background:var(--glass);border:1px solid var(--border);border-radius:16px;padding:14px 16px}}
.card .top{{display:flex;align-items:center;gap:10px;margin-bottom:8px}} .card img{{width:30px;height:30px;border-radius:50%;background:#fff1}}
.card b{{display:block}} .card small{{color:var(--muted);font-size:.68rem}} .card .px{{margin-left:auto;font-weight:700;font-size:.85rem}}
.pat{{font-size:.8rem;font-weight:700;margin-bottom:6px}} .also{{font-size:.68rem;color:var(--muted);margin:-4px 0 6px}}
.row{{display:flex;justify-content:space-between;font-size:.72rem;color:var(--text2)}}
.card .pill{{margin-top:10px}}
.up{{color:var(--green)}} .dn{{color:var(--red)}} .empty{{color:var(--muted)}}
.note{{font-size:.76rem;color:var(--muted);max-width:900px;margin-top:12px}}
@media(max-width:700px){{.wrap{{padding:28px 16px 60px}}.header{{padding:16px}}.topnav,.horizon-tabs{{padding-left:16px;padding-right:16px}}h1{{font-size:1.6rem}}}}
</style>
</head>
<body>
<div class="topnav"><a class="on" href="prediction_dashboard.html">&#128640; Crypto</a><a href="stock_dashboard.html">&#128200; Stocks</a><a href="watchlist.html">&#11088; Watchlist</a></div>
<header class="header">
  <img class="logo-mark" src="brand/ichnora/icon.svg" alt="" width="36" height="36">
  <div><div class="logo-name">ichnora</div><div class="logo-sub">Every call leaves a footprint</div></div>
  <div class="hdr-right">Scanned {esc(day)} &middot; updated {esc(state['updated'])}</div>
</header>
<nav class="horizon-tabs" aria-label="Dashboards">
  <a href="prediction_dashboard.html" class="htab">&#128197; 7-Day Prediction</a>
  <a href="prediction_dashboard_3d.html" class="htab">&#9889; 3-Day Prediction</a>
  <a href="rebound_dashboard.html" class="htab">&#129517; Rebound Radar</a>
  <a href="pattern_watch.html" class="htab active">&#128269; Pattern Watch</a>
</nav>
<div class="wrap">
  <div class="label">&#128269; Pattern Watch</div>
  <h1>Setups history says to watch</h1>
  <p class="sub">Every day, every top-200 coin is checked against written-down patterns. Each pattern shows what happened the past times
    it appeared, and every new alert is graded 7, 30 and 90 days later. A pattern is a reason to look closer, not a trade signal.</p>

  <h2>The patterns and their record</h2>
  <p class="sub">Backtest on 3 years of CoinMarketCap data ({esc(state.get('bt_period', ''))}); one coin counts once a month per pattern.</p>
  <div class="panel"><table>
    <tr><th>Pattern</th><th>Past cases</th><th>30 days: median</th><th>Rose</th><th>Fell 30%+</th><th>90 days: median</th><th>Verdict</th></tr>
    {''.join(rule_row(p) for p in pt.PATTERNS)}
  </table></div>
  <p class="note">Fewer than {pt.MIN_CASES} past cases = "watch only". The blow-off rule was written after looking at DEXE (July 2026: +1,300%, then &minus;95%),
    so DEXE is one of its cases rather than independent proof. The history holds coins still in today's top 200, so real falls were likely worse.</p>

  <h2>Today's matches</h2>
  <div class="cards">{cards}</div>

  <h2>Open alerts</h2>
  <div class="panel"><table>
    <tr><th>Coin</th><th>Alert</th><th>Pattern</th><th>Price then</th><th>Since alert</th><th>After 7 days</th><th>After 30 days</th></tr>
    {opens}
  </table></div>

  <h2>Graded alerts</h2>
  <div class="panel"><table>
    <tr><th>Coin</th><th>Alert</th><th>Pattern</th><th>Price then</th><th>After 30 days</th><th>Market, same days</th><th>After 90 days</th></tr>
    {grads}
  </table></div>
  <p class="note">Prices are CoinMarketCap daily closes. Market = equal-weight average of the ~200 coins over the same days. Not financial advice.</p>
</div>
</body>
</html>
"""


def main():
    doc = load(ROOT / "site" / "coins.json", None)
    if not doc:
        raise SystemExit("site/coins.json missing: run site/build_coins.py first")
    state = load(DATA, {"alerts": []})
    bt_all = load(ROOT / "backtest" / "pattern_results.json", {})
    bt = bt_all.get("patterns", {})
    state["bt_period"] = " to ".join(bt_all.get("period", []))
    day, new = scan(state, doc)
    grade(state, doc)
    telegram(state, new, bt)
    state["updated"] = datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC")
    state["day"] = day
    DATA.write_text(json.dumps(state, indent=1), encoding="utf-8")
    PAGE.write_text(build_page(state, bt, day), encoding="utf-8")
    print(f"Pattern Watch {day}: {len(new)} new alerts ({', '.join(a['symbol'] + ':' + a['pattern'] for a in new) or 'none'}), "
          f"{len(state['alerts'])} total")


if __name__ == "__main__":
    main()
