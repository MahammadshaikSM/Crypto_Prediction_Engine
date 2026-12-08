"""Pattern Watch rules: written-down setups that the daily scan looks for in every top-200 coin.

Each rule reads one coin's daily closes (oldest -> newest, today last) and Bitcoin's, and says whether
the setup is present today. The same functions run in the backtest (backtest/pattern_backtest.py) and
in the daily scan (pattern_tracker.py), so the live alerts match what was tested.

A rule is a warning to look closer, not a trade signal. Each one's track record (how often it fired,
what happened next) is published with it, and rules with few past cases are marked "watch only".
"""
import numpy as np

COOLDOWN_DAYS = 30        # a coin re-alerts for the same pattern at most once a month
HORIZONS = (7, 30, 90)    # alerts are graded this many days later
MIN_CASES = 10            # fewer past cases than this -> "watch only"


def _r(c, k):
    return c[-1] / c[-1 - k] - 1 if len(c) > k and c[-1 - k] else None


def crash_hold(c, b):
    """Up 10%+ in 7 days while Bitcoin is down 15%+."""
    r7, b7 = _r(c, 7), _r(b, 7)
    return r7 is not None and b7 is not None and r7 >= 0.10 and b7 <= -0.15


def parabolic(c, b):
    """Up 100%+ in 30 days."""
    r30 = _r(c, 30)
    return r30 is not None and r30 >= 1.0


def parabolic_crash_hold(c, b):
    """Both: up 100%+ in 30 days, and up 10%+ this week while Bitcoin is down 15%+."""
    return crash_hold(c, b) and parabolic(c, b)


def blowoff(c, b):
    """Up 4x+ from its 90-day low to a peak, then down 25%+ from that peak within 7 days of it."""
    if len(c) < 91:
        return False
    w = np.asarray(c[-91:], float)
    k = int(np.argmax(w))
    since = 90 - k
    return 1 <= since <= 7 and w[k] >= 4 * w[:k + 1].min() and w[-1] <= 0.75 * w[k]


PATTERNS = [
    dict(key="parabolic_crash_hold", name="Parabolic and holding up in a crash", fn=parabolic_crash_hold,
         rule="Up 100%+ in 30 days, and up 10%+ this week while Bitcoin fell 15%+"),
    dict(key="crash_hold", name="Holding up in a crash", fn=crash_hold,
         rule="Up 10%+ in 7 days while Bitcoin fell 15%+"),
    dict(key="blowoff", name="Blow-off top breaking", fn=blowoff,
         rule="Rose 4x+ from its 90-day low, then fell 25%+ from the peak within 7 days"),
    dict(key="parabolic", name="Parabolic run", fn=parabolic,
         rule="Up 100%+ in 30 days"),
]
BY_KEY = {p["key"]: p for p in PATTERNS}


def verdict(stats):
    """Plain label for a rule from its backtest stats (30 days after each case)."""
    s = (stats or {}).get("horizons", {}).get("30")
    if not s or stats.get("cases", 0) < MIN_CASES:
        return "Watch only: too few past cases"
    if s["median"] <= -0.05 and s["rose"] < 0.45:
        return "Usually falls"
    if s["median"] >= 0.05 and s["rose"] > 0.55:
        return "Usually rises"
    return "Mixed record"


def scan(closes, btc):
    """Keys of the patterns present for one coin today."""
    return [p["key"] for p in PATTERNS if p["fn"](closes, btc)]
