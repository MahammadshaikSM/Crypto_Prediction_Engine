"""CoinMarketCap's own RSI (7 / 14 / 21) for today's picks and Rebound Radar coins -> site/cmc_rsi.json.

Display only, next to Ichnora's RSI: the model keeps its own RSI, the one it was trained and tested on.
Fetched through CMC's MCP server (cmc_mcp.py), one call per coin: today's 7-day and 3-day calls plus
the coins on today's Rebound Radar, usually 20 to 50 calls. Runs in the daily GitHub Action after
build_coins.py; a failure leaves the previous file in place.
"""
import json, re, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cmc_mcp  # noqa: E402

LOGO_ID = re.compile(r"/64x64/(\d+)\.png")


def load(name, default=None):
    try:
        return json.loads((ROOT / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def cmc_id(coin, by_slug):
    """CMC id of a stored pick: from the coin list by slug, else from its CMC logo URL."""
    if coin.get("id") in by_slug:
        return by_slug[coin["id"]]
    m = LOGO_ID.search(coin.get("image") or "")
    return int(m.group(1)) if m else None


def main():
    data = load("prediction_data.json", {})
    by_slug = {c["id"]: c["cmc_id"] for c in (load("site/coins.json", {}) or {}).get("coins", [])}
    ids = []
    for key in ("predictions", "predictions_3d"):
        preds = data.get(key) or {}
        if preds:
            ids += [cmc_id(c, by_slug) for c in preds[max(preds)].get("predicted_coins", [])]
    ids += [c["cmc_id"] for c in ((load("rebound_data.json", {}) or {}).get("today") or {}).get("coins", [])]
    ids = list(dict.fromkeys(i for i in ids if i))
    values, errors = cmc_mcp.rsi_for(ids)
    doc = dict(generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), coins=len(ids),
               source="CoinMarketCap MCP get_crypto_technical_analysis (current values; RSI over 7, 14 and 21 periods)",
               note="Display only. Ichnora's model uses its own 14-day RSI from CoinMarketCap daily closes.",
               values={str(k): v for k, v in values.items()}, errors={str(k): v for k, v in errors.items()})
    if not values:
        raise SystemExit(f"no CMC RSI values for {len(ids)} coins: {list(errors.values())[:3]}")
    (ROOT / "site" / "cmc_rsi.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"cmc_rsi.json: {len(values)}/{len(ids)} coins, {len(errors)} errors")


if __name__ == "__main__":
    main()
