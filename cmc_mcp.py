"""Minimal client for CoinMarketCap's MCP server (https://mcp.coinmarketcap.com/mcp), used only to show
CMC's own RSI next to Ichnora's. The model never uses it: CMC returns current values only, so it cannot
be backtested.

Protocol: MCP over HTTP (JSON-RPC 2.0) - initialize, notifications/initialized, then tools/call.
Auth: the same Pro API key as cmc_client.py, in the X-CMC-MCP-API-KEY header (CMC's docs), with an
Authorization: Bearer fallback (the form the server's 401 names).
"""
import json, time

import requests

from cmc_client import api_key

URL = "https://mcp.coinmarketcap.com/mcp"
PROTOCOL = "2025-03-26"


class CmcMcp:
    def __init__(self, key=None, timeout=40):
        self.key, self.timeout, self.session_id, self.n = key or api_key(), timeout, None, 0
        self.auth = {"X-CMC-MCP-API-KEY": self.key}

    def _post(self, method, params=None, notify=False):
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self.n += 1
            body["id"] = self.n
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.auth}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        r = requests.post(URL, json=body, headers=headers, timeout=self.timeout)
        if r.status_code == 401 and "Authorization" not in self.auth:
            self.auth = {"Authorization": f"Bearer {self.key}"}
            return self._post(method, params, notify)
        if r.status_code >= 400:
            raise RuntimeError(f"CMC MCP {method}: HTTP {r.status_code} {r.text[:200]}")
        self.session_id = r.headers.get("Mcp-Session-Id", self.session_id)
        if notify:
            return None
        return self._result(r, body["id"], method)

    @staticmethod
    def _result(r, want_id, method):
        if "text/event-stream" in r.headers.get("Content-Type", ""):
            msgs = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:") and line[5:].strip()]
        else:
            msgs = [r.json()]
        msg = next((m for m in msgs if m.get("id") == want_id), msgs[-1] if msgs else {})
        if "error" in msg:
            raise RuntimeError(f"CMC MCP {method}: {msg['error']}")
        return msg.get("result", {})

    def start(self):
        self._post("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                  "clientInfo": {"name": "ichnora", "version": "1.0"}})
        self._post("notifications/initialized", notify=True)
        return self

    def tool(self, name, arguments):
        res = self._post("tools/call", {"name": name, "arguments": arguments})
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if res.get("isError"):
            raise RuntimeError(f"{name}: {text[:200]}")
        return json.loads(text) if text else {}


def num(s):
    """CMC returns display strings like '1,234.5'."""
    try:
        return float(str(s).replace(",", ""))
    except (TypeError, ValueError):
        return None


def rsi_for(cmc_ids, pause=0.3):
    """{cmc_id: {"rsi7", "rsi14", "rsi21"}} plus {cmc_id: error} for coins that failed."""
    client = CmcMcp().start()
    out, errors = {}, {}
    for cid in cmc_ids:
        try:
            r = (client.tool("get_crypto_technical_analysis", {"id": str(cid), "includeFields": ["rsi"]}) or {}).get("rsi") or {}
            vals = {k: num(r.get(k)) for k in ("rsi7", "rsi14", "rsi21")}
            if any(v is not None for v in vals.values()):
                out[int(cid)] = vals
        except Exception as e:  # one coin failing must not stop the rest
            errors[int(cid)] = f"{type(e).__name__}: {e}"[:160]
        time.sleep(pause)
    return out, errors
