"""
blockscout_fetcher.py — Multi-Chain Blockchain Data Feed for AML Engine v11
============================================================================
Fetches real transactions from Blockscout API (free, no key needed).
Supports Ethereum, Polygon, Optimism, Base, Arbitrum, and more.
Outputs CSV compatible with engine_v11_blockchain.py.

Usage:
  python scripts/blockscout_fetcher.py --address 0xABC123 --chain 1
  python scripts/blockscout_fetcher.py --address 0xABC123 --chain 137 --limit 500
"""

import argparse
import os
import sys
import time
from datetime import datetime

import pandas as pd
import requests

# Match scripts/monitor.py: reconfigure in place. Replacing stdout closes
# the stream pytest is capturing.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

# Add parent dir for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from etherscan_fetcher import (
    KNOWN_BRIDGES,
    KNOWN_MIXERS,
    classify_profile,
    deduplicate,
    enrich_sender_stats,
    get_eth_price_usd,
    infer_country,
)

# Blockscout API base URLs per chain
BLOCKSCOUT_URLS = {
    1:     "https://eth.blockscout.com/api/v2",
    137:   "https://polygon.blockscout.com/api/v2",
    10:    "https://optimism.blockscout.com/api/v2",
    8453:  "https://base.blockscout.com/api/v2",
    42161: "https://arbitrum.blockscout.com/api/v2",
    100:   "https://gnosis.blockscout.com/api/v2",
    324:   "https://zksync.blockscout.com/api/v2",
}

CHAIN_NAMES = {
    1: "Ethereum", 137: "Polygon", 10: "Optimism",
    8453: "Base", 42161: "Arbitrum", 100: "Gnosis", 324: "zkSync",
}

# Blockscout's public API answers 403 to the default Python user agent.
BLOCKSCOUT_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "aml-detection-engine-monitor/1.0",
}
# Pause between cursor pages. Public eth.blockscout.com will 429 or 500
# if the next page is requested immediately.
PAGE_PAUSE_S = 0.25
HTTP_RETRIES = 5


def get_blockscout_url(chain_id: int) -> str:
    if chain_id in BLOCKSCOUT_URLS:
        return BLOCKSCOUT_URLS[chain_id]
    # Fallback: try eth.blockscout.com
    print(f"[WARN] Chain {chain_id} not in known Blockscout URLs, using Ethereum")
    return BLOCKSCOUT_URLS[1]


def _query_params(params: dict | None) -> dict:
    """Encode cursor params the way Blockscout expects them.

    `next_page_params` echoes booleans. requests would send Python False
    as the string "False", which does not match the "false" the API used
    when it built the cursor.
    """
    encoded = {}
    for key, value in (params or {}).items():
        if value is None:
            continue
        if isinstance(value, bool):
            encoded[key] = "true" if value else "false"
        else:
            encoded[key] = value
    return encoded


def _http_get(url: str, params: dict | None):
    """GET a Blockscout URL, retrying rate limits and transient 5xx."""
    last_error: Exception | None = None
    for attempt in range(HTTP_RETRIES):
        try:
            resp = requests.get(
                url,
                params=_query_params(params),
                headers=BLOCKSCOUT_HEADERS,
                timeout=30,
            )
        except requests.RequestException as exc:
            last_error = exc
            delay = min(8.0, 0.5 * (2 ** attempt))
            print(f"[FETCH] Blockscout request failed ({exc}); retry in {delay:.1f}s")
            time.sleep(delay)
            continue
        if resp.status_code in {429, 500, 502, 503, 504}:
            retry_after = resp.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else min(8.0, 0.5 * (2 ** attempt))
            except ValueError:
                delay = min(8.0, 0.5 * (2 ** attempt))
            print(f"[FETCH] Blockscout HTTP {resp.status_code}; retry in {delay:.1f}s")
            time.sleep(delay)
            last_error = requests.HTTPError(f"HTTP {resp.status_code}")
            continue
        return resp
    if last_error is not None:
        raise last_error
    raise requests.HTTPError("Blockscout request failed")


def paginate_blockscout(url: str, limit: int | None, params: dict | None = None) -> tuple[list, dict]:
    """Follow `next_page_params` until the cursor ends or `limit` items are kept.

    `limit is None` means no item cap: every page is fetched. Pages are
    newest-first and about 50 items. The caller decides the cap. A safety
    stop also trips if the cursor repeats, so a bad page cannot loop forever.
    """
    items: list = []
    pages = 0
    errors = 0
    truncated = False
    complete = False
    base_params = dict(params or {})
    cursor = dict(base_params)
    seen_cursors: list[dict] = []

    while True:
        if limit is not None and len(items) >= limit:
            truncated = True
            break
        try:
            resp = _http_get(url, cursor)
        except requests.RequestException as exc:
            print(f"[FETCH] Blockscout pagination stopped: {exc}")
            errors += 1
            break
        if resp.status_code == 404:
            print(f"[FETCH] Blockscout 404: {url}")
            complete = True
            break
        if resp.status_code != 200:
            print(f"[FETCH] Blockscout HTTP {resp.status_code}: {url}")
            errors += 1
            break
        try:
            data = resp.json()
        except ValueError as exc:
            print(f"[FETCH] Blockscout returned non-JSON: {exc}")
            errors += 1
            break
        batch = data.get("items") or []
        if not isinstance(batch, list) or not batch:
            complete = True
            break
        items.extend(batch)
        pages += 1
        if pages == 1 or pages % 10 == 0:
            print(f"[FETCH] {pages} page(s), {len(items)} items — {url.rsplit('/', 1)[-1]}")
        nxt = data.get("next_page_params")
        if not nxt:
            complete = True
            break
        if not isinstance(nxt, dict):
            errors += 1
            break
        if nxt in seen_cursors:
            print("[FETCH] Blockscout repeated a page cursor; stopping")
            errors += 1
            break
        seen_cursors.append(nxt)
        if limit is not None and len(items) >= limit:
            truncated = True
            break
        # Keep the caller's filters (include_zero_value) if a cursor omits them.
        cursor = {**base_params, **nxt}
        time.sleep(PAGE_PAUSE_S)

    if limit is not None and len(items) > limit:
        items = items[:limit]
        truncated = True
    stats = {
        "fetched": len(items),
        "pages": pages,
        "truncated": truncated,
        "complete": complete and not truncated,
        "errors": errors,
    }
    return items, stats


def fetch_blockscout_transactions(address: str, chain_id: int = 1, limit: int | None = 300) -> list:
    """Fetch normal transactions for an address from Blockscout.

    `limit=None` walks every `next_page_params` cursor. A numeric limit
    stops after that many items (still across pages, not a single page).
    """
    base_url = get_blockscout_url(chain_id)
    chain_name = CHAIN_NAMES.get(chain_id, f"Chain {chain_id}")
    url = f"{base_url}/addresses/{address}/transactions"
    items, stats = paginate_blockscout(url, limit)
    state = "truncated" if stats["truncated"] else ("complete" if stats["complete"] else "partial")
    print(
        f"[FETCH] {address[:10]}... → {len(items)} transactions "
        f"(Blockscout {chain_name}, {stats['pages']} pages, {state})"
    )
    return items


def fetch_blockscout_internal_transactions(
    address: str, chain_id: int = 1, limit: int | None = 300,
) -> list:
    """Fetch internal ETH transfers. Zero-value calls are excluded by the API.

    Blockscout defaults `include_zero_value` to true, which is mostly
    contract calls that move no ETH. Those rows would then be dropped by
    the same zero-value filter as normal transactions. Asking for
    `include_zero_value=false` keeps the wei-bearing transfers.
    """
    base_url = get_blockscout_url(chain_id)
    chain_name = CHAIN_NAMES.get(chain_id, f"Chain {chain_id}")
    url = f"{base_url}/addresses/{address}/internal-transactions"
    items, stats = paginate_blockscout(url, limit, params={"include_zero_value": False})
    state = "truncated" if stats["truncated"] else ("complete" if stats["complete"] else "partial")
    print(
        f"[FETCH] {address[:10]}... → {len(items)} internal transfers "
        f"(Blockscout {chain_name}, {stats['pages']} pages, {state})"
    )
    return items


def fetch_blockscout_token_transfers(address: str, chain_id: int = 1, limit: int | None = 100) -> list:
    """Fetch token transfers for an address from Blockscout API."""
    base_url = get_blockscout_url(chain_id)
    url = f"{base_url}/addresses/{address}/token-transfers"
    items, stats = paginate_blockscout(url, limit)
    state = "truncated" if stats["truncated"] else ("complete" if stats["complete"] else "partial")
    print(
        f"[FETCH] {address[:10]}... → {len(items)} token transfers "
        f"({stats['pages']} pages, {state})"
    )
    return items


def fetch_blockscout_counters(address: str, chain_id: int = 1) -> dict:
    """On-chain counts from `/addresses/{hash}/counters`, or {} if unavailable."""
    base_url = get_blockscout_url(chain_id)
    url = f"{base_url}/addresses/{address}/counters"
    try:
        resp = _http_get(url, None)
    except requests.RequestException as exc:
        print(f"[FETCH] counters unavailable: {exc}")
        return {}
    if resp.status_code != 200:
        print(f"[FETCH] counters HTTP {resp.status_code}")
        return {}
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _parse_wei(value) -> int:
    """Parse a Blockscout wei field. Nested objects are unwrapped, not treated as zero."""
    if isinstance(value, dict):
        for key in ("value", "wei", "raw"):
            if key in value and value[key] not in (None, ""):
                return _parse_wei(value[key])
        return 0
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = str(value).strip()
    if text.startswith(("0x", "0X")):
        return int(text, 16)
    return int(text)


def _parse_timestamp(ts_str):
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).replace(tzinfo=None)
    except (ValueError, TypeError):
        return None


def build_rows_from_blockscout(txns: list, eth_price: float) -> list:
    """Convert Blockscout API transaction objects to engine-compatible rows."""
    rows = []
    for tx in txns:
        # Skip failed transactions
        if tx.get("status") == "error" or tx.get("result") == "error":
            continue

        sender = (tx.get("from", {}) or {}).get("hash", "").lower()
        receiver = (tx.get("to", {}) or {}).get("hash", "").lower()

        if not sender or not receiver:
            continue

        # Parse value (wei string → USD). A nested value object is unwrapped
        # so a real movement is not mistaken for zero and dropped.
        try:
            value_wei = _parse_wei(tx.get("value", "0"))
        except (ValueError, TypeError):
            value_wei = 0

        if value_wei == 0:
            if sender not in KNOWN_MIXERS and receiver not in KNOWN_MIXERS:
                continue

        amount_usd = (value_wei / 1e18) * eth_price

        ts = _parse_timestamp(tx.get("timestamp", ""))
        if ts is None:
            continue

        is_contract = (tx.get("to", {}) or {}).get("is_contract", False)
        is_mixer = sender in KNOWN_MIXERS or receiver in KNOWN_MIXERS
        is_bridge = sender in KNOWN_BRIDGES or receiver in KNOWN_BRIDGES

        rows.append({
            "id": tx.get("hash", ""),
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": round(amount_usd, 2),
            "country": infer_country(sender),
            "timestamp": ts,
            "label": "BLOCKSCOUT",
            "sender_profile": classify_profile(sender, is_contract),
            "is_known_mixer": is_mixer,
            "is_bridge": is_bridge,
            "sender_tx_count": 0,
            "sender_avg_amount": 0.0,
            "sender_active_days": 0.0,
            "asset_type": "native",
            "token_contract": "",
            "token_symbol": "ETH",
            "token_amount_decimal": value_wei / 1e18,
            "transfer_kind": "normal",
        })

    return rows


def build_rows_from_blockscout_internal(txns: list, eth_price: float) -> list:
    """Map Blockscout internal-transaction items onto the engine schema.

    The id is `tx_hash:internal:index` so a value-bearing internal call is
    not collapsed into the parent transaction by `deduplicate`, and so
    several internal calls in one transaction stay separate. Zero-value
    calls are dropped the same way as normal transactions, except a known
    mixer. A positive wei value is kept.
    """
    rows = []
    for tx in txns:
        if tx.get("success") is False or tx.get("error"):
            continue
        sender = ((tx.get("from") or {}).get("hash") or "").lower()
        receiver = ((tx.get("to") or {}).get("hash") or "").lower()
        if not receiver:
            created = tx.get("created_contract") or {}
            if isinstance(created, dict):
                receiver = (created.get("hash") or "").lower()
        if not sender or not receiver:
            continue
        try:
            value_wei = _parse_wei(tx.get("value", "0"))
        except (ValueError, TypeError):
            value_wei = 0
        if value_wei == 0 and sender not in KNOWN_MIXERS and receiver not in KNOWN_MIXERS:
            continue
        ts = _parse_timestamp(tx.get("timestamp", ""))
        if ts is None:
            continue
        amount_usd = (value_wei / 1e18) * eth_price
        is_contract = ((tx.get("to") or {}).get("is_contract", False))
        is_mixer = sender in KNOWN_MIXERS or receiver in KNOWN_MIXERS
        is_bridge = sender in KNOWN_BRIDGES or receiver in KNOWN_BRIDGES
        tx_hash = tx.get("transaction_hash") or tx.get("hash") or ""
        index = tx.get("index", "")
        rows.append({
            "id": f"{tx_hash}:internal:{index}" if tx_hash else "",
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": round(amount_usd, 2),
            "country": infer_country(sender),
            "timestamp": ts,
            "label": "BLOCKSCOUT",
            "sender_profile": classify_profile(sender, is_contract),
            "is_known_mixer": is_mixer,
            "is_bridge": is_bridge,
            "sender_tx_count": 0,
            "sender_avg_amount": 0.0,
            "sender_active_days": 0.0,
            "asset_type": "native",
            "token_contract": "",
            "token_symbol": "ETH",
            "token_amount_decimal": value_wei / 1e18,
            "transfer_kind": "internal",
        })
    return rows


def build_rows_from_blockscout_tokens(transfers: list) -> list:
    """Map Blockscout token-transfer items onto the engine schema.

    ERC-20 only. `id` includes the token contract and log index so several
    assets in one transaction stay as separate rows.
    """
    rows = []
    for tx in transfers:
        token = tx.get("token") or {}
        token_type = str(token.get("type") or "ERC-20").upper().replace("-", "")
        if token_type not in {"ERC20"}:
            continue
        sender = ((tx.get("from") or {}).get("hash") or "").lower()
        receiver = ((tx.get("to") or {}).get("hash") or "").lower()
        # Live eth.blockscout.com sends address_hash and transaction_hash.
        # Older fixtures and some other instances send address and tx_hash.
        contract = (token.get("address") or token.get("address_hash") or "").lower()
        if not sender or not receiver or not contract:
            continue
        total = tx.get("total") or {}
        try:
            decimals = int(token.get("decimals") or total.get("decimals") or 18)
            raw_amt = int(total.get("value") or 0)
        except (ValueError, TypeError):
            continue
        if raw_amt <= 0:
            continue
        token_amt = raw_amt / (10 ** decimals) if decimals >= 0 else float(raw_amt)
        symbol = str(token.get("symbol") or "").upper()
        rate = token.get("exchange_rate")
        try:
            usd = token_amt * float(rate) if rate not in (None, "") else 0.0
        except (TypeError, ValueError):
            usd = 0.0
        ts = _parse_timestamp(tx.get("timestamp", ""))
        if ts is None:
            continue
        tx_hash = tx.get("tx_hash") or tx.get("transaction_hash") or ""
        log_index = tx.get("log_index", "")
        is_mixer = sender in KNOWN_MIXERS or receiver in KNOWN_MIXERS
        is_bridge = sender in KNOWN_BRIDGES or receiver in KNOWN_BRIDGES
        rows.append({
            "id": f"{tx_hash}:{contract}:{log_index}" if tx_hash else "",
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": round(usd, 2),
            "country": infer_country(sender),
            "timestamp": ts,
            "label": "BLOCKSCOUT",
            "sender_profile": classify_profile(sender, False),
            "is_known_mixer": is_mixer,
            "is_bridge": is_bridge,
            "sender_tx_count": 0,
            "sender_avg_amount": 0.0,
            "sender_active_days": 0.0,
            "asset_type": "erc20",
            "token_contract": contract,
            "token_symbol": symbol,
            "token_amount_decimal": token_amt,
            "transfer_kind": "token",
        })
    return rows


def _coerce_timestamps(series: pd.Series) -> pd.Series:
    """Naive UTC timestamps so sort and the engine see one dtype.

    `utc=True` yields a timezone-aware dtype. Dropping the zone with
    `tz_convert(None)` keeps the UTC clock time and avoids a mix of
    aware and naive values, which pandas 3 rejects in some comparisons.
    """
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if getattr(parsed.dtype, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed


def _empty_stats(address: str, chain_id: int, eth_price: float, cap) -> dict:
    return {
        "address": address.lower(),
        "chain_id": chain_id,
        "eth_price_usd": eth_price,
        "item_cap": cap,
        "counters": {},
        "streams": {},
        "rows": {"normal": 0, "internal": 0, "token": 0, "total": 0},
        "token_rows_usd_zero": 0,
        "timestamp_min": None,
        "timestamp_max": None,
        "seed_touch_ratio": None,
    }


def fetch_and_build(
    address: str,
    chain_id: int = 1,
    limit: int | None = 300,
    output_path: str = "data/blockscout_transactions.csv",
    max_items: int | None = None,
) -> pd.DataFrame:
    """Full pipeline: address → Blockscout API → enriched DataFrame → CSV.

    `limit` is the per-stream item cap (normal, internal, and token).
    `None` walks every cursor page. `max_items`, when set, overrides
    `limit`. Fetch metadata is stored on `df.attrs["fetch_stats"]`,
    including whether each stream ended because the cursor ran out.
    """
    chain_name = CHAIN_NAMES.get(chain_id, f"Chain {chain_id}")
    cap = max_items if max_items is not None else limit
    print(f"\n{'='*60}")
    print(f"  AML Engine v11 — Blockscout Feed ({chain_name})")
    print(f"  Address: {address}")
    print(f"  Item cap per stream: {cap if cap is not None else 'none (all pages)'}")
    print(f"{'='*60}\n")

    eth_price = get_eth_price_usd()
    stats = _empty_stats(address, chain_id, eth_price, cap)
    stats["counters"] = fetch_blockscout_counters(address, chain_id)
    base_url = get_blockscout_url(chain_id)
    addr = address.lower()

    streams = {
        "normal": (
            f"{base_url}/addresses/{address}/transactions",
            None,
            build_rows_from_blockscout,
        ),
        "internal": (
            f"{base_url}/addresses/{address}/internal-transactions",
            {"include_zero_value": False},
            build_rows_from_blockscout_internal,
        ),
        "token": (
            f"{base_url}/addresses/{address}/token-transfers",
            None,
            build_rows_from_blockscout_tokens,
        ),
    }
    rows: list = []
    for name, (url, params, builder) in streams.items():
        raw, stream_stats = paginate_blockscout(url, cap, params)
        stats["streams"][name] = stream_stats
        state = (
            "truncated" if stream_stats["truncated"]
            else ("complete" if stream_stats["complete"] else "partial")
        )
        print(f"[FETCH] {addr[:10]}... {name}: {stream_stats['fetched']} items, {state}")
        if not raw:
            continue
        if name == "token":
            built = builder(raw)
        else:
            built = builder(raw, eth_price)
        stats["rows"][name] = len(built)
        rows.extend(built)

    rows = deduplicate(rows)
    stats["rows"]["total"] = len(rows)

    if not rows:
        print("[ERROR] No valid transactions after processing.")
        df = pd.DataFrame()
        df.attrs["fetch_stats"] = stats
        return df

    df = pd.DataFrame(rows)
    df["timestamp"] = _coerce_timestamps(df["timestamp"])
    dropped_ts = int(df["timestamp"].isna().sum())
    if dropped_ts:
        print(f"[FETCH] Dropped {dropped_ts} rows with unparseable timestamps")
        df = df.dropna(subset=["timestamp"])
    stats["rows"]["total"] = len(df)
    if "transfer_kind" in df.columns:
        for kind in ("normal", "internal", "token"):
            stats["rows"][kind] = int((df["transfer_kind"] == kind).sum())
    if len(df) and "transfer_kind" in df.columns:
        token_rows = df["transfer_kind"] == "token"
        stats["token_rows_usd_zero"] = int((token_rows & (df["amount"] == 0)).sum())
    df = enrich_sender_stats(df)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if len(df):
        stats["timestamp_min"] = str(df["timestamp"].iloc[0])
        stats["timestamp_max"] = str(df["timestamp"].iloc[-1])
        touched = (df["sender_id"].str.lower() == addr) | (df["receiver_id"].str.lower() == addr)
        stats["seed_touch_ratio"] = float(touched.mean())
    df.attrs["fetch_stats"] = stats

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\n{'='*60}")
    print(f"  Saved → {output_path}")
    print(f"  Transactions: {len(df)}")
    print(f"  Unique senders: {df['sender_id'].nunique()}")
    print(f"  Unique receivers: {df['receiver_id'].nunique()}")
    if len(df) > 0:
        print(f"  Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
        print(f"  Amount range: ${df['amount'].min():,.2f} → ${df['amount'].max():,.2f}")
    print(f"{'='*60}\n")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Fetch transactions from Blockscout API for AML engine v11"
    )
    parser.add_argument("--address", type=str, required=True, help="Blockchain address to investigate")
    parser.add_argument("--chain", type=int, default=1, help=f"Chain ID (default: 1). Supported: {list(CHAIN_NAMES.keys())}")
    parser.add_argument("--limit", type=int, default=300, help="Max transactions to fetch (default: 300)")
    parser.add_argument("--output", type=str, default="data/blockscout_transactions.csv", help="Output CSV path")
    args = parser.parse_args()

    df = fetch_and_build(
        address=args.address,
        chain_id=args.chain,
        limit=args.limit,
        output_path=args.output,
    )

    if df.empty:
        sys.exit(1)

    # Auto-run engine
    print("[ENGINE] Running AML engine v11 on Blockscout data...\n")
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "engine/engine_v11_blockchain.py", "--input", args.output],
            capture_output=False,
        )
    except Exception as e:
        print(f"[ENGINE] Could not auto-run: {e}")
        print(f"[ENGINE] Run manually: python engine/engine_v11_blockchain.py --input {args.output}")


if __name__ == "__main__":
    main()
