"""Blockscout pagination and the monitor's fetch swap.

HTTP is mocked. Nothing here calls Blockscout or Etherscan.
"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta

import pandas as pd
import pytest

SEED = "0x" + "ab" * 20
OTHER = "0x" + "cd" * 20
MIXER = "0x12d66f87a04a9e220c9d35925b72aca3ca8c78e2"
USDC = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"


class _Resp:
    def __init__(self, status, payload, headers=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload


def _page(items, nxt):
    return _Resp(200, {"items": items, "next_page_params": nxt})


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr("scripts.blockscout_fetcher.time.sleep", lambda *_a, **_k: None)
    monkeypatch.setattr("scripts.monitor.time.sleep", lambda *_a, **_k: None)


def test_pagination_walks_every_cursor_past_the_old_200_cap(monkeypatch, no_sleep):
    from scripts.blockscout_fetcher import paginate_blockscout

    calls = []

    def handler(url, params):
        calls.append(dict(params or {}))
        page = int((params or {}).get("page", 0))
        items = [{"hash": f"0x{page:02d}{n:02d}", "value": "1"} for n in range(50)]
        nxt = None if page >= 4 else {"page": page + 1}
        return _page(items, nxt)

    monkeypatch.setattr("scripts.blockscout_fetcher._http_get", handler)
    items, stats = paginate_blockscout("https://eth.blockscout.com/api/v2/addresses/x/transactions", None)
    assert len(items) == 250
    assert len(calls) == 5
    assert stats["complete"] is True
    assert stats["truncated"] is False
    assert stats["pages"] == 5


def test_item_cap_stops_early_and_marks_truncated(monkeypatch, no_sleep):
    from scripts.blockscout_fetcher import paginate_blockscout

    def handler(url, params):
        page = int((params or {}).get("page", 0))
        items = [{"hash": f"0x{page:02d}{n:02d}"} for n in range(50)]
        return _page(items, {"page": page + 1})

    monkeypatch.setattr("scripts.blockscout_fetcher._http_get", handler)
    items, stats = paginate_blockscout("https://eth.blockscout.com/api/v2/x", 80)
    assert len(items) == 80
    assert stats["truncated"] is True
    assert stats["complete"] is False


def test_internal_request_drops_zero_value_at_the_api_and_sends_a_user_agent(monkeypatch, no_sleep):
    import scripts.blockscout_fetcher as fetcher

    captured = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["headers"] = headers
        return _page([], None)

    monkeypatch.setattr(fetcher.requests, "get", fake_get)
    fetcher.fetch_blockscout_internal_transactions(SEED, limit=10)
    assert captured["url"].endswith("/internal-transactions")
    assert captured["params"]["include_zero_value"] == "false"
    assert "python-requests" not in captured["headers"]["User-Agent"].lower()
    assert "aml-detection-engine" in captured["headers"]["User-Agent"]


def test_transient_500_is_retried(monkeypatch, no_sleep):
    import scripts.blockscout_fetcher as fetcher

    calls = {"n": 0}

    def fake_get(url, params=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp(500, {"message": "nope"})
        return _page([{"hash": "0xok", "value": "1"}], None)

    monkeypatch.setattr(fetcher.requests, "get", fake_get)
    items = fetcher.fetch_blockscout_transactions(SEED, limit=10)
    assert calls["n"] == 2
    assert len(items) == 1


def test_internal_value_is_kept_and_zero_value_calls_are_not(monkeypatch, no_sleep, tmp_path):
    import scripts.blockscout_fetcher as fetcher

    monkeypatch.setattr(fetcher, "get_eth_price_usd", lambda: 2000.0)
    monkeypatch.setattr(fetcher, "fetch_blockscout_counters", lambda *a, **k: {
        "transactions_count": "3",
        "token_transfers_count": "1",
    })

    normal = [
        {
            "hash": "0xnew",
            "value": {"value": "2000000000000000000"},
            "status": "ok",
            "timestamp": "2024-01-01T00:00:00.000000Z",
            "from": {"hash": SEED, "is_contract": False},
            "to": {"hash": OTHER, "is_contract": False},
        },
        {
            "hash": "0xold",
            "value": "1000000000000000000",
            "status": "ok",
            "timestamp": "2020-01-01T00:00:00.000000Z",
            "from": {"hash": SEED, "is_contract": False},
            "to": {"hash": OTHER, "is_contract": False},
        },
        {
            "hash": "0xzero",
            "value": "0",
            "status": "ok",
            "timestamp": "2022-06-01T00:00:00.000000Z",
            "from": {"hash": SEED, "is_contract": False},
            "to": {"hash": OTHER, "is_contract": False},
        },
    ]
    internal = [
        {
            "transaction_hash": "0xint",
            "index": 4,
            "value": "500000000000000000",
            "success": True,
            "error": None,
            "timestamp": "2021-01-01T00:00:00.000000Z",
            "from": {"hash": OTHER, "is_contract": True},
            "to": {"hash": SEED, "is_contract": False},
            "type": "call",
        },
        {
            "transaction_hash": "0xintzero",
            "index": 1,
            "value": "0",
            "success": True,
            "timestamp": "2021-06-01T00:00:00.000000Z",
            "from": {"hash": SEED},
            "to": {"hash": OTHER},
        },
        {
            "transaction_hash": "0xmixer",
            "index": 0,
            "value": "0",
            "success": True,
            "timestamp": "2022-01-01T00:00:00.000000Z",
            "from": {"hash": MIXER},
            "to": {"hash": SEED},
        },
    ]
    tokens = [
        {
            "from": {"hash": SEED},
            "to": {"hash": OTHER},
            "tx_hash": "0xtok",
            "log_index": 2,
            "timestamp": "2023-01-01T00:00:00.000000Z",
            "token": {
                "address": USDC,
                "symbol": "USDC",
                "decimals": "6",
                "type": "ERC-20",
                "exchange_rate": "1",
            },
            "total": {"decimals": "6", "value": "25000000"},
        }
    ]
    payloads = {
        "transactions": normal,
        "internal-transactions": internal,
        "token-transfers": tokens,
        "counters": {"transactions_count": "3"},
    }

    def handler(url, params):
        kind = url.rstrip("/").rsplit("/", 1)[-1]
        return _page(payloads[kind], None)

    monkeypatch.setattr(fetcher, "_http_get", handler)
    df = fetcher.fetch_and_build(
        address=SEED,
        chain_id=1,
        limit=None,
        max_items=None,
        output_path=str(tmp_path / "out.csv"),
    )
    assert list(df["transfer_kind"]) == ["normal", "internal", "internal", "token", "normal"]
    assert list(df["timestamp"]) == sorted(df["timestamp"])
    assert str(df["timestamp"].dtype).startswith("datetime64")
    assert getattr(df["timestamp"].dtype, "tz", None) is None
    assert df["id"].tolist()[1] == "0xint:internal:4"
    assert "0xzero" not in set(df["id"])
    assert "0xintzero" not in set(df["id"])
    assert "0xmixer:internal:0" in set(df["id"])
    # Nested wei was not parsed as zero. 2 ETH * $2000.
    assert float(df.loc[df["id"] == "0xnew", "amount"].iloc[0]) == 4000.0
    # 0.5 ETH internal * $2000.
    assert float(df.loc[df["id"] == "0xint:internal:4", "amount"].iloc[0]) == 1000.0
    assert set(df.columns) >= {
        "sender_id", "receiver_id", "amount", "timestamp", "country",
        "is_known_mixer", "is_bridge", "asset_type",
    }
    stats = df.attrs["fetch_stats"]
    assert stats["rows"]["internal"] == 2
    assert stats["rows"]["token"] == 1
    assert stats["streams"]["normal"]["complete"] is True
    assert stats["seed_touch_ratio"] == 1.0


def test_live_token_payload_uses_address_hash_and_transaction_hash():
    """eth.blockscout.com does not send token.address or tx_hash.

    Those names are what the older fixture used. Without the live names,
    every token transfer is dropped before scoring.
    """
    from scripts.blockscout_fetcher import build_rows_from_blockscout_tokens

    rows = build_rows_from_blockscout_tokens([{
        "from": {"hash": SEED},
        "to": {"hash": OTHER},
        "tx_hash": None,
        "transaction_hash": "0xlive",
        "log_index": 7,
        "timestamp": "2024-06-01T12:00:00.000000Z",
        "token": {
            "address_hash": USDC,
            "symbol": "USDC",
            "decimals": "6",
            "type": "ERC-20",
            "exchange_rate": "1.0",
        },
        "total": {"decimals": "6", "value": "5000000"},
    }])
    assert len(rows) == 1
    assert rows[0]["token_contract"] == USDC
    assert rows[0]["id"] == f"0xlive:{USDC}:7"
    assert rows[0]["amount"] == 5.0
    assert rows[0]["transfer_kind"] == "token"


def test_created_contract_is_the_receiver_when_to_is_missing():
    from scripts.blockscout_fetcher import build_rows_from_blockscout_internal

    rows = build_rows_from_blockscout_internal(
        [{
            "transaction_hash": "0xcreate",
            "index": 0,
            "value": "1000000000000000000",
            "success": True,
            "timestamp": "2024-05-01T00:00:00Z",
            "from": {"hash": SEED},
            "to": None,
            "created_contract": {"hash": OTHER},
        }],
        eth_price=1000.0,
    )
    assert len(rows) == 1
    assert rows[0]["receiver_id"] == OTHER
    assert rows[0]["amount"] == 1000.0


def test_failed_internal_is_dropped():
    from scripts.blockscout_fetcher import build_rows_from_blockscout_internal

    rows = build_rows_from_blockscout_internal(
        [{
            "transaction_hash": "0xfail",
            "index": 2,
            "value": "1000000000000000000",
            "success": False,
            "error": "Reverted",
            "timestamp": "2024-05-01T00:00:00Z",
            "from": {"hash": SEED},
            "to": {"hash": OTHER},
        }],
        eth_price=1000.0,
    )
    assert rows == []


def test_peel_chain_ignores_a_zero_priced_row_instead_of_raising():
    from engine_v11_blockchain import CONFIG, detect_peel_chain

    start = datetime(2024, 6, 1, 12, 0, 0)
    sender = "0x" + "11" * 20
    mid = "0x" + "22" * 20
    dest = "0x" + "33" * 20
    df = pd.DataFrame([
        {"sender_id": sender, "receiver_id": mid, "amount": 0.0, "timestamp": start},
        {
            "sender_id": mid,
            "receiver_id": dest,
            "amount": 10.0,
            "timestamp": start + timedelta(minutes=5),
        },
    ])
    out = detect_peel_chain(df, CONFIG)
    assert int(out["peel_flag"].sum()) == 0


def test_monitor_uses_blockscout_for_every_address_and_dry_run_skips_the_watchlist(monkeypatch, no_sleep, tmp_path):
    import scripts.monitor as mon

    assert "fetch_live_data" not in inspect.getsource(mon)
    assert "ETHERSCAN_API_KEY" not in inspect.getsource(mon)
    assert "expand_hops=True" not in inspect.getsource(mon.monitor_watchlist)

    calls = []

    def fake_fetch(address, chain_id, limit, output_path, max_items=None):
        calls.append({"limit": limit, "max_items": max_items, "chain_id": chain_id})
        frame = pd.DataFrame([{
            "id": "1",
            "sender_id": address.lower(),
            "receiver_id": OTHER,
            "amount": 5.0,
            "country": "UNKNOWN",
            "timestamp": datetime(2024, 1, 2),
            "label": "BLOCKSCOUT",
            "sender_profile": "PERSONAL_LIKE",
            "is_known_mixer": False,
            "is_bridge": False,
            "sender_tx_count": 2,
            "sender_avg_amount": 5.0,
            "sender_active_days": 3.0,
            "asset_type": "native",
            "token_contract": "",
            "token_symbol": "ETH",
            "token_amount_decimal": 0.01,
            "transfer_kind": "normal",
        }])
        frame.attrs["fetch_stats"] = {
            "counters": {"transactions_count": "1"},
            "streams": {
                "normal": {"fetched": 1, "pages": 1, "truncated": False, "complete": True, "errors": 0},
                "internal": {"fetched": 0, "pages": 1, "truncated": False, "complete": True, "errors": 0},
                "token": {"fetched": 0, "pages": 1, "truncated": False, "complete": True, "errors": 0},
            },
            "rows": {"normal": 1, "internal": 0, "token": 0, "total": 1},
            "token_rows_usd_zero": 0,
            "timestamp_min": "2024-01-02 00:00:00",
            "timestamp_max": "2024-01-02 00:00:00",
            "eth_price_usd": 2000.0,
            "seed_touch_ratio": 1.0,
        }
        return frame

    saved = []
    monkeypatch.setattr(mon, "blockscout_fetch", fake_fetch)
    monkeypatch.setattr(mon, "save_watchlist", lambda cfg: saved.append(True))
    monkeypatch.setattr(mon, "ROOT", str(tmp_path))
    monkeypatch.setattr(
        mon,
        "run_engine_on_df",
        lambda frame, threshold=0.7: frame.assign(risk_score=10, risk_level="LOW", peel_flag=False, peel_chain=""),
    )
    config = {
        "addresses": [{
            "address": SEED,
            "label": "Example",
            "chain": 1,
            "source": "etherscan",
        }],
        "alert_threshold": 0.7,
        "output_dir": "out",
    }
    mon.monitor_watchlist(config, dry_run=True)
    assert calls == [{"limit": None, "max_items": mon.BLOCKSCOUT_ITEM_CAP, "chain_id": 1}]
    assert saved == []
    report = (tmp_path / "out" / f"alert-{mon.DATE_STR}.md").read_text(encoding="utf-8")
    assert "TEST DRY RUN" in report
    assert "peel_chain" in report
    assert "Source:** blockscout" in report
    assert "etherscan" in report

    mon.monitor_watchlist(config, dry_run=False)
    assert saved == [True]
