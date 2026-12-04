"""
monitor.py — Scheduled AML Monitoring Pipeline
================================================
Fetches each watchlist address from Blockscout's public API (no API key),
scores the rows, and writes an alert report under data/monitoring/.

Graph expansion is not used. Each address endpoint returns that address's
own normal transactions, internal ETH transfers, and token transfers.
Pagination follows next_page_params. A per-stream item cap stops addresses
whose history is hundreds of thousands of rows.

The script does not push to git and does not send notifications. The
workflow's "Commit alerts" step is separate. `--dry-run` (or
AML_MONITOR_DRY_RUN=1) still writes the report inside the working tree
and does not update config/watchlist.json.

Usage:
  python scripts/monitor.py                    # Run full watchlist
  python scripts/monitor.py --dry-run          # Same fetch and score, no watchlist write
  python scripts/monitor.py --address 0xABC    # Single address check
  python scripts/monitor.py --status           # Show last run status
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import pandas as pd

# Fix Windows console encoding without replacing the stream object.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

# Add parent dir for imports
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engine"))

from scripts.blockscout_fetcher import fetch_and_build as blockscout_fetch

NOW = datetime.now()
DATE_STR = NOW.strftime("%Y-%m-%d")
TIME_STR = NOW.strftime("%Y-%m-%d %H:%M:%S")

CONFIG_PATH = os.path.join(ROOT, "config", "watchlist.json")
MONITORING_DIR = os.path.join(ROOT, "data", "monitoring")

# Per stream (normal, internal, token), not per address. Pagination still
# walks every cursor until this many items or until next_page_params is
# null. 10_000 is 200 pages of 50. Ronin's full history fits. The
# structuring address (~973k txs) and the watchlist's "Bitfinex" address
# (Blockscout tags it as Aave V1 Lending Pool Core, ~484k token transfers)
# do not, and an uncapped pull does not fit a monitor cycle.
BLOCKSCOUT_ITEM_CAP = 10_000

RULE_FLAGS = (
    ("layering_flag", "layering"),
    ("mixer_flag", "mixer_touch"),
    ("bridge_flag", "bridge_hops"),
    ("peel_flag", "peel_chain"),
    ("novel_dump_flag", "novel_wallet_dump"),
    ("conc_inflow_flag", "concentrated_inflow"),
    ("ofac_flag", "ofac_hit"),
    ("flash_flag", "flash_loan_burst"),
    ("burst_flag", "coordinated_burst"),
    ("dormant_flag", "dormant_activation"),
    ("wash_flag", "wash_cycle"),
    ("smurf_flag", "smurfing"),
    ("exit_rush_flag", "exit_rush"),
    ("rapid_flag", "rapid_succession"),
    ("high_risk_country_flag", "high_risk_country"),
    ("ex_avoid_flag", "exchange_avoidance"),
    ("deep_peel_flag", "layering_deep"),
    ("phish_flag", "phish_hit"),
    ("tranching_flag", "sub_threshold_tranching"),
    ("cadence_flag", "machine_cadence"),
    ("sybil_flag", "sybil_fan_in"),
    ("drainer_flag", "drainer_signature"),
)


def load_watchlist() -> dict:
    if not os.path.exists(CONFIG_PATH):
        print(f"[ERROR] Watchlist not found: {CONFIG_PATH}")
        sys.exit(1)
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_watchlist(config: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def run_engine_on_df(df: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    """Score a DataFrame with the detectors the daily monitor runs.

    Calls 22 of the 23 detect_* functions, then score_transactions.
    detect_phish_hit loads the phishing and no-KYC offramp feeds itself.
    detect_drainer_signature runs when asset_type is present. The fetchers
    add that column on native rows and on ERC-20 transfers.
    detect_address_poisoning is not called.
    """
    from engine_v11_blockchain import (
        CONFIG,
        compute_features,
        detect_bridge_hops,
        detect_concentrated_inflow,
        detect_coordinated_burst,
        detect_dormant_activation,
        detect_drainer_signature,
        detect_exchange_avoidance,
        detect_exit_rush,
        detect_flash_loan_burst,
        detect_high_risk_country,
        detect_layering,
        detect_layering_deep,
        detect_machine_cadence,
        detect_mixer_touch,
        detect_novel_wallet_dump,
        detect_ofac_hit,
        detect_peel_chain,
        detect_phish_hit,
        detect_rapid_succession,
        detect_smurfing,
        detect_sub_threshold_tranching,
        detect_sybil_fan_in,
        detect_wash_cycle,
        risk_level,
        score_transactions,
    )

    cfg = {**CONFIG, "alert_threshold": int(threshold * 100)}

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ["is_known_mixer", "is_bridge"]:
        if col not in df.columns:
            df[col] = False

    df = compute_features(df, cfg)
    df, _ = detect_layering(df, cfg)
    df = detect_mixer_touch(df, cfg)
    df = detect_bridge_hops(df, cfg)
    df = detect_peel_chain(df, cfg)
    df = detect_novel_wallet_dump(df, cfg)
    df = detect_concentrated_inflow(df, cfg)
    df = detect_ofac_hit(df, cfg)
    df = detect_flash_loan_burst(df, cfg)
    df = detect_coordinated_burst(df, cfg)
    df = detect_dormant_activation(df, cfg)
    df = detect_wash_cycle(df, cfg)
    df = detect_smurfing(df, cfg)
    df = detect_exit_rush(df, cfg)
    df = detect_rapid_succession(df, cfg)
    df = detect_high_risk_country(df, cfg)
    df = detect_exchange_avoidance(df, cfg)
    df = detect_layering_deep(df, cfg)
    df = detect_phish_hit(df, cfg)
    df = detect_sub_threshold_tranching(df, cfg)
    df = detect_machine_cadence(df, cfg)
    df = detect_sybil_fan_in(df, cfg)
    df = detect_drainer_signature(df, cfg)
    df = score_transactions(df, cfg)
    df["risk_level"] = df["risk_score"].apply(risk_level)

    return df


def _seed_graph(df: pd.DataFrame, seed: str) -> dict:
    """How far a forward path can go inside this address's own rows.

    Classic peel_chain needs three transfers (A→B, B→C, C→D). Those edges
    are present only when each hop's sender and receiver both appear in
    this address's history. `path_of_3_edges` is that structural check,
    without the amount or time rules.
    """
    if df is None or df.empty:
        return {
            "intermediaries": 0,
            "path_of_3_edges": False,
            "search_capped": False,
        }
    seed = seed.lower()
    senders = df["sender_id"].astype(str).str.lower()
    receivers = df["receiver_id"].astype(str).str.lower()
    adj: dict[str, set[str]] = {}
    for sender, receiver in zip(senders, receivers, strict=True):
        adj.setdefault(sender, set()).add(receiver)
    intermediaries = (set(adj) & set(receivers)) - {seed}
    found = False
    checks = 0
    capped = False
    for tos in adj.values():
        for receiver in tos:
            checks += 1
            if checks > 200_000:
                capped = True
                break
            mids = adj.get(receiver)
            if not mids:
                continue
            for nxt in mids:
                checks += 1
                if checks > 200_000:
                    capped = True
                    break
                if adj.get(nxt):
                    found = True
                    break
            if found or capped:
                break
        if found or capped:
            break
    return {
        "intermediaries": len(intermediaries),
        "path_of_3_edges": found,
        "search_capped": capped,
    }


def _fmt_stream(stats: dict, name: str) -> str:
    stream = (stats.get("streams") or {}).get(name) or {}
    if not stream:
        return "not run"
    if stream.get("truncated"):
        state = "truncated at cap"
    elif stream.get("complete"):
        state = "complete"
    else:
        state = "partial"
    errors = stream.get("errors") or 0
    err = f", errors {errors}" if errors else ""
    return f"{stream.get('fetched', 0)} raw / {stream.get('pages', 0)} pages ({state}{err})"


def generate_alert_report(results: list, threshold: float, dry_run: bool = False) -> str:
    """Generate human-readable alert report from monitoring results."""
    report = f"# AML Monitoring Alert Report — {DATE_STR}\n\n"
    if dry_run:
        report += (
            "**TEST DRY RUN.** Blockscout public API, no API key. "
            "Watchlist timestamps were not updated. This process does not "
            "push to git and does not send notifications.\n\n"
        )
    report += f"**Run time:** {TIME_STR}\n"
    report += f"**Alert threshold:** {threshold}\n"
    report += "**Fetch:** Blockscout `/api/v2` (normal, internal, token). `expand_hops` is not used.\n"
    report += f"**Item cap per stream:** {BLOCKSCOUT_ITEM_CAP}\n\n"
    report += "---\n\n"

    total_alerts = 0
    total_txns = 0

    for entry in results:
        label = entry["label"]
        address = entry["address"]
        source = entry["source"]
        df = entry.get("df")
        error = entry.get("error")

        stats = entry.get("fetch_stats") or {}
        graph = entry.get("graph") or {}

        report += f"## {label}\n"
        report += f"**Address:** `{address}`\n"
        report += f"**Source:** {source}\n"
        if entry.get("watchlist_source"):
            report += f"**Watchlist source field:** {entry['watchlist_source']}\n"
        if stats:
            counters = stats.get("counters") or {}
            report += f"**On-chain counters:** `{counters}`\n"
            report += f"**Normal txs:** {_fmt_stream(stats, 'normal')}\n"
            report += f"**Internal transfers:** {_fmt_stream(stats, 'internal')}\n"
            report += f"**Token transfers:** {_fmt_stream(stats, 'token')}\n"
            rows = stats.get("rows") or {}
            report += (
                f"**Rows after filters:** {rows.get('total', 0)} "
                f"(normal {rows.get('normal', 0)}, internal {rows.get('internal', 0)}, "
                f"token {rows.get('token', 0)}; token rows at $0: {stats.get('token_rows_usd_zero', 0)})\n"
            )
            report += f"**Date range:** {stats.get('timestamp_min')} → {stats.get('timestamp_max')}\n"
            report += f"**ETH price used:** {stats.get('eth_price_usd')}\n"
            report += f"**Seed-touch ratio:** {stats.get('seed_touch_ratio')}\n"
        if graph:
            report += (
                f"**Graph:** intermediaries that both send and receive in this frame: "
                f"{graph.get('intermediaries')}; a 3-edge forward path exists: "
                f"{graph.get('path_of_3_edges')}"
            )
            if graph.get("search_capped"):
                report += " (search capped)"
            report += "\n"

        if error:
            report += f"**Status:** Error — {error}\n\n---\n\n"
            continue

        if df is None or df.empty:
            report += "**Status:** No transactions found\n\n---\n\n"
            continue

        n_total = len(df)
        total_txns += n_total

        # Filter alerts
        score_threshold = int(threshold * 100)
        alerts = df[df["risk_score"] >= score_threshold] if "risk_score" in df.columns else pd.DataFrame()
        n_alerts = len(alerts)
        total_alerts += n_alerts

        report += f"**Transactions scanned:** {n_total}\n"
        report += f"**Alerts triggered:** {n_alerts}\n"
        if "risk_score" in df.columns and n_total:
            report += (
                f"**Score range:** {int(df['risk_score'].min())}–{int(df['risk_score'].max())} "
                f"(median {float(df['risk_score'].median()):.0f})\n"
            )
        report += "\n**Rules fired (row counts):**\n\n"
        for col, name in RULE_FLAGS:
            count = int(df[col].fillna(False).astype(bool).sum()) if col in df.columns else 0
            if count or name in {"peel_chain", "layering_deep"}:
                report += f"- `{name}`: {count}\n"
        report += "\n"

        if n_alerts > 0:
            # Risk breakdown
            for level in ["CRITICAL", "HIGH", "MEDIUM"]:
                count = len(alerts[alerts["risk_level"] == level]) if "risk_level" in alerts.columns else 0
                if count > 0:
                    emoji = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡"}.get(level, "")
                    report += f"- {emoji} **{level}:** {count} transaction(s)\n"

            report += "\n### Top Alerts\n\n"

            # Show top 5 alerts
            top = alerts.nlargest(5, "risk_score")
            for _, row in top.iterrows():
                score = int(row.get("risk_score", 0))
                level = row.get("risk_level", "UNKNOWN")
                amount = row.get("amount", 0)
                reasons = row.get("reasons", "")
                sender = str(row.get("sender_id", ""))[:20]
                receiver = str(row.get("receiver_id", ""))[:20]

                report += f"- **Score {score} ({level})** — ${amount:,.0f}\n"
                report += f"  - Sender: `{sender}...`\n"
                report += f"  - Receiver: `{receiver}...`\n"
                if reasons:
                    signals = [s.strip() for s in str(reasons).split(";") if s.strip() and not s.strip().startswith("profile_")]
                    if signals:
                        report += f"  - Signals: {', '.join(signals[:5])}\n"
                report += "\n"

        peel_count = int(df["peel_flag"].fillna(False).astype(bool).sum()) if "peel_flag" in df.columns else 0
        report += f"### peel_chain\n\nRows flagged: {peel_count}\n\n"
        if peel_count:
            shown = 0
            flagged = df[df["peel_flag"].astype(bool)]
            for chain, group in flagged.groupby(flagged["peel_chain"].astype(str)):
                report += f"Chain `{chain}`\n\n"
                ordered = group.sort_values("timestamp")
                for _, row in ordered.iterrows():
                    kind = row.get("transfer_kind", "")
                    symbol = row.get("token_symbol", "")
                    report += (
                        f"- {row.get('timestamp')} {kind} {symbol} "
                        f"`{row.get('sender_id')}` → `{row.get('receiver_id')}` "
                        f"${float(row.get('amount', 0)):,.2f}\n"
                    )
                report += "\n"
                shown += 1
                if shown >= 20:
                    report += "Further peel chains omitted.\n\n"
                    break
        report += "---\n\n"

    # Summary
    report += "## Summary\n\n"
    report += f"- **Addresses monitored:** {len(results)}\n"
    report += f"- **Total transactions scanned:** {total_txns}\n"
    report += f"- **Total alerts:** {total_alerts}\n"
    report += f"- **Report generated:** {TIME_STR}\n"

    return report


def monitor_watchlist(config: dict, api_key: str = "", dry_run: bool = False) -> list:
    """Run monitoring on all addresses in the watchlist.

    Every address is fetched from Blockscout. `api_key` is ignored. The
    Etherscan path, including `expand_hops`, is not called. `dry_run`
    skips the watchlist timestamp write. The alert markdown is still
    written under the configured output directory.
    """
    del api_key  # The Blockscout public API does not use a key.
    addresses = config.get("addresses", [])
    threshold = config.get("alert_threshold", 0.7)
    output_dir = config.get("output_dir", "data/monitoring/")

    os.makedirs(os.path.join(ROOT, output_dir), exist_ok=True)

    results = []

    for entry in addresses:
        address = entry["address"]
        label = entry.get("label", address[:10])
        chain = entry.get("chain", 1)
        watchlist_source = entry.get("source", "etherscan")

        print(f"\n{'─'*50}")
        print(f"  Monitoring: {label}")
        print(f"  Address: {address}")
        print(f"  Fetch: blockscout (chain {chain}), watchlist source was {watchlist_source}")
        print("  expand_hops: disabled")
        print(f"{'─'*50}")

        try:
            csv_path = os.path.join(ROOT, output_dir, f"{label.replace(' ', '_')}_{DATE_STR}.csv")
            df = blockscout_fetch(
                address=address,
                chain_id=chain,
                limit=None,
                max_items=BLOCKSCOUT_ITEM_CAP,
                output_path=csv_path,
            )
            fetch_stats = {}
            if df is not None:
                fetch_stats = dict(getattr(df, "attrs", {}).get("fetch_stats") or {})

            if df is not None and not df.empty:
                scored_df = run_engine_on_df(df.copy(), threshold)
                # copy() keeps columns; attrs are not required after this.
                results.append({
                    "label": label,
                    "address": address,
                    "source": "blockscout",
                    "watchlist_source": watchlist_source,
                    "df": scored_df,
                    "fetch_stats": fetch_stats,
                    "graph": _seed_graph(scored_df, address),
                })
            else:
                results.append({
                    "label": label,
                    "address": address,
                    "source": "blockscout",
                    "watchlist_source": watchlist_source,
                    "df": None,
                    "fetch_stats": fetch_stats,
                    "graph": {},
                })

        except Exception as e:
            print(f"[ERROR] {label}: {e}")
            results.append({
                "label": label,
                "address": address,
                "source": "blockscout",
                "watchlist_source": watchlist_source,
                "error": str(e),
            })

        # Update last_checked
        if "last_checked" not in config:
            config["last_checked"] = {}
        config["last_checked"][address] = TIME_STR

        time.sleep(1)  # Rate limit buffer

    if dry_run:
        print("[DRY-RUN] config/watchlist.json was not updated.")
        print("[DRY-RUN] No git push and no notification. The workflow commit step is not part of this script.")
    else:
        save_watchlist(config)

    # Generate report
    report = generate_alert_report(results, threshold, dry_run=dry_run)
    report_path = os.path.join(ROOT, output_dir, f"alert-{DATE_STR}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n{'='*60}")
    print(f"  Alert report saved → {report_path}")
    print(f"  Addresses monitored: {len(results)}")
    print(f"{'='*60}\n")

    return results


def print_status(config: dict):
    """Print last monitoring run status."""
    print(f"\n{'='*50}")
    print("AML MONITOR — Status")
    print(f"{'='*50}")

    addresses = config.get("addresses", [])
    last_checked = config.get("last_checked", {})

    for entry in addresses:
        addr = entry["address"]
        label = entry.get("label", addr[:10])
        source = entry.get("source", "etherscan")
        last = last_checked.get(addr, "never")
        print(f"\n  {label}")
        print(f"    Address: {addr[:20]}...")
        print(f"    Source: {source}")
        print(f"    Last checked: {last}")

    print(f"\n{'='*50}")


def _env_dry_run() -> bool:
    return os.environ.get("AML_MONITOR_DRY_RUN", "").strip().lower() in {"1", "true", "yes"}


def main():
    parser = argparse.ArgumentParser(description="AML Monitoring Pipeline")
    parser.add_argument("--address", type=str, help="Single address to check (bypasses watchlist)")
    parser.add_argument("--status", action="store_true", help="Show last run status")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Fetch and score, write the alert report in the working tree, "
            "and do not update watchlist.json. Also enabled by AML_MONITOR_DRY_RUN=1. "
            "This script never pushes or sends notifications."
        ),
    )
    args = parser.parse_args()

    config = load_watchlist()

    if args.status:
        print_status(config)
        return

    if args.address:
        # Single address mode
        config["addresses"] = [{
            "address": args.address,
            "label": f"Manual_{args.address[:10]}",
            "chain": 1,
            "source": "blockscout",
        }]

    monitor_watchlist(config, dry_run=args.dry_run or _env_dry_run())


if __name__ == "__main__":
    main()
