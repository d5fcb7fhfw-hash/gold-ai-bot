# -*- coding: utf-8 -*-
import datetime
import hashlib
import json
import os
import sqlite3
import uuid
from typing import Any, Dict, List, Optional
from data.normalizer import parse_timestamp_utc, session_label_utc
from storage.migrations import apply_migrations, get_connection

MIGRATOR_VERSION = "v4.3-to-v5.0-1.0"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TradeRepository:
    def __init__(self, db_path: str):
        self.db_path = db_path
        apply_migrations(db_path)

    def _conn(self) -> sqlite3.Connection:
        return get_connection(self.db_path)

    def upsert_trade(self, trade: Dict[str, Any], events: Optional[List[Dict[str, Any]]] = None) -> None:
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO trades (
                        trade_id, source_system, source_trade_id, symbol, strategy, strategy_version,
                        direction, grade, regime, session, entry_type, entry_signal_at, entry_filled_at,
                        entry_price, initial_sl, initial_tp, initial_risk_price, quantity, contract_size,
                        account_currency, status, exit_time, realized_net_r, realized_net_pnl,
                        mae_r, mfe_r, mfe_capture_ratio, giveback_r, ambiguity_flags_json, metadata_json,
                        created_at, updated_at
                    ) VALUES (
                        :trade_id, :source_system, :source_trade_id, :symbol, :strategy, :strategy_version,
                        :direction, :grade, :regime, :session, :entry_type, :entry_signal_at, :entry_filled_at,
                        :entry_price, :initial_sl, :initial_tp, :initial_risk_price, :quantity, :contract_size,
                        :account_currency, :status, :exit_time, :realized_net_r, :realized_net_pnl,
                        :mae_r, :mfe_r, :mfe_capture_ratio, :giveback_r, :ambiguity_flags_json, :metadata_json,
                        :created_at, :updated_at
                    )
                    ON CONFLICT(source_system, source_trade_id) DO UPDATE SET
                        status=excluded.status,
                        exit_time=excluded.exit_time,
                        realized_net_r=excluded.realized_net_r,
                        realized_net_pnl=excluded.realized_net_pnl,
                        mae_r=excluded.mae_r,
                        mfe_r=excluded.mfe_r,
                        mfe_capture_ratio=excluded.mfe_capture_ratio,
                        giveback_r=excluded.giveback_r,
                        ambiguity_flags_json=excluded.ambiguity_flags_json,
                        metadata_json=excluded.metadata_json,
                        updated_at=excluded.updated_at;
                    """,
                    {
                        "trade_id": trade["trade_id"],
                        "source_system": trade.get("source_system", "v5.0"),
                        "source_trade_id": trade.get("source_trade_id", trade["trade_id"]),
                        "symbol": trade["symbol"],
                        "strategy": trade.get("strategy", "UNKNOWN"),
                        "strategy_version": trade.get("strategy_version", "5.0"),
                        "direction": trade["direction"],
                        "grade": trade.get("grade"),
                        "regime": trade.get("regime", "UNKNOWN"),
                        "session": trade.get("session", "UNKNOWN"),
                        "entry_type": trade.get("entry_type", "LIMIT"),
                        "entry_signal_at": trade.get("entry_signal_at"),
                        "entry_filled_at": trade.get("entry_filled_at"),
                        "entry_price": trade.get("entry_price"),
                        "initial_sl": trade.get("initial_sl"),
                        "initial_tp": trade.get("initial_tp"),
                        "initial_risk_price": trade.get("initial_risk_price"),
                        "quantity": trade.get("quantity", 1.0),
                        "contract_size": trade.get("contract_size"),
                        "account_currency": trade.get("account_currency"),
                        "status": trade["status"],
                        "exit_time": trade.get("exit_time"),
                        "realized_net_r": trade.get("realized_net_r"),
                        "realized_net_pnl": trade.get("realized_net_pnl"),
                        "mae_r": trade.get("mae_r"),
                        "mfe_r": trade.get("mfe_r"),
                        "mfe_capture_ratio": trade.get("mfe_capture_ratio"),
                        "giveback_r": trade.get("giveback_r"),
                        "ambiguity_flags_json": json.dumps(trade.get("ambiguity_flags", []), ensure_ascii=False),
                        "metadata_json": json.dumps(trade.get("metadata", {}), ensure_ascii=False),
                        "created_at": trade.get("created_at", now_iso),
                        "updated_at": now_iso,
                    },
                )
                if events:
                    for ev in events:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO trade_events (
                                event_id, trade_id, event_type, timestamp, price, quantity,
                                quantity_fraction, realized_pnl, realized_r, event_reason, metadata_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                ev["event_id"],
                                trade["trade_id"],
                                ev["event_type"],
                                ev["timestamp"],
                                ev.get("price"),
                                ev.get("quantity"),
                                ev.get("quantity_fraction"),
                                ev.get("realized_pnl"),
                                ev.get("realized_r"),
                                ev.get("event_reason"),
                                json.dumps(ev.get("metadata", {}), ensure_ascii=False),
                            ),
                        )
        finally:
            conn.close()

    def count_trades(self, source_system: Optional[str] = None) -> int:
        conn = self._conn()
        try:
            if source_system:
                row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE source_system = ?;", (source_system,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM trades;").fetchone()
            return int(row["c"])
        finally:
            conn.close()

    def import_v4_trade_log(self, v4_log_path: str) -> Dict[str, Any]:
        if not os.path.exists(v4_log_path):
            raise FileNotFoundError(f"v4.3 trade_log.json not found: {v4_log_path}")

        src_hash = file_sha256(v4_log_path)
        with open(v4_log_path, encoding="utf-8") as f:
            raw = json.load(f)

        buckets = [
            ("open_positions", raw.get("open_positions", [])),
            ("closed_history", raw.get("closed_history", [])),
            ("cancelled_history", raw.get("cancelled_history", [])),
            ("ambiguous_history", raw.get("ambiguous_history", [])),
        ]

        total_records = sum(len(rows) for _, rows in buckets if isinstance(rows, list))
        imported = 0
        skipped_duplicate = 0
        rejected = 0
        rejected_details = []
        invalid_buckets = []
        source_buckets = {
            "seen": {b: (len(r) if isinstance(r, list) else 0) for b, r in buckets},
            "imported": {b: 0 for b, _ in buckets},
            "skipped_duplicate": {b: 0 for b, _ in buckets},
            "rejected": {b: 0 for b, _ in buckets},
        }
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        conn = self._conn()
        try:
            with conn:
                for bucket_name, rows in buckets:
                    if not isinstance(rows, list):
                        invalid_buckets.append({"bucket": bucket_name, "type": type(rows).__name__})
                        continue
                    for idx, p in enumerate(rows):
                        try:
                            if not isinstance(p, dict) or "symbol" not in p or "direction" not in p:
                                rejected += 1
                                source_buckets["rejected"][bucket_name] += 1
                                rejected_details.append({"bucket": bucket_name, "idx": idx, "reason": "必須キー欠損"})
                                continue

                            entry = float(p["entry_price"])
                            sl = float(p["sl"])
                            tp = float(p["tp"])
                            risk_price = abs(entry - sl)
                            if risk_price <= 0:
                                rejected += 1
                                source_buckets["rejected"][bucket_name] += 1
                                rejected_details.append({"bucket": bucket_name, "idx": idx, "reason": "リスク幅が0以下"})
                                continue

                            sig_raw = p.get("signal_generated_at") or p.get("opened_at_utc") or p.get("opened_at")
                            sig_dt = parse_timestamp_utc(sig_raw) if sig_raw else datetime.datetime.now(datetime.timezone.utc)
                            sig_iso = sig_dt.isoformat()

                            fill_raw = p.get("filled_at")
                            fill_iso = parse_timestamp_utc(fill_raw).isoformat() if fill_raw else None

                            exit_raw = p.get("closed_at_utc") or p.get("closed_at")
                            exit_iso = parse_timestamp_utc(exit_raw).isoformat() if exit_raw else None

                            setup_id = p.get("setup_id") or f"v4_{bucket_name}_{idx}"
                            src_trade_id = f"{setup_id}__{sig_iso}"
                            trade_id = f"v4_{hashlib.sha256(src_trade_id.encode('utf-8')).hexdigest()[:20]}"

                            features = p.get("features", {})
                            grade = features.get("grade")
                            strategy = "ENGINE_A" if grade == "A" else ("ENGINE_B" if grade == "B" else "LEGACY_V4")
                            sess = features.get("session") or session_label_utc(sig_dt)

                            raw_status = p.get("status", "UNKNOWN")
                            result = p.get("result")
                            if raw_status == "CLOSED" and result in ("WIN", "LOSS"):
                                status = "CLOSED"
                            elif raw_status in ("PENDING", "OPEN", "CANCELLED", "AMBIGUOUS"):
                                status = raw_status
                            else:
                                status = "UNKNOWN"

                            pnl_r = float(p["pnl_r"]) if p.get("pnl_r") is not None else None
                            pnl = float(p["pnl"]) if p.get("pnl") is not None else None
                            mae_r = float(p["mae_r"]) if p.get("mae_r") is not None else None
                            mfe_r = float(p["mfe_r"]) if p.get("mfe_r") is not None else None

                            mfe_cap = None
                            giveback = None
                            if pnl_r is not None and mfe_r is not None and mfe_r > 0:
                                mfe_cap = round(pnl_r / mfe_r, 4)
                                giveback = round(max(0.0, mfe_r - pnl_r), 4)

                            meta = {
                                "data_quality": "ESTIMATED_FROM_V4",
                                "bucket": bucket_name,
                                "v4_engine_version": p.get("engine_version", "v4.3"),
                                "failure_tag": p.get("failure_tag"),
                                "exit_reason": p.get("exit_reason") or p.get("cancel_reason"),
                                "features": features,
                            }

                            conn.execute(
                                """
                                INSERT OR IGNORE INTO trades (
                                    trade_id, source_system, source_trade_id, symbol, strategy, strategy_version,
                                    direction, grade, regime, session, entry_type, entry_signal_at, entry_filled_at,
                                    entry_price, initial_sl, initial_tp, initial_risk_price, quantity, contract_size,
                                    account_currency, status, exit_time, realized_net_r, realized_net_pnl,
                                    mae_r, mfe_r, mfe_capture_ratio, giveback_r, ambiguity_flags_json, metadata_json,
                                    created_at, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                                """,
                                (
                                    trade_id,
                                    "v4.3-fixed",
                                    src_trade_id,
                                    p["symbol"],
                                    strategy,
                                    p.get("engine_version", "v4.3-fixed"),
                                    p["direction"],
                                    grade,
                                    "UNKNOWN",
                                    sess,
                                    "LIMIT",
                                    sig_iso,
                                    fill_iso,
                                    entry,
                                    sl,
                                    tp,
                                    risk_price,
                                    1.0,
                                    None,
                                    None,
                                    status,
                                    exit_iso,
                                    pnl_r,
                                    pnl,
                                    mae_r,
                                    mfe_r,
                                    mfe_cap,
                                    giveback,
                                    json.dumps(p.get("ambiguities", []), ensure_ascii=False),
                                    json.dumps(meta, ensure_ascii=False),
                                    sig_iso,
                                    now_iso,
                                ),
                            )
                            cur_chk = conn.execute("SELECT changes() AS c;").fetchone()
                            if cur_chk and cur_chk["c"] > 0:
                                imported += 1
                                source_buckets["imported"][bucket_name] += 1
                            else:
                                skipped_duplicate += 1
                                source_buckets["skipped_duplicate"][bucket_name] += 1

                            if fill_iso:
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO trade_events (
                                        event_id, trade_id, event_type, timestamp, price, quantity,
                                        quantity_fraction, realized_pnl, realized_r, event_reason, metadata_json
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                                    """,
                                    (
                                        f"{trade_id}_fill",
                                        trade_id,
                                        "ENTRY_FILL",
                                        fill_iso,
                                        entry,
                                        1.0,
                                        1.0,
                                        0.0,
                                        0.0,
                                        "v4_import_fill",
                                        "{}",
                                    ),
                                )
                            if exit_iso and status in ("CLOSED", "CANCELLED", "AMBIGUOUS"):
                                ev_type = "ORDER_CANCEL" if status == "CANCELLED" else "EXIT"
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO trade_events (
                                        event_id, trade_id, event_type, timestamp, price, quantity,
                                        quantity_fraction, realized_pnl, realized_r, event_reason, metadata_json
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                                    """,
                                    (
                                        f"{trade_id}_exit",
                                        trade_id,
                                        ev_type,
                                        exit_iso,
                                        float(p["close_price"]) if p.get("close_price") is not None else None,
                                        1.0,
                                        1.0,
                                        pnl,
                                        pnl_r,
                                        p.get("exit_reason") or p.get("cancel_reason") or status,
                                        "{}",
                                    ),
                                )
                        except Exception as e:
                            rejected += 1
                            source_buckets["rejected"][bucket_name] += 1
                            rejected_details.append({"bucket": bucket_name, "idx": idx, "reason": str(e)})

                run_id = f"mig_{uuid.uuid4().hex[:12]}"
                report = {
                    "source_path": v4_log_path,
                    "source_sha256": src_hash,
                    "total_records": total_records,
                    "imported_records": imported,
                    "skipped_duplicate_records": skipped_duplicate,
                    "rejected_records": rejected,
                    "skipped_count": skipped_duplicate,
                    "source_buckets": source_buckets,
                    "invalid_buckets": invalid_buckets,
                    "rejected_details": rejected_details[:20],
                }
                conn.execute(
                    """
                    INSERT INTO migration_logs (
                        migration_run_id, source_path, source_sha256, migrator_version,
                        imported_count, skipped_count, rejected_count, status, report_json, executed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id,
                        v4_log_path,
                        src_hash,
                        MIGRATOR_VERSION,
                        imported,
                        skipped_duplicate,
                        rejected,
                        "COMPLETED",
                        json.dumps(report, ensure_ascii=False),
                        now_iso,
                    ),
                )
                return report
        finally:
            conn.close()
