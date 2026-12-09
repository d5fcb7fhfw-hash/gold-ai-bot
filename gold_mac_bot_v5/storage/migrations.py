# -*- coding: utf-8 -*-
import datetime
import hashlib
import sqlite3
from typing import List, Tuple

MIGRATIONS: List[Tuple[int, str, str]] = [
    (
        1,
        "initial_v5_schema",
        """
        CREATE TABLE IF NOT EXISTS trades (
            trade_id TEXT PRIMARY KEY,
            source_system TEXT NOT NULL,
            source_trade_id TEXT,
            symbol TEXT NOT NULL,
            strategy TEXT NOT NULL,
            strategy_version TEXT NOT NULL,
            direction TEXT NOT NULL,
            grade TEXT,
            regime TEXT,
            session TEXT,
            entry_type TEXT,
            entry_signal_at TEXT,
            entry_filled_at TEXT,
            entry_price REAL,
            initial_sl REAL,
            initial_tp REAL,
            initial_risk_price REAL,
            quantity REAL,
            contract_size REAL,
            account_currency TEXT,
            status TEXT NOT NULL,
            exit_time TEXT,
            realized_net_r REAL,
            realized_net_pnl REAL,
            mae_r REAL,
            mfe_r REAL,
            mfe_capture_ratio REAL,
            giveback_r REAL,
            ambiguity_flags_json TEXT,
            metadata_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(source_system, source_trade_id)
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            trade_id TEXT,
            candidate_id TEXT,
            symbol TEXT NOT NULL,
            order_type TEXT NOT NULL,
            side TEXT NOT NULL,
            requested_price REAL,
            requested_quantity REAL,
            filled_quantity REAL DEFAULT 0,
            average_fill_price REAL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            activated_at TEXT,
            expired_at TEXT,
            canceled_at TEXT,
            rejection_reason TEXT,
            FOREIGN KEY(trade_id) REFERENCES trades(trade_id)
        );

        CREATE TABLE IF NOT EXISTS trade_events (
            event_id TEXT PRIMARY KEY,
            trade_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            price REAL,
            quantity REAL,
            quantity_fraction REAL,
            realized_pnl REAL,
            realized_r REAL,
            event_reason TEXT,
            metadata_json TEXT,
            FOREIGN KEY(trade_id) REFERENCES trades(trade_id)
        );

        CREATE TABLE IF NOT EXISTS market_snapshots (
            snapshot_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            bar_open_time TEXT NOT NULL,
            bar_close_time TEXT NOT NULL,
            available_at TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            bid REAL,
            ask REAL,
            spread REAL,
            volume REAL,
            atr REAL,
            adx REAL,
            er REAL,
            bbw REAL,
            regime TEXT,
            session TEXT,
            feature_json TEXT,
            data_source TEXT NOT NULL,
            quality_status TEXT NOT NULL,
            UNIQUE(symbol, timeframe, bar_open_time, data_source)
        );

        CREATE TABLE IF NOT EXISTS candidates (
            candidate_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            symbol TEXT NOT NULL,
            strategy TEXT NOT NULL,
            direction TEXT NOT NULL,
            regime TEXT,
            session TEXT,
            entry_price REAL,
            stop_price REAL,
            target_price REAL,
            estimated_rr REAL,
            score REAL,
            feature_snapshot_json TEXT NOT NULL,
            accepted_by_ai INTEGER,
            ai_review_id TEXT,
            final_status TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ai_reviews (
            review_id TEXT PRIMARY KEY,
            candidate_batch_id TEXT,
            model_name TEXT,
            prompt_version TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            request_hash TEXT NOT NULL,
            response_json TEXT,
            validation_status TEXT NOT NULL,
            error_message TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS hypotheses (
            hypothesis_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            source_analysis_id TEXT,
            title TEXT NOT NULL,
            target_strategy TEXT,
            target_regimes_json TEXT,
            target_sessions_json TEXT,
            parameter_changes_json TEXT NOT NULL,
            status TEXT NOT NULL,
            validation_run_id TEXT,
            decision_reason TEXT,
            approved_by TEXT,
            approved_at TEXT
        );

        CREATE TABLE IF NOT EXISTS backtest_runs (
            run_id TEXT PRIMARY KEY,
            strategy_version TEXT NOT NULL,
            code_commit TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            dataset_hash TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            run_type TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS notification_outbox (
            notification_id TEXT PRIMARY KEY,
            dedup_key TEXT NOT NULL UNIQUE,
            channel TEXT NOT NULL,
            payload_text TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER DEFAULT 0,
            last_error TEXT,
            created_at TEXT NOT NULL,
            sent_at TEXT
        );

        CREATE TABLE IF NOT EXISTS migration_logs (
            migration_run_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            migrator_version TEXT NOT NULL,
            imported_count INTEGER NOT NULL,
            skipped_count INTEGER NOT NULL,
            rejected_count INTEGER NOT NULL,
            status TEXT NOT NULL,
            report_json TEXT,
            executed_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_trades_symbol_time ON trades(symbol, entry_filled_at);
        CREATE INDEX IF NOT EXISTS idx_trades_strategy_regime ON trades(strategy, regime, session);
        CREATE INDEX IF NOT EXISTS idx_events_trade_time ON trade_events(trade_id, timestamp);
        CREATE INDEX IF NOT EXISTS idx_snapshots_symbol_tf_time ON market_snapshots(symbol, timeframe, bar_open_time);
        CREATE INDEX IF NOT EXISTS idx_candidates_created ON candidates(created_at, strategy, regime);
        """,
    )
]


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def apply_migrations(db_path: str) -> List[int]:
    conn = get_connection(db_path)
    applied_now: List[int] = []
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL,
                checksum TEXT NOT NULL
            );
            """
        )
        cur = conn.execute("SELECT version, checksum FROM schema_migrations;")
        existing = {row["version"]: row["checksum"] for row in cur.fetchall()}

        for version, name, sql in MIGRATIONS:
            checksum = hashlib.sha256(sql.strip().encode("utf-8")).hexdigest()
            if version in existing:
                if existing[version] != checksum:
                    raise RuntimeError(f"Migration v{version} ({name}) checksum mismatch!")
                continue
            with conn:
                conn.executescript(sql)
                conn.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at, checksum) VALUES (?, ?, ?, ?);",
                    (version, name, datetime.datetime.now(datetime.timezone.utc).isoformat(), checksum),
                )
            applied_now.append(version)
        return applied_now
    finally:
        conn.close()
