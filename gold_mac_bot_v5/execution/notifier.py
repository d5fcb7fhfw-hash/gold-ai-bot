# -*- coding: utf-8 -*-
import datetime
import json
import os
import urllib.request
import uuid
from typing import Any, Dict, List, Optional
from storage.migrations import get_connection


class LineProximityNotifier:
    PUSH_URL = "https://api.line.me/v2/bot/message/push"

    def __init__(
        self,
        db_path: str,
        channel_token: Optional[str] = None,
        user_id: Optional[str] = None,
        proximity_atr: float = 1.2,
        min_expected_ev: float = 0.05,
    ):
        self.db_path = db_path
        self.channel_token = channel_token or os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
        self.user_id = user_id or os.getenv("LINE_USER_ID", "")
        self.proximity_atr = proximity_atr
        self.min_expected_ev = min_expected_ev

    def is_actionable_proximity(
        self,
        candidate: Dict[str, Any],
        current_price: float,
        atr15: float,
    ) -> Dict[str, Any]:
        entry = float(candidate["entry_price"])
        ev = float(candidate.get("expected_setup_ev", 0.0))
        dist = abs(current_price - entry)
        dist_atr = (dist / atr15) if atr15 > 0 else 999.0

        ok = (ev >= self.min_expected_ev) and (dist_atr <= self.proximity_atr)
        return {
            "should_notify": ok,
            "distance_price": round(dist, 3),
            "distance_atr": round(dist_atr, 3),
            "expected_setup_ev": ev,
        }

    def _already_sent(self, dedup_key: str) -> bool:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT status FROM notification_outbox WHERE dedup_key = ?;",
                (dedup_key,),
            ).fetchone()
            return bool(row and row["status"] == "SENT")
        finally:
            conn.close()

    def _record_outbox(self, dedup_key: str, text: str, status: str, err: Optional[str] = None) -> None:
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        conn = get_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO notification_outbox (
                        notification_id, dedup_key, channel, payload_text, status, attempts, last_error, created_at, sent_at
                    ) VALUES (?, ?, 'LINE', ?, ?, 1, ?, ?, ?)
                    ON CONFLICT(dedup_key) DO UPDATE SET
                        status=excluded.status,
                        attempts=notification_outbox.attempts + 1,
                        last_error=excluded.last_error,
                        sent_at=excluded.sent_at;
                    """,
                    (
                        f"ntf_{uuid.uuid4().hex[:12]}",
                        dedup_key,
                        text,
                        status,
                        err,
                        now_iso,
                        now_iso if status == "SENT" else None,
                    ),
                )
        finally:
            conn.close()

    def format_alert_text(
        self,
        candidate: Dict[str, Any],
        current_price: float,
        prox_info: Dict[str, Any],
        regime_info: Dict[str, Any],
    ) -> str:
        side_jp = "買い (BUY)" if candidate["direction"] == "BUY" else "売り (SELL)"
        eng_jp = "流動性スイープ反転 (Engine A)" if candidate["strategy"] == "ENGINE_A" else "ボラティリティ拡大 (Engine B)"
        return (
            f"【XAU/USD v5.0 エントリー接近】\n"
            f"方向: {side_jp}\n"
            f"戦略: {eng_jp}\n"
            f"環境: {regime_info.get('regime')} (1H:{regime_info.get('bias_1h')} / 4H:{regime_info.get('bias_4h')})\n"
            f"現在値: {current_price:.2f}\n"
            f"指値候補: {candidate['entry_price']:.2f} (残り {prox_info['distance_price']:.2f} / {prox_info['distance_atr']:.2f}ATR)\n"
            f"損切り(SL): {candidate['stop_price']:.2f}\n"
            f"利確(TP): {candidate['target_price']:.2f}\n"
            f"想定RR: {candidate['estimated_rr']} / 期待EV: +{candidate['expected_setup_ev']}R"
        )

    def send_push(self, text: str) -> None:
        if not self.channel_token or not self.user_id:
            raise RuntimeError("LINE_CHANNEL_ACCESS_TOKEN or LINE_USER_ID is missing")
        body = json.dumps({
            "to": self.user_id,
            "messages": [{"type": "text", "text": text}],
        }).encode("utf-8")
        req = urllib.request.Request(
            self.PUSH_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.channel_token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"LINE API returned HTTP {resp.status}")

    def notify_if_ready(
        self,
        candidates: List[Dict[str, Any]],
        current_price: float,
        regime_info: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        atr15 = float(regime_info.get("metrics", {}).get("atr15") or 0.0)
        results = []
        for c in candidates[:2]:
            prox = self.is_actionable_proximity(c, current_price, atr15)
            dedup_key = f"{c['symbol']}_{c['direction']}_{c['strategy']}_{round(float(c['entry_price']), 1)}"
            if not prox["should_notify"]:
                results.append({"candidate_id": c["candidate_id"], "status": "SKIPPED_NOT_PROXIMATE", **prox})
                continue
            if self._already_sent(dedup_key):
                results.append({"candidate_id": c["candidate_id"], "status": "SKIPPED_DUPLICATE", "dedup_key": dedup_key})
                continue

            msg = self.format_alert_text(c, current_price, prox, regime_info)
            try:
                self.send_push(msg)
                self._record_outbox(dedup_key, msg, "SENT")
                results.append({"candidate_id": c["candidate_id"], "status": "SENT", "dedup_key": dedup_key})
            except Exception as e:
                self._record_outbox(dedup_key, msg, "FAILED", str(e))
                results.append({"candidate_id": c["candidate_id"], "status": "FAILED", "error": str(e)})
        return results
