# -*- coding: utf-8 -*-
from typing import Any, Dict, List


def compute_shrunk_ev(
    observed_win_rate: float,
    sample_count: int,
    prior_win_rate: float,
    avg_win_r: float,
    avg_loss_r: float,
    cost_r: float,
    fill_prob: float = 0.65,
    lam: float = 30.0,
) -> Dict[str, float]:
    n = max(0, int(sample_count))
    p_win = (n / (n + lam)) * observed_win_rate + (lam / (n + lam)) * prior_win_rate
    p_loss = max(0.0, 1.0 - p_win)
    ev_r = p_win * avg_win_r - p_loss * abs(avg_loss_r) - cost_r
    setup_ev = fill_prob * ev_r
    return {
        "adj_win_prob": round(p_win, 4),
        "ev_r": round(ev_r, 4),
        "expected_setup_ev": round(setup_ev, 4),
    }


def rank_candidates(
    candidates: List[Dict[str, Any]],
    spread_price: float,
    params: Dict[str, Any],
) -> List[Dict[str, Any]]:
    lam = float(params.get("ev_shrinkage_lambda", 30.0))
    ranked = []
    for c in candidates:
        risk = abs(float(c["entry_price"]) - float(c["stop_price"]))
        cost_r = (spread_price / risk) if risk > 0 else 0.05
        rr = float(c["estimated_rr"])
        prior_wr = 0.48 if c["strategy"] == "ENGINE_A" else 0.40
        fill_prob = 0.70 if c["strategy"] == "ENGINE_A" else 0.55

        ev_info = compute_shrunk_ev(
            observed_win_rate=prior_wr,
            sample_count=0,
            prior_win_rate=prior_wr,
            avg_win_r=rr,
            avg_loss_r=1.0,
            cost_r=cost_r,
            fill_prob=fill_prob,
            lam=lam,
        )
        enriched = dict(c)
        enriched["cost_r"] = round(cost_r, 4)
        enriched["fill_probability"] = fill_prob
        enriched["expected_net_r"] = ev_info["ev_r"]
        enriched["expected_setup_ev"] = ev_info["expected_setup_ev"]
        ranked.append(enriched)

    ranked.sort(key=lambda x: (x["expected_setup_ev"], x["score"]), reverse=True)
    return ranked[: int(params.get("max_candidates_to_ai", 6))]
