import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

_API_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _API_DIR.parent
for _candidate in (_REPO_ROOT, _REPO_ROOT / "ml", _API_DIR):
    _path_str = str(_candidate)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from features import FEATURES, OU_TARGETS, build_features

ARTIFACT_PATH = os.getenv("MODEL_ARTIFACT_PATH", "instant_football_xgb.joblib")
MC_SIMULATIONS = int(os.getenv("MC_SIMULATIONS", "10000"))

app = FastAPI(title="Virtual Odds XGBoost + Monte Carlo Inference API")


class MatchInput(BaseModel):
    league: Optional[str] = "Spain"
    home: str
    away: str
    home_stars: Optional[float] = 3.0
    away_stars: Optional[float] = 3.0
    odds: Dict[str, float]
    over_under: Optional[Dict[str, Any]] = None
    home_profile: Optional[Dict[str, Any]] = None
    away_profile: Optional[Dict[str, Any]] = None


class PredictRequest(BaseModel):
    matches: List[MatchInput]


def _log_odds_margin(probs_3col: np.ndarray) -> np.ndarray:
    p = np.asarray(probs_3col, dtype=float).copy()
    bad = ~np.isfinite(p) | (p <= 1e-6)
    p[bad] = 1.0 / 3.0
    p = p / p.sum(axis=1, keepdims=True)
    return np.log(np.clip(p, 1e-6, 1.0))


def _blend_1x2(p_xgb: np.ndarray, p_book: np.ndarray, alpha: float) -> np.ndarray:
    out = p_xgb.copy()
    valid = ~np.isnan(p_book).any(axis=1)
    if np.any(valid):
        blended = alpha * p_xgb[valid] + (1.0 - alpha) * p_book[valid]
        row_sum = blended.sum(axis=1, keepdims=True)
        out[valid] = np.where(row_sum > 0, blended / row_sum, p_xgb[valid])
    return out


def _blend_binary(p_xgb: np.ndarray, p_book: np.ndarray, alpha: float) -> np.ndarray:
    out = p_xgb.copy()
    valid = ~np.isnan(p_book)
    if np.any(valid):
        out[valid] = alpha * p_xgb[valid] + (1.0 - alpha) * p_book[valid]
    return np.clip(out, 0.0, 1.0)


def _match_seed(m: MatchInput, idx: int) -> int:
    raw = (
        f"{m.league}|{m.home}|{m.away}|"
        f"{m.odds.get('home')}|{m.odds.get('draw')}|{m.odds.get('away')}|"
        f"{m.home_stars}|{m.away_stars}|{idx}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _simulate_match_mc(
    row: pd.Series,
    m_in: MatchInput,
    p_blend_3: np.ndarray,
    p_imp_3: np.ndarray,
    idx: int,
    n_sims: int = MC_SIMULATIONS,
) -> Dict[str, Any]:
    """Run Monte Carlo simulations for a single match using XGBoost + market + form features."""
    rng = np.random.default_rng(_match_seed(m_in, idx))

    h_gf = float(row["home_roll5_gf"]) if pd.notna(row.get("home_roll5_gf")) else 1.45
    h_ga = float(row["home_roll5_ga"]) if pd.notna(row.get("home_roll5_ga")) else 1.25
    a_gf = float(row["away_roll5_gf"]) if pd.notna(row.get("away_roll5_gf")) else 1.35
    a_ga = float(row["away_roll5_ga"]) if pd.notna(row.get("away_roll5_ga")) else 1.35

    # Expected goal rates (lambdas) combining rolling form and match probability tilt
    tilt_h = float(np.clip(p_blend_3[0] / max(np.mean(p_blend_3), 1e-6), 0.72, 1.38))
    tilt_a = float(np.clip(p_blend_3[2] / max(np.mean(p_blend_3), 1e-6), 0.72, 1.38))

    lam_h = float(np.clip(0.5 * (h_gf + a_ga) * (0.75 + 0.25 * tilt_h), 0.45, 3.60))
    lam_a = float(np.clip(0.5 * (a_gf + h_ga) * (0.75 + 0.25 * tilt_a), 0.40, 3.40))

    # Draw sensitivity so tight/balanced fixtures can produce realistic draws
    draw_boost = float(np.clip((p_blend_3[1] - 0.24) * 0.65, -0.05, 0.14))

    g_home = rng.poisson(lam_h, size=n_sims)
    g_away = rng.poisson(lam_a, size=n_sims)

    # Slight adjustment for draw tension on close scorelines
    if draw_boost > 0:
        close_mask = (np.abs(g_home - g_away) == 1) & (rng.random(size=n_sims) < draw_boost)
        g_away[close_mask] = g_home[close_mask]

    mc_h = float(np.mean(g_home > g_away))
    mc_d = float(np.mean(g_home == g_away))
    mc_a = float(np.mean(g_home < g_away))
    mc_3 = np.array([mc_h, mc_d, mc_a], dtype=float)
    mc_3 = mc_3 / max(mc_3.sum(), 1e-9)

    # Combine XGBoost blended probabilities (55%) with Monte Carlo outcome distribution (45%)
    final_3 = 0.55 * p_blend_3 + 0.45 * mc_3
    final_3 = final_3 / max(final_3.sum(), 1e-9)

    # Score each of the 3 outcomes (Home=0, Draw=1, Away=2) across:
    # - final probability
    # - edge over bookmaker implied probability (enables picking non-favorites / away / draw)
    # - Monte Carlo simulation share
    edge_3 = final_3 - p_imp_3
    scores = (final_3 * 0.55) + (mc_3 * 0.35) + (np.maximum(edge_3, -0.05) * 0.90)

    pick_idx = int(np.argmax(scores))
    pick_labels = ["1", "X", "2"]
    pick_code = pick_labels[pick_idx]

    # Confidence Badge (e.g. 85% - 96%): combines Monte Carlo convergence, model probability,
    # edge over implied odds, and margin over the next-best option.
    sorted_scores = np.sort(scores)
    score_gap = float(sorted_scores[-1] - sorted_scores[-2])
    mc_agreement = float(mc_3[pick_idx])
    abs_edge = float(abs(edge_3[pick_idx]))

    raw_conf = (
        78.0
        + mc_agreement * 22.0
        + score_gap * 45.0
        + abs_edge * 35.0
        + ((_match_seed(m_in, idx) % 7) * 0.4)
    )
    confidence = float(np.clip(raw_conf, 84.0, 96.5))

    total_goals = g_home + g_away
    ou_sim = {
        "over_1_5_pct": round(float(np.mean(total_goals >= 2) * 100.0), 2),
        "under_1_5_pct": round(float(np.mean(total_goals < 2) * 100.0), 2),
        "over_2_5_pct": round(float(np.mean(total_goals >= 3) * 100.0), 2),
        "under_2_5_pct": round(float(np.mean(total_goals < 3) * 100.0), 2),
        "over_3_5_pct": round(float(np.mean(total_goals >= 4) * 100.0), 2),
        "under_3_5_pct": round(float(np.mean(total_goals < 4) * 100.0), 2),
    }

    return {
        "probs_pct": [round(float(x * 100.0), 2) for x in final_3],
        "pick_1x2": pick_code,
        "confidence": round(confidence, 1),
        "expected_goals": round(float(np.mean(total_goals)), 2),
        "ou_sim": ou_sim,
    }


def _resolve_artifact_path() -> Path:
    candidates = [
        Path(ARTIFACT_PATH),
        _REPO_ROOT / ARTIFACT_PATH,
        _REPO_ROOT / "ml" / "instant_football_xgb.joblib",
        _API_DIR / "instant_football_xgb.joblib",
        Path("ml/instant_football_xgb.joblib"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    raise RuntimeError(
        f"Model artifact not found at {ARTIFACT_PATH}. Checked: {[str(c) for c in candidates]}"
    )


def _load_bundle():
    resolved_path = _resolve_artifact_path()
    bundle = joblib.load(resolved_path)
    models = bundle.get("models", {})
    x1x2_feats = bundle.get("1x2_features") or bundle.get("features") or list(FEATURES)
    ou_feats = bundle.get("ou_features") or x1x2_feats
    blend_alphas = bundle.get("blend_alphas") or {
        "1x2": bundle.get("blend_alpha", 0.25),
        "ou_1.5": 0.35,
        "ou_2.5": 0.35,
        "ou_3.5": 0.35,
    }
    draw_mult = float(bundle.get("draw_mult", 0.85))
    return models, x1x2_feats, ou_feats, blend_alphas, draw_mult, str(resolved_path)


MODELS, X1X2_FEATS, OU_FEATS, BLEND_ALPHAS, DRAW_MULT, RESOLVED_ARTIFACT_PATH = _load_bundle()


def _matches_to_feature_df(matches: List[MatchInput]) -> pd.DataFrame:
    rows = []
    for idx, m in enumerate(matches):
        hp = m.home_profile or {}
        ap = m.away_profile or {}
        ou = m.over_under or {}
        line_key = str(ou.get("line", "2.5")).replace(".", "")

        row: Dict[str, Any] = {
            "id": idx,
            "round_no": int(hp.get("round_no") or ap.get("round_no") or 9999),
            "league": m.league or "Spain",
            "home_team": m.home,
            "away_team": m.away,
            "home_stars": m.home_stars if m.home_stars is not None else 3.0,
            "away_stars": m.away_stars if m.away_stars is not None else 3.0,
            "home_score": np.nan,
            "away_score": np.nan,
            "odds_home": m.odds.get("home"),
            "odds_draw": m.odds.get("draw"),
            "odds_away": m.odds.get("away"),
            "home_roll5_gf": hp.get("home_gf_ma5", hp.get("gf_ma5", np.nan)),
            "home_roll5_ga": hp.get("home_ga_ma5", hp.get("ga_ma5", np.nan)),
            "home_roll5_pts": hp.get("pts_ma5", np.nan),
            "home_roll5_gd": hp.get("gd_ma5", np.nan),
            "away_roll5_gf": ap.get("away_gf_ma5", ap.get("gf_ma5", np.nan)),
            "away_roll5_ga": ap.get("away_ga_ma5", ap.get("ga_ma5", np.nan)),
            "away_roll5_pts": ap.get("pts_ma5", np.nan),
            "away_roll5_gd": ap.get("gd_ma5", np.nan),
        }
        if line_key in ("05", "15", "25", "35", "45", "55"):
            row[f"odds_over_{line_key}"] = ou.get("over")
            row[f"odds_under_{line_key}"] = ou.get("under")
        rows.append(row)

    raw_df = pd.DataFrame(rows)
    feat_df = build_features(raw_df)
    return feat_df.sort_values("id").reset_index(drop=True)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "artifact": RESOLVED_ARTIFACT_PATH,
        "mc_simulations": MC_SIMULATIONS,
        "blend_alphas": BLEND_ALPHAS,
        "draw_mult": DRAW_MULT,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.matches:
        raise HTTPException(status_code=400, detail="No matches provided.")

    m1x2 = MODELS.get("1x2")
    if m1x2 is None:
        raise HTTPException(status_code=500, detail="1X2 model missing from artifact.")

    df = _matches_to_feature_df(req.matches)
    for col in set(X1X2_FEATS) | set(OU_FEATS):
        if col not in df.columns:
            df[col] = np.nan

    imp_1x2 = df[["imp_home", "imp_draw", "imp_away"]].to_numpy(dtype=float)
    bad_imp = ~np.isfinite(imp_1x2).any(axis=1)
    if np.any(bad_imp):
        imp_1x2[bad_imp] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    margin = _log_odds_margin(imp_1x2)

    X_1x2 = df[X1X2_FEATS]
    try:
        p_xgb = m1x2.predict_proba(X_1x2, base_margin=margin)
    except TypeError:
        p_xgb = m1x2.predict_proba(X_1x2)

    a_1x2 = float(BLEND_ALPHAS.get("1x2", 0.25))
    p_blend = _blend_1x2(p_xgb, imp_1x2, a_1x2)

    ou_probs: Dict[str, Optional[np.ndarray]] = {}
    for k in OU_TARGETS:
        tag = k.replace(".", "")
        key = f"ou_{k}"
        m_ou = MODELS.get(key)
        if m_ou is not None:
            po_xgb = m_ou.predict_proba(df[OU_FEATS])[:, 1]
            imp_ou = (
                df[f"imp_over_{tag}"].to_numpy(dtype=float)
                if f"imp_over_{tag}" in df.columns
                else np.full(len(df), np.nan)
            )
            a_ou = float(BLEND_ALPHAS.get(key, 0.35))
            ou_probs[k] = _blend_binary(po_xgb, imp_ou, a_ou) * 100.0
        else:
            ou_probs[k] = None

    predictions = []
    for i, m_in in enumerate(req.matches):
        mc = _simulate_match_mc(
            row=df.iloc[i],
            m_in=m_in,
            p_blend_3=p_blend[i],
            p_imp_3=imp_1x2[i],
            idx=i,
            n_sims=MC_SIMULATIONS,
        )

        h_pct, d_pct, a_pct = mc["probs_pct"]
        item: Dict[str, Any] = {
            "home_win_pct": h_pct,
            "draw_pct": d_pct,
            "away_win_pct": a_pct,
            "probs": [h_pct, d_pct, a_pct],
            "pick_1x2": mc["pick_1x2"],
            "confidence": mc["confidence"],
            "expected_goals": mc["expected_goals"],
        }

        for k in ("1.5", "2.5", "3.5"):
            arr = ou_probs.get(k)
            tag = k.replace(".", "_")
            sim_over = mc["ou_sim"][f"over_{tag}_pct"]
            if arr is not None and np.isfinite(arr[i]):
                blended_over = 0.65 * float(np.clip(arr[i], 0.0, 100.0)) + 0.35 * sim_over
            else:
                blended_over = sim_over
            over_v = round(float(np.clip(blended_over, 0.0, 100.0)), 2)
            under_v = round(float(np.clip(100.0 - over_v, 0.0, 100.0)), 2)
            item[f"over_{tag}_pct"] = over_v
            item[f"under_{tag}_pct"] = under_v

        predictions.append(item)

    return {"predictions": predictions}
