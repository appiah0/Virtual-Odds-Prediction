"""v2 training: only features the app can supply at scan time, book-anchored 1X2 model,
and a backtest of the exact pick rule used in main.py."""
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from features import (
    FEATURES,
    OU_LINES,
    OU_TARGETS,
    add_targets,
    build_features,
    fetch_fixtures,
    get_client,
)

ARTIFACT = "instant_football_xgb.joblib"
SEED, MIN_P = 42, 0.25  # MIN_P must match the pick rule in main.py
IMP, ODDS = ["imp_home", "imp_draw", "imp_away"], ["odds_home", "odds_draw", "odds_away"]

# The lobby screenshot only has 1X2 odds + stars. Anything built from O/U, GG/NG or
# double-chance odds is NaN at serve time, so the model must not depend on it.
NOT_AT_SERVE = (
    {"slope_15_25", "slope_25_35", "imp_gg", "imp_1x", "imp_12", "imp_2x"}
    | {f"imp_over_{l}" for l in OU_LINES}
)
SERVE_FEATURES = [f for f in FEATURES if f not in NOT_AT_SERVE]

# Kept for compatibility with other scripts (e.g. inspect_divergence.py imports these)
BASE = dict(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=2.0,
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
)


def calibrated(estimator):
    return CalibratedClassifierCV(estimator, method="sigmoid", cv=TimeSeriesSplit(n_splits=5))


RES = dict(
    objective="multi:softprob",
    num_class=3,
    max_depth=2,
    learning_rate=0.01,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=20,
    reg_lambda=10.0,
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
)


def margin(d):
    return np.log(np.clip(d[IMP].values, 1e-6, 1))


def row_ll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def fit_res(d, n):
    m = XGBClassifier(n_estimators=n, **RES)
    m.fit(d[SERVE_FEATURES], d.y_1x2.astype(int), base_margin=margin(d))
    return m


def main():
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))
    df = df[df.y_1x2.notna() & df[IMP].notna().all(axis=1)].reset_index(drop=True)
    rounds = np.sort(df.round_no.unique())
    c_va, c_te = rounds[int(len(rounds) * 0.64)], rounds[int(len(rounds) * 0.8)]
    tr, va, te = (
        df[df.round_no < c_va],
        df[(df.round_no >= c_va) & (df.round_no < c_te)],
        df[df.round_no >= c_te],
    )
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}\n")

    # ---- 1X2: residual on top of bookmaker probabilities; pick #trees on validation ----
    big = fit_res(tr, 200)
    yv = va.y_1x2.astype(int).values
    scores = {0: row_ll(va[IMP].values, yv).mean()}
    for n in (25, 50, 100, 150, 200):
        p = big.predict_proba(va[SERVE_FEATURES], base_margin=margin(va), iteration_range=(0, n))
        scores[n] = row_ll(p, yv).mean()
    best = min(scores, key=scores.get)
    print("Val log-loss by #trees:", {k: round(v, 4) for k, v in scores.items()})
    if best == 0:
        print("No gain over the bookmaker found -> using 1 tree (essentially the bookmaker).")
    m1 = fit_res(df[df.round_no < c_te], max(best, 1))

    y = te.y_1x2.astype(int).values
    p = m1.predict_proba(te[SERVE_FEATURES], base_margin=margin(te))
    b = te[IMP].values
    print(f"\nTest log-loss model {row_ll(p, y).mean():.4f} | bookmaker {row_ll(b, y).mean():.4f}")
    print(
        f"Test accuracy (top prob) model {accuracy_score(y, p.argmax(1)):.3%} | "
        f"bookmaker {accuracy_score(y, b.argmax(1)):.3%}"
    )

    # ---- Backtest the serving pick rule ----
    odds = te[ODDS].values
    ev = p * odds - 1
    ok = p >= MIN_P
    pick = np.where(ok, ev, -np.inf).argmax(1)
    pick = np.where(ok.any(1), pick, p.argmax(1))

    def rep(name, k):
        hit = k == y
        prof = np.where(hit, odds[np.arange(len(y)), k] - 1, -1.0)
        print(
            f"{name:<26} H/D/A {np.bincount(k, minlength=3)} "
            f"hit {hit.mean():.1%} ROI {prof.mean() * 100:+.1f}%"
        )

    print("\n=== Pick-rule backtest (test rounds) ===")
    rep(f"Value, p >= {MIN_P:.0%}", pick)
    rep("Highest probability", p.argmax(1))
    rep("Lowest odds", odds.argmin(1))
    rep("Highest odds (what you see)", odds.argmax(1))

    # ---- Over/Under: no O/U odds at serve time, so features exclude them ----
    models = {"1x2": m1}
    metrics = {}
    for k in OU_TARGETS:
        m = CalibratedClassifierCV(
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=200,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=10,
                reg_lambda=3.0,
                tree_method="hist",
                random_state=SEED,
                n_jobs=-1,
            ),
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=5),
        )
        trn = df[df.round_no < c_te]
        m.fit(trn[SERVE_FEATURES], trn[f"y_over_{k}"].astype(int))
        po = m.predict_proba(te[SERVE_FEATURES])[:, 1]
        yo = te[f"y_over_{k}"].astype(int).values
        base = np.full(len(yo), trn[f"y_over_{k}"].mean())
        metrics[f"ou_{k}"] = (brier_score_loss(yo, po), brier_score_loss(yo, base))
        print(f"O/U {k}: Brier model {metrics[f'ou_{k}'][0]:.4f} | base-rate {metrics[f'ou_{k}'][1]:.4f}")
        models[f"ou_{k}"] = m

    joblib.dump(
        {
            "models": models,
            "features": SERVE_FEATURES,
            "1x2_features": SERVE_FEATURES,
            "ou_features": SERVE_FEATURES,
            "blend_alphas": {"1x2": 1.0, "ou_1.5": 1.0, "ou_2.5": 1.0, "ou_3.5": 1.0},
            "metrics": metrics,
            "test_start_round": int(c_te),
        },
        ARTIFACT,
    )
    print(f"\nSaved -> {ARTIFACT}")


if __name__ == "__main__":
    main()
