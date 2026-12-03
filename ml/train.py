"""v2 training: only features the app can supply at scan time, book-anchored 1X2 model,
and a backtest of the exact pick rule used in main.py.""[span_6](start_span)"[span_6](end_span)
import joblib[span_7](start_span)[span_7](end_span)
import numpy as np[span_8](start_span)[span_8](end_span)
from sklearn.calibration import CalibratedClassifierCV[span_9](start_span)[span_9](end_span)
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss[span_10](start_span)[span_10](end_span)
from sklearn.model_selection import TimeSeriesSplit[span_11](start_span)[span_11](end_span)
from xgboost import XGBClassifier[span_12](start_span)[span_12](end_span)

from features import (FEATURES, OU_LINES, OU_TARGETS, add_targets, build_features,
                      fetch_fixtures, get_client)[span_13](start_span)[span_13](end_span)

ARTIFACT = "instant_football_xgb.joblib[span_14](start_span)"[span_14](end_span)
SEED, MIN_P = 42, 0.25  # MIN_P must match the pick rule in main.py[span_15](start_span)[span_15](end_span)
IMP, ODDS = ["imp_home", "imp_draw", "imp_away"], ["odds_home", "odds_draw", "odds_away"][span_16](start_span)[span_16](end_span)

# The lobby screenshot only has 1X2 odds + stars. Anything built from O/U, GG/NG or
# double-chance odds is NaN at serve time, so the model must not depend on it.[span_17](start_span)[span_17](end_span)
NOT_AT_SERVE = ({"slope_15_25", "slope_25_35", "imp_gg", "imp_1x", "imp_12", "imp_2x"}
                | {f"imp_over_{l}" for l in OU_LINES})[span_18](start_span)[span_18](end_span)
SERVE_FEATURES = [f for f in FEATURES if f not in NOT_AT_SERVE][span_19](start_span)[span_19](end_span)

# Kept for compatibility with other scripts (e.g. inspect_divergence.py imports these)[span_20](start_span)[span_20](end_span)
BASE = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
            tree_method="hist", random_state=SEED, n_jobs=-1)[span_21](start_span)[span_21](end_span)


def calibrated(estimator):[span_22](start_span)[span_22](end_span)
    return CalibratedClassifierCV(estimator, method="sigmoid", cv=TimeSeriesSplit(n_splits=5))[span_23](start_span)[span_23](end_span)


RES = dict(objective="multi:softprob", num_class=3, max_depth=2, learning_rate=0.01,
           subsample=0.7, colsample_bytree=0.7, min_child_weight=20, reg_lambda=10.0,
           tree_method="hist", random_state=SEED, n_jobs=-1)[span_24](start_span)[span_24](end_span)


def margin(d):[span_25](start_span)[span_25](end_span)
    return np.log(np.clip(d[IMP].values, 1e-6, 1))[span_26](start_span)[span_26](end_span)


def row_ll(p, y):[span_27](start_span)[span_27](end_span)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))[span_28](start_span)[span_28](end_span)


def fit_res(d, n):[span_29](start_span)[span_29](end_span)
    m = XGBClassifier(n_estimators=n, **RES)[span_30](start_span)[span_30](end_span)
    m.fit(d[SERVE_FEATURES], d.y_1x2.astype(int), base_margin=margin(d))[span_31](start_span)[span_31](end_span)
    return m[span_32](start_span)[span_32](end_span)


def main():[span_33](start_span)[span_33](end_span)
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))[span_34](start_span)[span_34](end_span)
    df = df[df.y_1x2.notna() & df[IMP].notna().all(axis=1)].reset_index(drop=True)[span_35](start_span)[span_35](end_span)
    rounds = np.sort(df.round_no.unique())[span_36](start_span)[span_36](end_span)
    c_va, c_te = rounds[int(len(rounds) * 0.64)], rounds[int(len(rounds) * 0.8)][span_37](start_span)[span_37](end_span)
    tr, va, te = (df[df.round_no < c_va], df[(df.round_no >= c_va) & (df.round_no < c_te)],
                  df[df.round_no >= c_te])[span_38](start_span)[span_38](end_span)
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}\n")[span_39](start_span)[span_39](end_span)

    # ---- 1X2: residual on top of bookmaker probabilities; pick #trees on validation ----[span_40](start_span)[span_40](end_span)
    big = fit_res(tr, 200)[span_41](start_span)[span_41](end_span)
    yv = va.y_1x2.astype(int).values[span_42](start_span)[span_42](end_span)
    scores = {0: row_ll(va[IMP].values, yv).mean()}[span_43](start_span)[span_43](end_span)
    for n in (25, 50, 100, 150, 200):[span_44](start_span)[span_44](end_span)
        p = big.predict_proba(va[SERVE_FEATURES], base_margin=margin(va), iteration_range=(0, n))[span_45](start_span)[span_45](end_span)
        scores[n] = row_ll(p, yv).mean()[span_46](start_span)[span_46](end_span)
    best = min(scores, key=scores.get)[span_47](start_span)[span_47](end_span)
    print("Val log-loss by #trees:", {k: round(v, 4) for k, v in scores.items()})[span_48](start_span)[span_48](end_span)
    if best == 0:[span_49](start_span)[span_49](end_span)
        print("No gain over the bookmaker found -> using 1 tree (essentially the bookmaker).")[span_50](start_span)[span_50](end_span)
    m1 = fit_res(df[df.round_no < c_te], max(best, 1))[span_51](start_span)[span_51](end_span)

    y = te.y_1x2.astype(int).values[span_52](start_span)[span_52](end_span)
    p = m1.predict_proba(te[SERVE_FEATURES], base_margin=margin(te))[span_53](start_span)[span_53](end_span)
    b = te[IMP].values[span_54](start_span)[span_54](end_span)
    print(f"\nTest log-loss model {row_ll(p, y).mean():.4f} | bookmaker {row_ll(b, y).mean():.4f}")[span_55](start_span)[span_55](end_span)
    print(f"Test accuracy (top prob) model {accuracy_score(y, p.argmax(1)):.3%} | "
          f"bookmaker {accuracy_score(y, b.argmax(1)):.3%}")[span_56](start_span)[span_56](end_span)

    # ---- Backtest the serving pick rule ----[span_57](start_span)[span_57](end_span)
    odds = te[ODDS].values[span_58](start_span)[span_58](end_span)
    ev = p * odds - 1[span_59](start_span)[span_59](end_span)
    ok = p >= MIN_P[span_60](start_span)[span_60](end_span)
    pick = np.where(ok, ev, -np.inf).argmax(1)[span_61](start_span)[span_61](end_span)
    pick = np.where(ok.any(1), pick, p.argmax(1))[span_62](start_span)[span_62](end_span)

    def rep(name, k):[span_63](start_span)[span_63](end_span)
        hit = k == y[span_64](start_span)[span_64](end_span)
        prof = np.where(hit, odds[np.arange(len(y)), k] - 1, -1.0)[span_65](start_span)[span_65](end_span)
        print(f"{name:<26} H/D/A {np.bincount(k, minlength=3)} hit {hit.mean():.1%} ROI {prof.mean() * 100:+.1f}%")[span_66](start_span)[span_66](end_span)

    print("\n=== Pick-rule backtest (test rounds) ===")[span_67](start_span)[span_67](end_span)
    rep(f"Value, p >= {MIN_P:.0%}", pick)[span_68](start_span)[span_68](end_span)
    rep("Highest probability", p.argmax(1))[span_69](start_span)[span_69](end_span)
    rep("Lowest odds", odds.argmin(1))[span_70](start_span)[span_70](end_span)
    rep("Highest odds (what you see)", odds.argmax(1))[span_71](start_span)[span_71](end_span)

    # ---- Over/Under: no O/U odds at serve time, so features exclude them ----[span_72](start_span)[span_72](end_span)
    models = {"1x2": m1}[span_73](start_span)[span_73](end_span)
    metrics = {}[span_74](start_span)[span_74](end_span)
    for k in OU_TARGETS:[span_75](start_span)[span_75](end_span)
        m = CalibratedClassifierCV(
            XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=200,
                          max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=10, reg_lambda=3.0, tree_method="hist",
                          random_state=SEED, n_jobs=-1),
            method="sigmoid", cv=TimeSeriesSplit(n_splits=5))[span_76](start_span)[span_76](end_span)
        trn = df[df.round_no < c_te][span_77](start_span)[span_77](end_span)
        m.fit(trn[SERVE_FEATURES], trn[f"y_over_{k}"].astype(int))[span_78](start_span)[span_78](end_span)
        po = m.predict_proba(te[SERVE_FEATURES])[:, 1][span_79](start_span)[span_79](end_span)
        yo = te[f"y_over_{k}"].astype(int).values[span_80](start_span)[span_80](end_span)
        base = np.full(len(yo), trn[f"y_over_{k}"].mean())[span_81](start_span)[span_81](end_span)
        metrics[f"ou_{k}"] = (brier_score_loss(yo, po), brier_score_loss(yo, base))[span_82](start_span)[span_82](end_span)
        print(f"O/U {k}: Brier model {metrics[f'ou_{k}'][0]:.4f} | base-rate {metrics[f'ou_{k}'][1]:.4f}")[span_83](start_span)[span_83](end_span)
        models[f"ou_{k}"] = m[span_84](start_span)[span_84](end_span)

    joblib.dump({"models": models, "features": SERVE_FEATURES, "1x2_features": SERVE_FEATURES,
                 "ou_features": SERVE_FEATURES,
                 "blend_alphas": {"1x2": 1.0, "ou_1.5": 1.0, "ou_2.5": 1.0, "ou_3.5": 1.0},
                 "metrics": metrics, "test_start_round": int(c_te)}, ARTIFACT)[span_85](start_span)[span_85](end_span)
    print(f"\nSaved -> {ARTIFACT}")[span_86](start_span)[span_86](end_span)


if __name__ == "__main__":[span_87](start_span)[span_87](end_span)
    main()[span_88](start_span)[span_88](end_span)
