"""Walk-forward test: can ANY noise-reduced XGBoost variant beat the bookmaker on 1X2?
Run from the ml folder:  python beat_book.py"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from features import add_targets, build_features, fetch_fixtures, get_client
from train import SERVE_FEATURES

IMP = ["imp_home", "imp_draw", "imp_away"]
SEED, K_SHRINK = 42, 30
MIN = ["star_diff", "star_sum", "vig_1x2"]
PAIR = ["pair_res_h", "pair_res_d", "pair_res_a"]
PARAMS = dict(objective="multi:softprob", num_class=3, n_estimators=150, max_depth=1,
              learning_rate=0.02, subsample=0.7, colsample_bytree=0.8, min_child_weight=50,
              reg_lambda=20.0, tree_method="hist", random_state=SEED, n_jobs=-1)
VARIANTS = {
    "V1 minimal": MIN,
    "V2 +form": SERVE_FEATURES,
    "V3 minimal+pair": MIN + PAIR,
    "V4 +form+pair": SERVE_FEATURES + PAIR,
}
ALPHAS = (0.25, 0.5, 1.0)


def add_pair_memory(d):
    """Shrunken running (actual - implied) per matchup, from PAST rounds only."""
    d = d.copy()
    key = d.league.astype(str) + "|" + d.home_team.astype(str) + "|" + d.away_team.astype(str)
    for i, c in enumerate(("h", "d", "a")):
        r = (d.y_1x2 == i).astype(float) - d[IMP[i]]
        past_sum = r.groupby(key).cumsum().groupby(key).shift(1).fillna(0.0)
        past_n = r.notna().astype(float).groupby(key).cumsum().groupby(key).shift(1).fillna(0.0)
        d[f"pair_res_{c}"] = past_sum / (past_n + K_SHRINK)
    return d


def margin(d):
    return np.log(np.clip(d[IMP].values, 1e-6, 1))


def ll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def main():
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))
    df = df[df.y_1x2.notna() & df[IMP].notna().all(axis=1)].reset_index(drop=True)
    df = add_pair_memory(df)
    rounds = np.sort(df.round_no.unique())
    edges = [rounds[int(len(rounds) * q)] if q < 1 else rounds.max() + 1 for q in (.5, .6, .7, .8, .9, 1.0)]
    print(f"{len(df)} rows | 5 walk-forward folds\n")

    diffs = {}  # (variant, alpha) -> list of per-fold arrays (book_ll - model_ll; >0 = model better)
    for k in range(5):
        tr = df[df.round_no < edges[k]]
        te = df[(df.round_no >= edges[k]) & (df.round_no < edges[k + 1])]
        y, book = te.y_1x2.astype(int).values, te[IMP].values
        base_ll = ll(book, y)
        for name, feats in VARIANTS.items():
            m = XGBClassifier(**PARAMS)
            m.fit(tr[feats], tr.y_1x2.astype(int), base_margin=margin(tr))
            px = m.predict_proba(te[feats], base_margin=margin(te))
            for a in ALPHAS:
                p = (1 - a) * book + a * px
                diffs.setdefault((name, a), []).append(base_ll - ll(p, y))

    rng = np.random.default_rng(SEED)
    print(f"{'variant':<18}{'blend':>6}{'gain/row':>11}{'95% CI':>22}{'folds+':>8}  verdict")
    best = (0.0, None)
    for (name, a), folds in diffs.items():
        d = np.concatenate(folds)
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wins = sum(f.mean() > 0 for f in folds)
        ok = lo > 0 and wins >= 4
        if ok and d.mean() > best[0]:
            best = (d.mean(), (name, a))
        print(f"{name:<18}{a:>6.2f}{d.mean():>+11.5f}  [{lo:+.5f}, {hi:+.5f}]{wins:>6}/5  "
              f"{'BEATS BOOK' if ok else ''}")
    print()
    if best[1]:
        print(f"RESULT: {best[1][0]} at blend {best[1][1]} beats the bookmaker out-of-sample.")
    else:
        print("RESULT: no variant beats the bookmaker -> recommended 1X2 blend alpha = 0.")


if __name__ == "__main__":
    main()
