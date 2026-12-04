"""Walk-forward test of many model families vs the bookmaker (1X2). Run from ml folder: python model_zoo.py"""
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, XGBRFClassifier

from beat_book import IMP, MIN, PARAMS, SEED, ll, margin
from features import add_targets, build_features, fetch_fixtures, get_client
from train import SERVE_FEATURES

ALPHAS = (0.5, 1.0)
KS = []


def ycol(d):
    return d.y_1x2.astype(int).values


def gbtree(depth, n, lr, feats):
    def f(tr, te):
        m = XGBClassifier(**{**PARAMS, "max_depth": depth, "n_estimators": n, "learning_rate": lr})
        m.fit(tr[feats], ycol(tr), base_margin=margin(tr))
        return m.predict_proba(te[feats], base_margin=margin(te))
    return f


def dart(tr, te):
    m = XGBClassifier(**{**PARAMS, "booster": "dart", "rate_drop": 0.1, "skip_drop": 0.5,
                         "max_depth": 2, "n_estimators": 100, "learning_rate": 0.03})
    m.fit(tr[SERVE_FEATURES], ycol(tr), base_margin=margin(tr))
    return m.predict_proba(te[SERVE_FEATURES], base_margin=margin(te))


def gblinear(tr, te):
    mu, sd = tr[MIN].mean(), tr[MIN].std().replace(0, 1)
    Xtr, Xte = ((tr[MIN] - mu) / sd).fillna(0), ((te[MIN] - mu) / sd).fillna(0)
    m = XGBClassifier(booster="gblinear", objective="multi:softprob", num_class=3,
                      n_estimators=100, learning_rate=0.1, reg_lambda=10.0, random_state=SEED)
    m.fit(Xtr, ycol(tr), base_margin=margin(tr))
    return m.predict_proba(Xte, base_margin=margin(te))


def xgb_rf(tr, te):
    m = XGBRFClassifier(n_estimators=200, max_depth=4, subsample=0.63, colsample_bynode=0.7,
                        min_child_weight=50, random_state=SEED, n_jobs=-1)
    m.fit(tr[SERVE_FEATURES], ycol(tr))
    return m.predict_proba(te[SERVE_FEATURES])


def logistic(tr, te):
    def X(d):
        return np.column_stack([np.log(np.clip(d[IMP].values, 1e-6, 1)),
                                d[["star_diff", "star_sum"]].fillna(0).values])
    m = LogisticRegression(max_iter=1000, C=1.0)
    m.fit(X(tr), ycol(tr))
    return m.predict_proba(X(te))


def power_book(tr, te):
    L, y = np.log(np.clip(tr[IMP].values, 1e-6, 1)), ycol(tr)

    def soft(L, k):
        z = k * L
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    k = minimize_scalar(lambda k: ll(soft(L, k), y).mean(), bounds=(0.5, 1.5), method="bounded").x
    KS.append(k)
    return soft(np.log(np.clip(te[IMP].values, 1e-6, 1)), k)


MODELS = {
    "gbtree d1": gbtree(1, 150, 0.02, MIN),
    "gbtree d3": gbtree(3, 150, 0.02, SERVE_FEATURES),
    "dart": dart,
    "gblinear": gblinear,
    "xgb random forest": xgb_rf,
    "logistic reg": logistic,
    "power-scaled book": power_book,
}


def main():
    print(f"xgboost version {xgb.__version__}")
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))
    df = df[df.y_1x2.notna() & df[IMP].notna().all(axis=1)].reset_index(drop=True)
    rounds = np.sort(df.round_no.unique())
    edges = [rounds[int(len(rounds) * q)] if q < 1 else rounds.max() + 1 for q in (.5, .6, .7, .8, .9, 1.0)]
    print(f"{len(df)} rows | 5 walk-forward folds\n")

    diffs = {}
    for k in range(5):
        tr = df[df.round_no < edges[k]]
        te = df[(df.round_no >= edges[k]) & (df.round_no < edges[k + 1])]
        y, book = ycol(te), te[IMP].values
        base = ll(book, y)
        preds = {}
        for name, fn in MODELS.items():
            try:
                preds[name] = fn(tr, te)
            except Exception as e:  # keep going if one family fails
                print(f"[fold {k}] {name} failed: {e}")
        preds["ENSEMBLE (all)"] = np.mean(list(preds.values()), axis=0)
        for name, px in preds.items():
            for a in ALPHAS:
                diffs.setdefault((name, a), []).append(base - ll((1 - a) * book + a * px, y))

    print(f"power-scaled book exponent k per fold: {[round(k, 3) for k in KS]} (1.000 = no bias)\n")
    rng = np.random.default_rng(SEED)
    print(f"{'model':<20}{'blend':>6}{'gain/row':>11}{'95% CI':>22}{'folds+':>8}  verdict")
    winners = []
    for (name, a), folds in diffs.items():
        d = np.concatenate(folds)
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wins = sum(f.mean() > 0 for f in folds)
        ok = lo > 0 and wins >= 4
        if ok:
            winners.append((d.mean(), name, a))
        print(f"{name:<20}{a:>6.2f}{d.mean():>+11.5f}  [{lo:+.5f}, {hi:+.5f}]{wins:>6}/5  "
              f"{'BEATS BOOK' if ok else ''}")
    print()
    if winners:
        g, n, a = max(winners)
        print(f"RESULT: {n} at blend {a} beats the bookmaker (gain {g:+.5f}/row).")
    else:
        print("RESULT: no model family beats the bookmaker -> keep 1X2 blend alpha = 0.")


if __name__ == "__main__":
    main()
