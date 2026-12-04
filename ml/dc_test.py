"""Does Double Chance add information to the 1X2 probabilities? (no model fitting involved)
Run from the ml folder: python dc_test.py"""
import numpy as np

from features import add_targets, build_features, fetch_fixtures, get_client

IMP = ["imp_home", "imp_draw", "imp_away"]
DC = ["odds_1x", "odds_12", "odds_2x"]


def ll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def main():
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))
    ok = df.y_1x2.notna() & df[IMP].notna().all(axis=1) & df[DC].gt(1.0).all(axis=1)
    d = df[ok].reset_index(drop=True)
    print(f"{len(d)} rows with 1X2 + all three Double Chance odds\n")
    if len(d) < 500:
        print("Too few rows have Double Chance odds to test.")
        return

    a, b, c = (1.0 / d[k] for k in DC)
    s = (a + b + c) / 2.0                     # the three DC events cover each outcome twice
    a, b, c = a / s, b / s, c / s             # P(1X), P(12), P(X2)
    p_dc = np.clip(np.column_stack([1 - c, 1 - b, 1 - a]), 1e-6, None)
    p_dc /= p_dc.sum(axis=1, keepdims=True)
    book = d[IMP].values
    y = d.y_1x2.astype(int).values
    print(f"Mean |DC-implied - 1X2-implied| probability gap: {np.abs(p_dc - book).mean() * 100:.2f} points")

    base = ll(book, y)
    mid = d.round_no.median()
    rng = np.random.default_rng(42)
    print(f"\n{'DC weight':<10}{'log-loss':>10}{'gain/row':>11}{'95% CI':>22}{'1st half':>10}{'2nd half':>10}")
    print(f"{'0 (book)':<10}{base.mean():>10.5f}")
    for w in (0.25, 0.5, 0.75, 1.0):
        p = (1 - w) * book + w * p_dc
        diff = base - ll(p, y)
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(3000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        h1, h2 = diff[d.round_no.values < mid].mean(), diff[d.round_no.values >= mid].mean()
        flag = "  <- DC adds information" if lo > 0 and h1 > 0 and h2 > 0 else ""
        print(f"{w:<10.2f}{ll(p, y).mean():>10.5f}{diff.mean():>+11.5f}  [{lo:+.5f}, {hi:+.5f}]"
              f"{h1:>+10.5f}{h2:>+10.5f}{flag}")
    acc_b, acc_d = (book.argmax(1) == y).mean(), (p_dc.argmax(1) == y).mean()
    print(f"\nTop-pick accuracy: 1X2 odds {acc_b:.2%} | DC-implied {acc_d:.2%}")


if __name__ == "__main__":
    main()
