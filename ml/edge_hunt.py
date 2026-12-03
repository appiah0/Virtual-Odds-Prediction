"""Hunt for ANY real mispricing: per-pairing calibration, every market, and round-to-round dependence.
Run: python edge_hunt.py   (needs the same SUPABASE_* env vars)"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from features import OU_LINES, add_targets, build_features, fetch_fixtures, get_client

IMP = ["imp_home", "imp_draw", "imp_away"]


def zscore(p, hit):
    m = p.notna()
    p, hit = p[m], hit[m]
    if len(p) < 30:
        return len(p), np.nan
    return len(p), (hit.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum())


def main():
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))
    df = df[df.y_1x2.notna()].reset_index(drop=True)
    total = df.home_score + df.away_score
    print(f"{len(df)} settled fixtures\n")

    # ---- A. Per-pairing calibration (odds are fixed per pairing, so each pair is a repeated experiment)
    d = df[df[IMP].notna().all(axis=1)]
    rows = []
    for (lg, h, a), g in d.groupby(["league", "home_team", "away_team"]):
        if len(g) < 15:
            continue
        O = np.bincount(g.y_1x2.astype(int), minlength=3).astype(float)
        E = g[IMP].values.sum(0)
        s = ((O - E) ** 2 / E).sum()
        rows.append(dict(league=lg, home=h, away=a, n=len(g), chi2=s, p=chi2.sf(s, 2),
                         obs=np.round(O / len(g), 2).tolist(), exp=np.round(E / len(g), 2).tolist()))
    pr = pd.DataFrame(rows)
    k = len(pr)
    z = (pr.chi2.sum() - 2 * k) / np.sqrt(4 * k)
    print(f"=== A. Pairings (n>=15): {k} pairs ===")
    print(f"Pairs with p<0.05: {(pr.p < 0.05).mean():.1%} (chance alone gives 5%) | "
          f"overall z={z:+.2f} (p={norm.sf(z):.3f})")
    pr["bonferroni_p"] = (pr.p * k).clip(upper=1)
    print(pr.sort_values("p").head(8)[["league", "home", "away", "n", "obs", "exp", "p", "bonferroni_p"]]
          .to_string(index=False))
    print("Only a Bonferroni p < 0.05 is a real pairing-level mispricing.\n")

    # ---- B. Every market: observed vs implied, z-scores
    print("=== B. Market calibration (z = (actual - implied)/sd, |z|>3 is notable) ===")
    for lg in ["ALL"] + sorted(df.league.dropna().unique()):
        s = df if lg == "ALL" else df[df.league == lg]
        t = total[s.index]
        out = {}
        for i, name in enumerate(["Home", "Draw", "Away"]):
            out[name] = zscore(s[IMP[i]], s.y_1x2 == i)[1]
        for l in OU_LINES:
            out[f"O{l[0]}.{l[1]}"] = zscore(s[f"imp_over_{l}"], t >= int(l[0]) + 1)[1]
        out["GG"] = zscore(s["imp_gg"], (s.home_score > 0) & (s.away_score > 0))[1]
        print(f"{lg:<8}" + "  ".join(f"{k}:{v:+.1f}" for k, v in out.items() if not np.isnan(v)))
    print()

    # ---- C. Round-to-round dependence (is the RNG streaky / seeded badly?)
    print("=== C. Autocorrelation of per-round residuals (z = r*sqrt(n)) ===")
    d = d.assign(res_home=(d.y_1x2 == 0) - d.imp_home, res_draw=(d.y_1x2 == 1) - d.imp_draw,
                 goals=d.home_score + d.away_score)
    for lg, g in d.groupby("league"):
        r = g.groupby("round_no")[["res_home", "res_draw", "goals"]].mean()
        for c in r.columns:
            s = r[c] - r[c].mean()
            zs = {lag: s.autocorr(lag) * np.sqrt(len(s)) for lag in (1, 2, 3)}
            print(f"{lg:<8}{c:<10}" + "  ".join(f"lag{l}:{v:+.1f}" for l, v in zs.items()))
    print("\nAcross ~100 numbers a few |z|>2 happen by chance; only |z|>3.5 deserves follow-up,"
          "\nand then it must hold on rounds scraped AFTER today before you trust it.")


if __name__ == "__main__":
    main()
