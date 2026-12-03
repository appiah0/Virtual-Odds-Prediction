"""Flat-stake ROI of every Over/Under side at the REAL odds (vig included), with time split + CI.
Run: python ou_roi.py"""
import numpy as np
import pandas as pd

from features import OU_LINES, add_targets, build_features, fetch_fixtures, get_client


def stats(odds, hit):
    prof = np.where(hit, odds - 1.0, -1.0)
    n = len(prof)
    if n < 50:
        return n, np.nan, np.nan, np.nan, np.nan
    se = prof.std(ddof=1) / np.sqrt(n)
    return n, odds.mean(), hit.mean(), prof.mean() * 100, 1.96 * se * 100


def main():
    df = add_targets(build_features(fetch_fixtures(get_client(), settled=True)))
    df = df[df.home_score.notna() & df.away_score.notna()].reset_index(drop=True)
    total = (df.home_score + df.away_score).values
    mid = df.round_no.median()
    print(f"{len(df)} fixtures | halves split at round_no {mid:.0f}\n")
    print(f"{'bet':<10}{'n':>6}{'avg odds':>9}{'hit%':>7}{'ROI%':>8}{'+-95%':>7}{'ROI 1st':>9}{'ROI 2nd':>9}  verdict")
    for l in OU_LINES:
        thr = int(l[0]) + 1
        for side in ("over", "under"):
            odds = pd.to_numeric(df.get(f"odds_{side}_{l}"), errors="coerce").values
            hit = (total >= thr) if side == "over" else (total < thr)
            ok = np.isfinite(odds) & (odds > 1.0)
            n, ao, hr, roi, ci = stats(odds[ok], hit[ok])
            first = ok & (df.round_no.values < mid)
            second = ok & (df.round_no.values >= mid)
            r1 = stats(odds[first], hit[first])[3]
            r2 = stats(odds[second], hit[second])[3]
            good = np.isfinite(roi) and roi - ci > 0 and r1 > 0 and r2 > 0
            print(f"{side[0].upper()}{int(l[0])}.{l[1]:<7}{n:>6}{ao:>9.2f}{hr * 100:>7.1f}{roi:>+8.2f}{ci:>7.2f}"
                  f"{r1:>+9.2f}{r2:>+9.2f}  {'CANDIDATE' if good else ''}")
    print("\nCANDIDATE = ROI lower bound > 0 AND positive in both halves. Even then, confirm on rounds scraped"
          "\nafter today, and note stakes at ~1.05 odds win pennies and need a very large bankroll.")


if __name__ == "__main__":
    main()
