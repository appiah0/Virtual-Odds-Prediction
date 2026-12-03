"""Predict probabilities for pre-match rows.

CLI:   python predict.py              # all unsettled rows in Supabase
       python predict.py --round 180  # one round only
API:   from predict import predict_dataframe
""[span_89](start_span)"[span_89](end_span)
import argparse[span_90](start_span)[span_90](end_span)

import joblib[span_91](start_span)[span_91](end_span)
import numpy as np[span_92](start_span)[span_92](end_span)
import pandas as pd[span_93](start_span)[span_93](end_span)

from features import build_features, fetch_fixtures, get_client[span_94](start_span)[span_94](end_span)

ARTIFACT = "instant_football_xgb.joblib[span_95](start_span)"[span_95](end_span)
_bundle = None[span_96](start_span)[span_96](end_span)


def load_bundle(path=ARTIFACT):[span_97](start_span)[span_97](end_span)
    global _bundle[span_98](start_span)[span_98](end_span)
    if _bundle is None:[span_99](start_span)[span_99](end_span)
        _bundle = joblib.load(path)[span_100](start_span)[span_100](end_span)
    return _bundle[span_101](start_span)[span_101](end_span)


def predict_dataframe(new_df, history_df=None, path=ARTIFACT):[span_102](start_span)[span_102](end_span)
    """new_df: pre-match rows (outcome/scores may be null).
    history_df: settled fixtures used for rolling form (fetched from Supabase if None).""[span_103](start_span)"[span_103](end_span)
    bundle = load_bundle(path)[span_104](start_span)[span_104](end_span)
    new_df = new_df.copy()[span_105](start_span)[span_105](end_span)
    if history_df is None:[span_106](start_span)[span_106](end_span)
        history_df = fetch_fixtures(get_client(), settled=True)[span_107](start_span)[span_107](end_span)
    history_df = history_df.copy()[span_108](start_span)[span_108](end_span)
    if "fixture_key" in new_df and "fixture_key" in history_df:[span_109](start_span)[span_109](end_span)
        history_df = history_df[~history_df["fixture_key"].isin(new_df["fixture_key"])][span_110](start_span)[span_110](end_span)
    # Never let a new row's own result (if present) influence its features.[span_111](start_span)[span_111](end_span)
    new_df[["home_score", "away_score", "outcome"]] = None[span_112](start_span)[span_112](end_span)
    new_df["_new"], history_df["_new"] = True, False[span_113](start_span)[span_113](end_span)
    if "id" not in new_df:[span_114](start_span)[span_114](end_span)
        new_df["id"] = range(10**9, 10**9 + len(new_df))[span_115](start_span)[span_115](end_span)

    feats = build_features(pd.concat([history_df, new_df], ignore_index=True))[span_116](start_span)[span_116](end_span)
    feats = feats[feats["_new"].astype(bool)].reset_index(drop=True)[span_117](start_span)[span_117](end_span)
    X = feats[bundle["features"]][span_118](start_span)[span_118](end_span)

    out = feats[[c for c in ("fixture_key", "round_no", "league", "home_team", "away_team")
                 if c in feats.columns]].copy()[span_119](start_span)[span_119](end_span)
    imp = feats[["imp_home", "imp_draw", "imp_away"]].astype(float)[span_120](start_span)[span_120](end_span)
    if imp.isna().any().any():[span_121](start_span)[span_121](end_span)
        raise ValueError("Some rows have no 1X2 odds (odds_home/draw/away). "
                         "The 1X2 model is anchored to the odds, so it cannot score them.")[span_122](start_span)[span_122](end_span)
    margin = np.log(np.clip(imp.values, 1e-6, 1))[span_123](start_span)[span_123](end_span)
    try:[span_124](start_span)[span_124](end_span)
        p = bundle["models"]["1x2"].predict_proba(X, base_margin=margin)[span_125](start_span)[span_125](end_span)
    except TypeError:  # older calibrated artifact[span_126](start_span)[span_126](end_span)
        p = bundle["models"]["1x2"].predict_proba(X)[span_127](start_span)[span_127](end_span)
    out["home_win_pct"], out["draw_pct"], out["away_win_pct"] = (p * 100).round(1).T[span_128](start_span)[span_128](end_span)
    out["pick_1x2"] = pd.Series(p.argmax(1)).map({0: "Home", 1: "Draw", 2: "Away"})[span_129](start_span)[span_129](end_span)
    # Value pick: best expected return per outcome (p * odds - 1), not highest probability[span_130](start_span)[span_130](end_span)
    odds = feats[["odds_home", "odds_draw", "odds_away"]].astype(float).values[span_131](start_span)[span_131](end_span)
    ev = np.nan_to_num(p * odds - 1, nan=-1.0)[span_132](start_span)[span_132](end_span)
    out["ev_home_pct"], out["ev_draw_pct"], out["ev_away_pct"] = (ev * 100).round(1).T[span_133](start_span)[span_133](end_span)
    labels = np.array(["Home", "Draw", "Away"])[span_134](start_span)[span_134](end_span)
    out["value_pick"] = np.where(ev.max(1) >= 0.05, labels[ev.argmax(1)], "No bet")[span_135](start_span)[span_135](end_span)
    for k in ("1.5", "2.5", "3.5"):[span_136](start_span)[span_136](end_span)
        po = bundle["models"][f"ou_{k}"].predict_proba(X)[:, 1][span_137](start_span)[span_137](end_span)
        out[f"under_{k}_pct"] = ((1 - po) * 100).round(1)[span_138](start_span)[span_138](end_span)
        out[f"over_{k}_pct"] = (po * 100).round(1)[span_139](start_span)[span_139](end_span)
    return out[span_140](start_span)[span_140](end_span)


def main():[span_141](start_span)[span_141](end_span)
    ap = argparse.ArgumentParser()[span_142](start_span)[span_142](end_span)
    ap.add_argument("--round", type=int, default=None)[span_143](start_span)[span_143](end_span)
    args = ap.parse_args()[span_144](start_span)[span_144](end_span)
    upcoming = fetch_fixtures(get_client(), settled=False)[span_145](start_span)[span_145](end_span)
    if args.round is not None:[span_146](start_span)[span_146](end_span)
        upcoming = upcoming[upcoming["round_no"] == args.round][span_147](start_span)[span_147](end_span)
    if upcoming.empty:[span_148](start_span)[span_148](end_span)
        print("No pre-match rows found.")[span_149](start_span)[span_149](end_span)
        return[span_150](start_span)[span_150](end_span)
    pd.set_option("display.width", 220, "display.max_columns", None)[span_151](start_span)[span_151](end_span)
    print(predict_dataframe(upcoming).to_string(index=False))[span_152](start_span)[span_152](end_span)


if __name__ == "__main__":[span_153](start_span)[span_153](end_span)
    main()[span_154](start_span)[span_154](end_span)
