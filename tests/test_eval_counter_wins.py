"""
File Name: test_eval_counter_wins.py
Course: CMPSC 445 Fall 2026
Description:
Evaluates counter recommendations on the held-out test set while reducing
circularity and separating observed matchup data from imputed 0.5 defaults.

Metrics reported:
1. In-table argmax expected win rate > 0.50 (matches counter_from_matchups).
2. Observed (non-0.5-imputed) matchup coverage for the chosen counter.
3. Non-argmax expected win rate > 0.50 using a fixed archetype-element counter
   (bypasses idxmax() selection bias).
4. Held-out matchup split check (when enough matchup rows exist): trains
   Recommender on 80% of matchups and checks the chosen counter's win rate
   against the true deck archetype on the held-out 20% matchups.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from core import config
from core.recommender import Recommender
from core.utils import NON_FEATURES, load_cards, load_split


def _build_pivots(matchups_df):
    """Returns (filled_table, raw_table_without_fillna) for archetype_a vs archetype_b."""
    if matchups_df is None or len(matchups_df) == 0:
        return None, None
    raw = matchups_df.pivot_table(
        index="archetype_a",
        columns="archetype_b",
        values="win_rate_a",
        aggfunc="mean",
    )
    filled = raw.fillna(0.5)
    return filled, raw


def _expected_win_for_counter(counter_arch, enemy_probs, filled_table):
    if filled_table is None or counter_arch not in filled_table.index:
        return None
    cols = [c for c in enemy_probs.index if c in filled_table.columns]
    if not cols:
        return None
    weights = enemy_probs[cols]
    if weights.sum() <= 0:
        return None
    row = filled_table.loc[counter_arch, cols]
    return float((row * weights).sum() / weights.sum())


def _observed_weight_share(counter_arch, enemy_probs, raw_table):
    """Fraction of enemy_probs weight backed by observed (non-NaN) matchup cells."""
    if raw_table is None or counter_arch not in raw_table.index:
        return 0.0
    cols = [c for c in enemy_probs.index if c in raw_table.columns]
    if not cols:
        return 0.0
    weights = enemy_probs[cols]
    if weights.sum() <= 0:
        return 0.0
    observed_mask = raw_table.loc[counter_arch, cols].notna().astype(float)
    return float((weights * observed_mask).sum() / weights.sum())


def _lookup_direct_win(counter_arch, true_arch, lookup_table):
    if lookup_table is None or pd.isna(true_arch):
        return None
    if counter_arch in lookup_table.index and true_arch in lookup_table.columns:
        val = lookup_table.loc[counter_arch, true_arch]
        return float(val) if pd.notna(val) else None
    return None


def evaluate_counter_wins(split="test", holdout_frac=0.2, random_state=42):
    cards = load_cards()
    chart = pd.read_csv(config.TYPE_CHART_CSV, index_col="attacker")

    archetypes_path = getattr(config, "ARCHETYPES_CSV", None)
    deck_matrix_path = getattr(config, "DECK_MATRIX_CSV", None)
    matchups_path = getattr(config, "MATCHUPS_CLEAN_CSV", None)
    model_path = getattr(config, "ARCHETYPE_MODEL", None)

    archetypes = (
        pd.read_csv(archetypes_path)
        if archetypes_path and Path(archetypes_path).exists()
        else None
    )
    deck_matrix = (
        pd.read_csv(deck_matrix_path)
        if deck_matrix_path and Path(deck_matrix_path).exists()
        else None
    )
    matchups = (
        pd.read_csv(matchups_path)
        if matchups_path and Path(matchups_path).exists()
        else None
    )
    model = (
        joblib.load(model_path)
        if model_path and Path(model_path).exists()
        else None
    )

    rec = Recommender(
        cards=cards,
        chart=chart,
        archetypes=archetypes,
        deck_matrix=deck_matrix,
        matchups=matchups,
        model=model,
    )

    X_eval, y_eval = load_split("decks", split)
    feature_cols = [c for c in X_eval.columns if c not in NON_FEATURES]
    X_features = X_eval[feature_cols]

    archetype_to_el = (
        archetypes.set_index("archetype")["main_element"].to_dict()
        if archetypes is not None and {"archetype", "main_element"}.issubset(archetypes.columns)
        else {}
    )

    filled_all, raw_all = _build_pivots(matchups)

    # Optional held-out matchup split to avoid evaluating on the same table used to pick
    holdout_rec = None
    raw_holdout = None
    if matchups is not None and len(matchups) >= 10:
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(len(matchups))
        cut = max(1, int(len(matchups) * holdout_frac))
        holdout_df = matchups.iloc[perm[:cut]].reset_index(drop=True)
        train_matchups_df = matchups.iloc[perm[cut:]].reset_index(drop=True)

        holdout_rec = Recommender(
            cards=cards,
            chart=chart,
            archetypes=archetypes,
            deck_matrix=deck_matrix,
            matchups=train_matchups_df,
            model=model,
        )
        _, raw_holdout = _build_pivots(holdout_df)

    total = len(X_features)
    argmax_wins_over_50 = 0
    argmax_with_prob = 0
    obs_shares = []

    non_argmax_wins_over_50 = 0
    non_argmax_with_prob = 0

    holdout_wins_over_50 = 0
    holdout_observed_count = 0

    for idx in range(total):
        row_df = X_features.iloc[[idx]]
        true_arch = y_eval.iloc[idx] if y_eval is not None else None
        true_el = (
            archetype_to_el[true_arch]
            if pd.notna(true_arch) and true_arch in archetype_to_el
            else config.ENERGY_TYPES[0]
        )

        # Use true enemy element here so enemy_element isn't leaked from model.predict
        res = rec.counter(
            enemy_element=true_el,
            enemy_card_ids=[],
            enemy_features=row_df,
        )
        win_prob = res.get("win_prob")
        chosen_arch = res.get("archetype")

        if win_prob is not None:
            argmax_with_prob += 1
            if win_prob > 0.5:
                argmax_wins_over_50 += 1

        enemy_probs = rec.read_enemy(
            enemy_element=true_el,
            enemy_card_ids=[],
            enemy_features=row_df,
        )
        if enemy_probs is not None and chosen_arch is not None:
            obs_shares.append(_observed_weight_share(chosen_arch, enemy_probs, raw_all))

        # Non-argmax check: pick a fixed counter archetype for the enemy's main element
        # instead of maximizing over all candidates with idxmax()
        fixed_counter_arch = rec.archetype_for(res.get("counter_element"))
        fixed_exp = (
            _expected_win_for_counter(fixed_counter_arch, enemy_probs, filled_all)
            if enemy_probs is not None and fixed_counter_arch is not None
            else None
        )
        if fixed_exp is not None:
            non_argmax_with_prob += 1
            if fixed_exp > 0.5:
                non_argmax_wins_over_50 += 1

        # Held-out matchup check against true deck archetype (no idxmax over same table)
        if holdout_rec is not None and raw_holdout is not None:
            h_res = holdout_rec.counter(
                enemy_element=true_el,
                enemy_card_ids=[],
                enemy_features=row_df,
            )
            h_arch = h_res.get("archetype")
            direct_h = _lookup_direct_win(h_arch, true_arch, raw_holdout)
            if direct_h is not None:
                holdout_observed_count += 1
                if direct_h > 0.5:
                    holdout_wins_over_50 += 1

    argmax_pct = (
        (argmax_wins_over_50 / argmax_with_prob * 100.0)
        if argmax_with_prob
        else 0.0
    )
    mean_obs_share = (np.mean(obs_shares) * 100.0) if obs_shares else 0.0
    non_argmax_pct = (
        (non_argmax_wins_over_50 / non_argmax_with_prob * 100.0)
        if non_argmax_with_prob
        else 0.0
    )

    print(f"split: {split} (n={total})")
    print(
        f"[1] in-table argmax win_prob > 0.50: "
        f"{argmax_wins_over_50}/{argmax_with_prob} ({argmax_pct:.1f}%)"
    )
    print(
        f"[2] mean observed (non-0.5-imputed) matchup weight on chosen counter: "
        f"{mean_obs_share:.1f}%"
    )
    print(
        f"[3] non-argmax (fixed element counter) expected win > 0.50: "
        f"{non_argmax_wins_over_50}/{non_argmax_with_prob} ({non_argmax_pct:.1f}%)"
    )
    if holdout_rec is not None:
        if holdout_observed_count > 0:
            holdout_pct = holdout_wins_over_50 / holdout_observed_count * 100.0
            print(
                f"[4] held-out matchup direct win > 0.50 (vs true archetype): "
                f"{holdout_wins_over_50}/{holdout_observed_count} ({holdout_pct:.1f}%)"
            )
        else:
            print(
                "[4] held-out matchup direct win > 0.50: "
                "0 overlapping (chosen_counter, true_archetype) pairs in holdout split"
            )

    return {
        "n_total": total,
        "argmax_wins_over_50": argmax_wins_over_50,
        "argmax_with_prob": argmax_with_prob,
        "argmax_pct": argmax_pct,
        "mean_observed_weight_pct": mean_obs_share,
        "non_argmax_wins_over_50": non_argmax_wins_over_50,
        "non_argmax_with_prob": non_argmax_with_prob,
        "non_argmax_pct": non_argmax_pct,
        "holdout_wins_over_50": holdout_wins_over_50,
        "holdout_observed_count": holdout_observed_count,
    }


if __name__ == "__main__":
    evaluate_counter_wins("test")