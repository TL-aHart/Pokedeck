"""
File Name: audit_data.py
Course: CMPSC 445 Fall 2026
Project: PokeDeck, Pokemon TCG Pocket counter deck recommender
Description:
Audits raw deck and matchup data for deck legality, duplicate decklists,
unknown card names, matchup archetype alignment, and archetype counts
"""

from pathlib import Path
import re
import pandas as pd
from core import config


def normalize_label(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Normalize curly apostrophes/quotes and collapse extra whitespace
    cleaned = text.replace("’", "'").replace("`", "'")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def run_data_audit(
        decks_path: Path = config.DECKS_CSV,
        matchups_path: Path = config.MATCHUPS_CSV,
        cards_path: Path | None = getattr(config, "CARDS_CSV", None),
        deck_size: int = getattr(config, "DECK_SIZE", 20),
) -> dict[str, object]:
    report: dict[str, object] = {}

    if not decks_path.exists():
        raise FileNotFoundError(f"Missing decks file: {decks_path}")

    decks = pd.read_csv(decks_path)
    decks["card_name"] = decks["card_name"].map(normalize_label)
    decks["archetype"] = decks["archetype"].map(normalize_label)

    # keep only decks summing to exact deck_size
    deck_totals = decks.groupby("deck_id")["count"].sum()
    legal_ids = set(deck_totals[deck_totals == deck_size].index)
    legal_decks = decks[decks["deck_id"].isin(legal_ids)].copy()
    report["raw_deck_ids"] = int(decks["deck_id"].nunique())
    report["legal_20_card_decks"] = int(len(legal_ids))

    # deduplicate same 20-card decklists (same archetype + same card counts)
    deck_signatures = (
        legal_decks.sort_values(["card_name", "count"])
        .groupby(["deck_id", "archetype"])
        .apply(
            lambda g: tuple(zip(g["card_name"], g["count"])), include_groups=False
        )
        .reset_index(name="signature")
    )
    unique_sigs = deck_signatures.drop_duplicates(
        subset=["archetype", "signature"], keep="first"
    )
    kept_ids = set(unique_sigs["deck_id"])
    dedup_decks = legal_decks[legal_decks["deck_id"].isin(kept_ids)].copy()
    report["duplicate_decks_removed"] = int(
        len(deck_signatures) - len(unique_sigs)
    )
    report["final_unique_decks"] = int(len(kept_ids))

    # card catalog check
    if cards_path and Path(cards_path).exists():
        cards_df = pd.read_csv(cards_path)
        name_col = "name" if "name" in cards_df.columns else "card_name"
        known_cards = set(cards_df[name_col].dropna().map(normalize_label))
        unknown_in_decks = sorted(set(dedup_decks["card_name"]) - known_cards)
        report["unknown_card_names"] = unknown_in_decks
    else:
        report["unknown_card_names"] = []

    # matchup archetype alignment check
    if matchups_path.exists():
        matchups = pd.read_csv(matchups_path)
        matchups["archetype_a"] = matchups["archetype_a"].map(normalize_label)
        matchups["archetype_b"] = matchups["archetype_b"].map(normalize_label)
        deck_archetypes = set(dedup_decks["archetype"].unique())
        matchup_archetypes = set(matchups["archetype_a"]).union(
            set(matchups["archetype_b"])
        )
        unmatched_matchup_arch = sorted(matchup_archetypes - deck_archetypes)
        report["matchup_rows"] = int(len(matchups))
        report["unmatched_matchup_archetypes_count"] = len(unmatched_matchup_arch)
    else:
        report["matchup_rows"] = 0
        report["unmatched_matchup_archetypes_count"] = 0

    # archetype distribution summary
    arch_counts = dedup_decks.groupby("archetype")["deck_id"].nunique()
    report["archetypes_count"] = int(len(arch_counts))
    report["min_decks_per_archetype"] = (
        int(arch_counts.min()) if len(arch_counts) else 0
    )
    report["max_decks_per_archetype"] = (
        int(arch_counts.max()) if len(arch_counts) else 0
    )

    print("=== Automated Data Audit Summary ===")
    for k, v in report.items():
        if k == "unknown_card_names" and len(v) > 15:
            print(f"  {k}: {len(v)} items (first 15: {v[:15]})")
        else:
            print(f"  {k}: {v}")

    return report


if __name__ == "__main__":
    run_data_audit()