#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File Name: test_recommender.py
Course: CMPSC 445 Fall 2026
Description:
    1. Cards-only mode: Every enemy type gets a legal 20-card deck;
    2. Known enemy cards can change the counter type; and
    3. Deck mode: In memory, decks + matchups + classifier (format check only/not written)
Run: pytest tests
"""

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import main
from core import config, features
from core.clean_data import clean_decks
from core.recommender import Recommender
from core.utils import load_cards

# generates a recommender
@pytest.fixture(scope="module")
def rec():
    if not config.TYPE_CHART_CSV.exists():
        main.run()
    return Recommender(load_cards(), pd.read_csv(config.TYPE_CHART_CSV,
                                                 index_col="attacker"))

# determines if a recommended deck is legal
def legal(rec, deck):
    names = rec.cards.set_index("card_id")["name_key"]
    per_name = pd.Series({cid: n for cid, n in deck}).groupby(names).sum()
    return (sum(n for _, n in deck) == config.DECK_SIZE and 
        per_name.max() <= config.MAX_COPIES)

# tests whether a recommended deck is well-formed and legally playable
@pytest.mark.parametrize("enemy", config.ENERGY_TYPES)
def test_cards_only_deck_is_legal(rec, enemy):
    result = rec.counter(enemy,[])
    assert result["counter_element"] in config.ENERGY_TYPES
    assert legal(rec, result["deck"])
    assert any(rec.cards.set_index("card_id").loc[cid, "stage"] == "basic"
               for cid, _ in result["deck"])

# tests whether a recommended deck counters the opponent's main element
def test_counter_hits_weakness(rec):
    def get_counter(element):
        return rec.counter(element)["counter_element"]
    assert get_counter("fire") == "water"
    assert get_counter("grass") == "fire"
    assert get_counter("metal") == "fire"
    test = get_counter("darkness")
    assert test == "fighting" or test == "grass"
    test = get_counter("fighting")
    assert test == "grass" or test == "psychic"
    test = get_counter("water")
    assert test == "metal" or test == "lightning"
    test = get_counter("psychic")
    assert test == "darkness" or test == "metal"
    test = get_counter("lightning")
    assert test == "fighting"
    test = get_counter("colorless")
    assert test == "fighting" or test == "lightning"
    # dragon doesnt have a weakness

def test_deck_mode_with_in_memory_decks(rec):
    cards = rec.cards
    rows = []
    fillers = ["hand scope", "pokedex", "misty", "blaine", "koga", "brock",
               "erika", "lt. surge", "blue", "leaf"]
    # build decks for 
    for element in ["fire", "water", "grass"]:
        base = rec.build_deck(element, None)
        for d in range(config.MIN_DECKS_PER_ARCHETYPE + 2):
            # every deck should be unique as clean_decks drops duplicates
            deck = base[:-1] + [(base[-1][0], 1), (rec.lookup[fillers[d]], 1)]
            for cid, n in deck:
                rows.append({
                    "deck_id": f"{element}{d}",
                    "archetype": f"{element} deck",
                    "card_name": cards.set_index("card_id").loc[cid, "name"],
                    "count": n
                })
    decks, deck_cards = clean_decks(pd.DataFrame(rows), cards)
    decks = decks.merge(features.main_attackers(deck_cards, cards), 
                        on="deck_id")
    dataset = features.deck_features(deck_cards, decks, cards)
    matrix = features.deck_matrix(deck_cards, decks)
    archetypes = decks.groupby("archetype").agg(n_decks=("deck_id", "size"),
                                                main_element=("main_element",
                                                    lambda s: s.mode()[0])
                                                ).reset_index()
    matchups = pd.DataFrame({
        "archetype_a": ["water deck", "fire deck", "grass deck"],
        "archetype_b": ["fire deck", "grass deck", "water deck"],
        "win_rate_a": [0.6, 0.6, 0.6]
        })
    matchups = pd.concat([matchups, matchups.rename(columns={
        "archetype_a": "archetype_b",
        "archetype_b": "archetype_a"
        }).assign(win_rate_a=0.4)])
    X = dataset.drop(columns=["id", "label"])
    model = RandomForestClassifier(n_estimators=50, random_state=0).fit(X,
                                                            dataset["label"])
    full = Recommender(cards, rec.chart, archetypes, matrix, matchups, model)
    
    # test decks against the model
    result = full.counter("fire", [], X.iloc[[0]])
    assert result["archetype"] == "water deck"
    assert result["win_prob"] == pytest.approx(0.6, abs=0.1) and (0 < 
        result["confidence"] <= 1)
    # ensure the recommended deck is legal
    assert legal(rec, result["deck"])
    
    # dragon line
    charizard_line = [cid for cid, _ in rec.build_deck("fire", None)][:3]
    assert full.counter("fire", charizard_line)["archetype"] == "water deck" # scout mode

    # a staple-only scout must not override the chosen type
    staple = rec.lookup["poke ball"]
    assert full.counter("water", [staple])["counter_element"] == rec.counter("water")["counter_element"]

    # "other" is never picked, even when it's the biggest group
    big_other = pd.concat([archetypes, pd.DataFrame(
        [{"archetype": config.OTHER_LABEL, "n_decks": 99, "main_element": "water"}])])
    assert Recommender(rec.cards, rec.chart, big_other, matrix).archetype_for("water") == "water deck"