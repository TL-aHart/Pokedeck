"""
File Name: recommend.py
Course: CMPSC 445 Fall 2026
Project: PokeDeck, Pokemon TCG Pocket counter deck recommender
Description:
    Adapter between the web UI and core.recommender
"""
from core import config, features
from core.utils import normalize_name, load_cards
from core.type_chart import type_advantage
import pandas as pd

from core.recommender import recommend_counter

CARDS = load_cards()
PRIMARY = CARDS[CARDS["is_primary"]]
NAMES = CARDS.set_index("card_id")["name"]
KINDS = CARDS.set_index("card_id")["type"]
TYPES = [t.capitalize() for t in config.ENERGY_TYPES]   # UI labels
ICON_PATH = {"Fire": "a/ad", "Water": "1/11", "Grass": "2/2e", "Lightning": "0/04", "Psychic": "e/ef",
             "Fighting": "4/48", "Darkness": "a/ab", "Metal": "6/64", "Dragon": "8/8a", "Colorless": "1/1d"}
CHART = pd.read_csv(config.TYPE_CHART_CSV, index_col="attacker")
LOOKUP = PRIMARY.set_index("name_key")["card_id"]

def to_elements(ui_type):
    return ui_type.lower()        # UI to data

def to_ui(element):
    return element.capitalize()         # data to UI

def to_card_ids(names):
    return [LOOKUP.get(normalize_name(n)) for n in names]

def type_icon(t):
    return f"https://archives.bulbagarden.net/media/upload/{ICON_PATH[t]}/{t}-attack.png"

def recommend(enemy_type, card_ids, basis, features=None):
    element = to_elements(enemy_type)
    return build_response(recommend_counter(element, card_ids, features), element, basis)

# Helper function
def deck_from_upload(df):
    """returns (enemy_element, deck_feature_row, n_cards, unknown_names) or raises ValueError"""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    if "card_name" not in df.columns:
        raise ValueError("File needs a card_name column.")
    if "count" not in df.columns:
        df["count"] = 1
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1).astype(int)
    df["card_id"] = to_card_ids(df["card_name"])

    unknown = df.loc[df["card_id"].isna(), "card_name"].astype(str).tolist()
    deck_cards = (df.dropna(subset=["card_id"]).groupby("card_id", as_index=False)["count"].sum()
                  .assign(deck_id="upload"))
    pokemon = deck_cards.merge(CARDS[["card_id", "type", "element"]], on="card_id")
    pokemon = pokemon[pokemon["type"] == "pokemon"]
    if pokemon.empty:
        raise ValueError("No Pokémon in the file matched the card list.")
    enemy_el = pokemon.groupby("element")["count"].sum().idxmax()
    decks = pd.DataFrame({"deck_id": ["upload"], "archetype": ["unknown"]})
    feats = features.deck_features(deck_cards, decks, CARDS).drop(columns=["id", "label"])
    return enemy_el, feats, int(deck_cards["count"].sum()), unknown, deck_cards["card_id"].tolist()

def check_deck(deck):
    """Trust but verify, DON'T send the browser a deck that breaks the game rules"""
    unknown = [cid for cid, _ in deck if cid not in NAMES.index]
    total = sum(n for _, n in deck)
    if unknown or total != config.DECK_SIZE or any(n > config.MAX_COPIES for _, n in deck):
        raise ValueError(f"Recommender returned an invalid deck: total={total}, unknown={unknown[:3]}")

def build_response(result, enemy_element, basis):
    counter_el = result["counter_element"]
    counter = to_ui(counter_el)
    check_deck(result["deck"])
    to_cards = lambda keep: [{"n": n, "name": NAMES[cid]} for cid, n in result["deck"] if keep(KINDS[cid])]
    share = type_advantage(CHART, counter_el, enemy_element)
    enemy = to_ui(enemy_element)
    reason = result.get("reason") or (
        f"Nothing hits {enemy} for weakness damage, so high-HP {counter} attackers are the steadiest pick."
        if share == 0 else
        f"{share:.0%} of {enemy} Pokémon are weak to {counter}, so these attackers deal bonus damage.")
    win, conf = result.get("win_prob"), result.get("confidence")
    return {
        "title": result.get("archetype") or f"{counter} Deck",
        "icon": type_icon(counter),
        "reason": reason,
        "basis": basis,
        "winPct": None if win is None else round(win * 100),
        "confidence": "—" if conf is None else "High" if conf >= 0.18 else "Medium" if conf >= 0.1 else "Low",
        "groups": [{"name": "Pokémon", "cards": to_cards(lambda t: t == "pokemon")},
                   {"name": "Trainers", "cards": to_cards(lambda t: t != "pokemon")}],
    }