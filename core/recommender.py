"""
File name: recommender.py
Course: CMPSC 445 Fall 2026
Description:
    recommend_counter(enemy_element, enemy_card_ids, enemy_features=None):
        counter deck for the web app
        step 1 (read the enemy): archetype classifier on deck features, else
            element + known card
        step 2 (pick the counter): Expected win rate from matchups,
            else weaknesses + type chart
        step 3 (build the deck): real deck closest to the archetype centroid,
            otherwise built from the card pool
    train_archetype_model: random forest on the decks split, grid search over
        the train folds, val check, test report
    Deck modes switch on after data/raw/decks.csv exists and main.py has run
"""

import joblib
import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit

from core import config
from core.type_chart import type_advantage
from core.utils import NON_FEATURES, load_cards, load_split
from core.explore_data import explore_confusion_matrix

STAPLES = ["professor's research", "poke ball", "sabrina", "giovanni",
            "x speed", "potion", "red card", "cyrus"]
MAX_POKEMON = 12        # rest of the 20 goes to trainers
MAX_LINES = 3           # evolution lines per deck
WEAK_PENALTY = 0.5      # how much our own weakness against the enemy counts 
                        #   against a type
PRIOR_WEIGHT = 2        # known enemy cards vs type chart prior (pseudo counts)
GRID = {"max_depth": [None, 8, 16], "min_samples_leaf": [1,2,4],
        "max_features": ["sqrt", 0.5]}

# --------- Training --------

# trains the model on a set of pokemon decks
def train_archetype_model (name="decks"):
    # steps: grid search on the train folds, check on val, refit on train + val, 
    #  report test, save
    train = pd.read_csv(config.SPLIT_DIR / f"{name}_train.csv")
    # prepare training and test sets
    X_train, y_train = train.drop(columns=NON_FEATURES), train["label"]
    X_val, y_val = load_split(name, "val")
    X_test, y_test = load_split(name, "test")
    
    # search 
    search = GridSearchCV(RandomForestClassifier(n_estimators=300, class_weight
                                                ="balanced", random_state
                                                 =config.RANDOM_STATE),
                          GRID, cv=PredefinedSplit(train["fold"]),
                          scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    val_pred = search.predict(X_val)
    # report best params
    print(f"recommender: best params {search.best_params_}, cv macro F1 {search.best_score_:.3f}")
    print(f"recommender: val accuracy {accuracy_score(y_val, val_pred):.3f}, macro F1 "
        f"{f1_score(y_val, val_pred, average='macro'):.3f}")
    
    # train the random forest classifier
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", 
                random_state=config.RANDOM_STATE, **search.best_params_).fit(
                    pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    baseline=DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test)
    test_pred = model.predict(X_test)
    explore_confusion_matrix(y_test, test_pred)
    
    # test the model against the baseline
    print(f"recommender: test accuracy {accuracy_score(y_test, test_pred):.3f} "
        f"(with majority baseline {baseline:.3f}), macro F1 "
        f"{f1_score(y_test, test_pred, average='macro'):.3f}")
    
    # write the configuration
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.ARCHETYPE_MODEL)
    return model

# ------ Recommender -------
class Recommender:
    def __init__(self, cards, chart, archetypes=None, deck_matrix=None, matchups=None, model=None):
        self.cards = cards
        self.chart = chart
        self.primary = cards[cards["is_primary"]]
        self.lookup = self.primary.set_index("name_key")["card_id"] 
        self.archetypes = archetypes                # archetypes, n_decks, main_attacker, main_element
        self.deck_matrix = deck_matrix              # id, card ids, label
        self.matchups = matchups                    # archetype_a, archetype_b, win_rate_a
        self.model = model                          # archetype classifier on deck features
        
    # determine a counter for an enemy deck
    def counter(self, enemy_element, enemy_card_ids = [], enemy_features=None):
        enemy_probs = self.read_enemy(enemy_element, enemy_card_ids, enemy_features)
        if enemy_probs is not None and self.matchups is not None and len(self.matchups):
            return self.counter_from_matchups(enemy_probs)
        
        counter_el, reason = self.counter_element(enemy_element, enemy_card_ids)
        # determine the archetype if the deck exists
        if self.deck_matrix is not None:
            archetype = self.archetype_for(counter_el)
            if archetype is not None:
                return self.result(counter_el, archetype, self.typical_deck(archetype), 
                    reason=reason)
        
        return self.result(counter_el, None, self.build_deck(counter_el, enemy_element), 
            reason=reason)
            
    # determines who we are playing against
    def read_enemy(self, enemy_element, enemy_card_ids, enemy_features):
        # Series archetype -> probability, or None when the input can't identify a deck
        if self.model is not None and enemy_features is not None:
            X = enemy_features.reindex(columns=self.model.feature_names_in_, fill_value=0)
            probs = pd.Series(self.model.predict_proba(X)[0], index=self.model.classes_)
            return self._normalize(probs.drop(config.OTHER_LABEL, errors="ignore"))
        if self.deck_matrix is not None and enemy_card_ids:
            pokemon = set(self.cards.loc[self.cards["type"] == "pokemon", "card_id"])
            known = [c for c in enemy_card_ids if c in pokemon and c in self.deck_matrix.columns]
            if known:
                seen = (self.deck_matrix[known] > 0).mean(axis=1).groupby(self.deck_matrix["label"]).mean()
                seen = seen.drop(config.OTHER_LABEL, errors="ignore")
                if self.archetypes is not None:
                    same = self.archetypes.loc[self.archetypes["main_element"] == enemy_element, "archetype"]
                    seen = seen[seen.index.isin(same)]
                return self._normalize(seen)
        return None
        # by default return None

    @staticmethod
    def _normalize(probs):
        return probs / probs.sum() if len(probs) and probs.sum() > 0 else None
        
    # determine counter from scraped win rates
    def counter_from_matchups(self, enemy_probs):
        table = self.matchups.pivot_table(index="archetype_a", columns="archetype_b", 
            values="win_rate_a")
        table = table.reindex(columns=enemy_probs.index).fillna(0.5)    # unknown matchup = coin flip
        expected = table.mul(enemy_probs, axis=1).sum(axis=1) / enemy_probs.sum()
        best = expected.idxmax()
        enemy = enemy_probs.idxmax()
        counter_el = self.archetypes.set_index("archetype").loc[best, "main_element"]
        reason = (f"Most likely facing {enemy} ({enemy_probs.max():.0%}). {best} " 
            f"wins about {expected[best]:.0%} of those games.")
        return self.result(counter_el, best, self.typical_deck(best), 
                           win_prob=float(expected[best]), 
                           confidence=float(enemy_probs.max()), reason=reason)
    
    # counter from card weaknesses (no win rate data)
    def counter_element(self, enemy_element, enemy_card_ids):
        seen = self.cards[self.cards["card_id"].isin(enemy_card_ids) & (self.cards["type"] == "pokemon")]
        scores = {}
        for a in config.ENERGY_TYPES:
            prior = type_advantage(self.chart, a, enemy_element)
            hits = (seen["weakness"] == a).sum()
            offense = (PRIOR_WEIGHT * prior + hits) / (PRIOR_WEIGHT + len(seen))    # chart prior, updates by seen cards
            defense = type_advantage (self.chart, enemy_element, a)                 # player type weak to theirs
            scores[a] = (offense - WEAK_PENALTY * defense, self.pool_strength(a))
        best = max(scores, key=scores.get)
        reason = None
        if len(seen):
            hits = int((seen["weakness"] == best).sum())
            reason = (f"{hits} of the {len(seen)} enemy Pokemon you saw are weak to "
                f"{best.capitalize()}." if hits else None)
        return best, reason
    
    # determines the strength of a pool of cards
    def pool_strength(self, element):
        lines = self.evolution_lines(element, None)
        return lines[0][0] if lines else -np.inf
    
    # generates a typical deck based on the deck's archetype
    def typical_deck(self, archetype):
        rows = self.deck_matrix[self.deck_matrix["label"] == archetype].drop(
            columns=["id", "label"])
        best = ((rows - rows.mean()) ** 2).sum(axis=1).idxmin()
        deck = rows.loc[best]
        return self.order([(cid, int(n)) for cid, n in deck[deck > 0].items()])
    
    # build deck from the card pool
    def card_score(self, card, enemy_element):
        # determines card score based on its usability and flexibility
        score = card["health"] + 30 * card["is_ex"] - 10 * card["retreatCost"]
        return (score - 40 if enemy_element and 
                card["weakness"] == enemy_element else score)
    
    def evolution_lines(self, element, enemy_element):
        #[(score, [basic, stage 1, stage 2 card ids])], best first. Line is scored by its top card
        pokemon = self.primary[self.primary["type"] == "pokemon"].set_index("name_key")
        lines = []
        # find top cards from the pokemon element
        for key, top in pokemon[pokemon["element"] == element].iterrows():
            line, card = [top["card_id"]], top
            while card["evolvesFrom"]:
                if card["evolvesFrom"] not in pokemon.index:        # fossil or missing card
                    line = None
                    break
                card = pokemon.loc[card["evolvesFrom"]]
                line.insert(0, card["card_id"])
            if line:
                lines.append((self.card_score(top, enemy_element) - 15 * (len(line) - 1), line))
        
        return sorted(lines, key=lambda x: x[0], reverse=True)
    
    # builds a deck from the primary element, enemy element and known staples
    def build_deck(self, element, enemy_element):
        # initialize deck and number of lines
        deck = {}
        n_lines = 0
        # populate deck with valid evolution lines
        for _, line in self.evolution_lines(element, enemy_element):
            if any(cid in deck for cid in line) or (sum(deck.values()) + 2 * 
                len(line) > MAX_POKEMON):
                continue
            deck.update({cid: 2 for cid in line})
            n_lines += 1
            if n_lines == MAX_LINES:
                break
        # get the staple cards and modify them
        staples = list(STAPLES)
        
        if any(len(line) == 3 for _, line in self.evolution_lines(element, None) 
               if line[-1] in deck):
            staples.insert(2, "rare candy")
        for key in staples:
            if key in self.lookup.index and sum(deck.values()) < config.DECK_SIZE:
                deck[self.lookup[key]] = min(2, config.DECK_SIZE - sum(deck.values()))
        # handle failed deck build
        if sum(deck.values()) != config.DECK_SIZE:
            raise ValueError(f"could not fill a {element} deck ({sum(deck.values())}) cards")
        
        return self.order(list(deck.items()))
    
    # most common archetype whose main attacker is this element
    def archetype_for(self, element):
        if self.archetypes is None:
            return None
        rows = self.archetypes[(self.archetypes["main_element"] == element) & (self.archetypes["archetype"] != config.OTHER_LABEL)]
        return None if rows.empty else rows.sort_values("n_decks").iloc[-1]["archetype"]
    
    # orders the deck, placing pokemon first
    def order(self, deck):
        # place pokemon first, then trainers
        kinds = self.cards.set_index("card_id")["type"]
        return sorted(deck, key=lambda x: kinds[x[0]] != "pokemon")
    
    # Formats the computed optimal deck into a library
    def result(self, counter_el, archetype, deck, win_prob=None, confidence=None, reason=None):
        return {
            "counter_element": counter_el,
            "archetype": archetype,
            "deck": deck,
            "win_prob": win_prob,
            "confidence": confidence,
            "reason": reason
            }

# ---- END RECOMMENDER CLASS DEFINITION ----

# Loads the recommender    
def load_recommender():
    read = lambda path: pd.read_csv(path) if path.exists() else None
    return Recommender(load_cards(), pd.read_csv(config.TYPE_CHART_CSV, index_col="attacker"),
                       archetypes=read(config.ARCHETYPES_CSV),
                       deck_matrix=read(config.DECK_MATRIX_CSV),
                       matchups=read(config.MATCHUPS_CLEAN_CSV),
                       model=joblib.load(config.ARCHETYPE_MODEL) if config.ARCHETYPE_MODEL.exists()
                        else None)

# global model object
_recommender = None
# Driver for the recommendation system
def recommend_counter(enemy_element, enemy_card_ids, enemy_features=None):
    # entry point for web/recommend.py, loads files once
    global _recommender
    if _recommender is None:
        _recommender = load_recommender()
    
    return _recommender.counter(enemy_element, enemy_card_ids, enemy_features)


def run():
    global _recommender
    train_archetype_model("decks")
    _recommender = None