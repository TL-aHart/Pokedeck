# PokeDeck
Authors: Brendan Boyko, Tiffany Hart, Reilly McEntegart

Pokémon TCG Pocket counter deck recommender (CMPSC 445, Team 1). Enter an opponent's energy type and a few cards, or upload a deck list, and get a counter deck.

## Run
From the project folder:
```
python -m venv .venv
.venv\Scripts\activate (Windows) or source .venv/bin/activate (Mac/Linux)
pip install -r requirements.txt
python main.py
python -m web.app
```
Open the localhost link printed in the terminal.

`main.py` cleans the data, builds features, splits the data, trains the model, and writes `data/processed` and `out`. Run it once before starting the web app. If warnings appear, use `python -W ignore::UserWarning main.py`.

## Tests
```
python -m tests.test_pipeline
python -m tests.test_recommender
python -m tests.test_eval_counter_wins
```

## File locations
```
main.py              runs the whole data and model pipeline
core/                data and model code
  config.py            paths and settings
  load_data.py         reads the raw files
  scrape_data.py       scrapes decks and matchups from 20cards.com
  audit_data.py        checks scraped decks (20 cards, max 2 copies)
  clean_data.py        cleans cards, decks, matchups
  features.py          card and deck features
  type_chart.py        weakness type chart
  split_data.py        train, validation, test split
  explore_data.py      figures
  recommender.py       archetype model and counter deck logic
  utils.py             helpers (load_split, scale_features)
web/                 Flask app (app.py, recommend.py, templates)
tests/               test files
data/raw/            cards.extra.json, sets.json, decks.csv, matchups.csv, cache/
data/processed/      cleaned tables, features, splits/
out/                 figures/, models/, summary.txt
```

## Data
Cards come from the flibustier GitHub database. Decks and matchups were scraped from 20cards.com and saved as `data/raw/decks.csv` and `data/raw/matchups.csv`, so the scraper does not need to be run again. To re-scrape (needs Playwright and `playwright install chromium`): `python -m core.scrape_data` then `python main.py`.
