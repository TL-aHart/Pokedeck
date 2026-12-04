"""
File Name: scrape_data.py
Course: CMPSC 445 Fall 2026
Project: PokeDeck, Pokemon TCG Pocket counter deck recommender
Description:
Scrapes archetype decklists and matchup win rates from 20cards.com with
local caching, HTML parsing, and Next.js RSC fallback parsing
"""

import json
from pathlib import Path
import re
import time
from bs4 import BeautifulSoup
import pandas as pd
from playwright.sync_api import sync_playwright
from core import config

CACHE_DIR = config.RAW_DIR / "cache"
SLUGS_FILE = config.RAW_DIR / "slugs.txt"
BASE_META_URL = "https://20cards.com/meta"

# Fix UTF-8 bytes decoded as Latin-1 (e.g., 'PokÃ©mon' -> 'Pokémon')
def fix_mojibake(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if any(ch in text for ch in ("Ã", "â", "Â")):
        try:
            return text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
    return text


# Parse Next.js RSC stream lines, ex. `9:[...]` into a {key: parsed_value} dict
def extract_rsc_chunks(raw_text: str) -> dict[str, object]:
    chunks: dict[str, object] = {}
    for line in raw_text.splitlines():
        m = re.match(r"^([0-9a-fA-F]+):(.*)$", line.strip())
        if not m:
            continue
        key, payload = m.group(1), m.group(2)
        if payload.startswith("T") and "," in payload[1:]:
            _, json_part = payload[1:].split(",", 1)
            try:
                chunks[key] = json.loads(json_part)
            except json.JSONDecodeError:
                chunks[key] = json_part
            continue
        try:
            chunks[key] = json.loads(payload)
        except json.JSONDecodeError:
            chunks[key] = payload
    return chunks


# yield dicts inside nested RSC component trees
def walk_strings_and_dicts(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from walk_strings_and_dicts(v)
    elif isinstance(node, list):
        for item in node:
            yield from walk_strings_and_dicts(item)


# Extract (card_name, count) from an <a href='/cards/...'> element
def _extract_card_from_link(link_tag) -> tuple[str | None, int]:
    href = link_tag.get("href", "")
    if not href.startswith("/cards/"):
        return None, 1

    img = link_tag.find("img")
    card_name = None
    if img and img.get("alt"):
        card_name = fix_mojibake(img["alt"]).strip()

    if not card_name:
        for p_tag in link_tag.find_all("p"):
            txt = fix_mojibake(p_tag.get_text(" ", strip=True)).strip()
            if txt:
                card_name = txt
                break

    if not card_name:
        return None, 1

    count = 1
    for span in link_tag.find_all("span"):
        txt = span.get_text(strip=True)
        if txt.isdigit():
            val = int(txt)
            if 1 <= val <= config.MAX_COPIES:
                count = val
                break

    return card_name, count


# Return True if a card grid sits inside a 'Core Cards' section
def _is_core_cards_grid(div_tag) -> bool:
    container = div_tag.find_parent(
        lambda el: el.name in ("div", "section")
                   and el.find(["h1", "h2", "h3", "h4"])
                   and "core cards"
                   in el.find(["h1", "h2", "h3", "h4"]).get_text(" ", strip=True).lower()
    )
    return container is not None


# Parse archetype name, decklists, and matchups from rendered HTML
def _parse_from_html(html_text: str, slug: str):
    soup = BeautifulSoup(html_text, "html.parser")

    h1 = soup.find("h1")
    archetype = (
        fix_mojibake(h1.get_text(" ", strip=True)).strip() if h1 else slug
    )
    if not archetype:
        archetype = slug

    deck_rows = []
    deck_counter = 0

    # Collect card-link sequences from leaf-level card grids (ex. Pokemon grid, Trainer grid)
    grid_sequences = []
    for div in soup.find_all("div"):
        if _is_core_cards_grid(div):
            continue
        card_links = div.find_all(
            "a", href=lambda h: isinstance(h, str) and h.startswith("/cards/")
        )
        if not card_links:
            continue
        has_nested_card_div = any(
            len(
                sub.find_all(
                    "a",
                    href=lambda h: isinstance(h, str) and h.startswith("/cards/"),
                )
            )
            > 0
            for sub in div.find_all("div", recursive=True)
            if sub is not div
        )
        if not has_nested_card_div:
            seq = []
            for a_tag in card_links:
                name, cnt = _extract_card_from_link(a_tag)
                if name:
                    seq.append((name, cnt))
            if seq:
                grid_sequences.append(seq)

    # Group adjacent sections (ex. Pokemon + Trainers for the same list) up to DECK_SIZE (20)
    current_cards = []
    current_sum = 0

    def flush_deck(cards_list):
        nonlocal deck_counter
        if not cards_list:
            return
        deck_counter += 1
        deck_id = f"{slug}_list_{deck_counter}"
        for c_name, c_cnt in cards_list:
            deck_rows.append({
                "deck_id": deck_id,
                "archetype": archetype,
                "card_name": c_name,
                "count": c_cnt,
            })

    for seq in grid_sequences:
        seq_sum = sum(cnt for _, cnt in seq)
        # check if single grid already holds a full deck and partial deck waiting, flush first
        if seq_sum == config.DECK_SIZE and current_cards:
            flush_deck(current_cards)
            current_cards = []
            current_sum = 0

        if current_sum + seq_sum <= config.DECK_SIZE:
            current_cards.extend(seq)
            current_sum += seq_sum
            if current_sum == config.DECK_SIZE:
                flush_deck(current_cards)
                current_cards = []
                current_sum = 0
        else:
            # adding section would bust 20, create new decklist
            flush_deck(current_cards)
            current_cards = list(seq)
            current_sum = seq_sum
            if current_sum == config.DECK_SIZE:
                flush_deck(current_cards)
                current_cards = []
                current_sum = 0

    flush_deck(current_cards)

    matchup_rows = []
    for a_tag in soup.find_all(
            "a", href=lambda h: isinstance(h, str) and h.startswith("/meta/")
    ):
        text_blob = fix_mojibake(a_tag.get_text(" ", strip=True))
        wr_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*WR", text_blob)
        if wr_match:
            win_rate = float(wr_match.group(1))
            opp_name = None
            for p_tag in a_tag.find_all("p"):
                p_text = fix_mojibake(p_tag.get_text(" ", strip=True)).strip()
                if (
                        p_text
                        and "% WR" not in p_text
                        and not re.fullmatch(r"T\d+", p_text)
                ):
                    opp_name = p_text
                    break
            if opp_name:
                matchup_rows.append({
                    "archetype_a": archetype,
                    "archetype_b": opp_name,
                    "win_rate_a": win_rate,
                })

    return (
        pd.DataFrame(
            deck_rows, columns=["deck_id", "archetype", "card_name", "count"]
        ),
        pd.DataFrame(
            matchup_rows, columns=["archetype_a", "archetype_b", "win_rate_a"]
        ),
    )


# Fallback parser when raw Next.js RSC lines are passed directly
def _parse_from_rsc(cleaned_text: str, slug: str):
    chunks = extract_rsc_chunks(cleaned_text)
    archetype = slug
    for d in walk_strings_and_dicts(chunks.get("4")):
        if d.get("className") and "display-section" in str(d.get("className")):
            ch = d.get("children")
            if isinstance(ch, str) and ch.strip():
                archetype = ch.strip()

    deck_rows = []
    deck_counter = 1
    for d in walk_strings_and_dicts(chunks):
        href = d.get("href")
        if isinstance(href, str) and href.startswith("/cards/"):
            children = d.get("children")
            if isinstance(children, list) and len(children) >= 3:
                name_node, count_node = children[1], children[2]
                card_name = (
                    name_node.get("children") if isinstance(name_node, dict) else None
                )
                count = 1
                if isinstance(count_node, dict):
                    c_val = count_node.get("children")
                    if isinstance(c_val, (int, float)):
                        count = int(c_val)
                    elif isinstance(c_val, str) and c_val.strip().isdigit():
                        count = int(c_val.strip())
                if isinstance(card_name, str) and card_name.strip():
                    deck_rows.append({
                        "deck_id": f"{slug}_list_{deck_counter}",
                        "archetype": archetype,
                        "card_name": card_name.strip(),
                        "count": count,
                    })

    matchup_rows = []
    for d in walk_strings_and_dicts(chunks.get("e")):
        href = d.get("href")
        if isinstance(href, str) and href.startswith("/meta/"):
            texts = []
            for sub in walk_strings_and_dicts(d.get("children")):
                if isinstance(sub, dict) and isinstance(sub.get("children"), str):
                    texts.append(sub["children"].strip())
                elif isinstance(sub, dict) and isinstance(sub.get("children"), list):
                    for part in sub["children"]:
                        if isinstance(part, (str, int, float)):
                            texts.append(str(part).strip())
            opp_name = next((t for t in texts if t.endswith("Deck")), None)
            wr_val = None
            for i, t in enumerate(texts):
                if t == "% WR" and i > 0:
                    try:
                        wr_val = float(texts[i - 1])
                    except ValueError:
                        pass
            if opp_name and wr_val is not None:
                matchup_rows.append({
                    "archetype_a": archetype,
                    "archetype_b": opp_name,
                    "win_rate_a": wr_val,
                })

    return (
        pd.DataFrame(
            deck_rows, columns=["deck_id", "archetype", "card_name", "count"]
        ),
        pd.DataFrame(
            matchup_rows, columns=["archetype_a", "archetype_b", "win_rate_a"]
        ),
    )


# Extract deck rows and matchup rows from rendered HTML or raw RSC text.
def parse_20cards_archetype_payload(raw_text: str, slug: str):
    cleaned_text = fix_mojibake(raw_text)
    if "<html" in cleaned_text.lower() or "<div" in cleaned_text.lower():
        decks_df, matchups_df = _parse_from_html(cleaned_text, slug)
        if len(decks_df) > 0:
            return decks_df, matchups_df
    return _parse_from_rsc(cleaned_text, slug)


def load_slugs(path: Path = SLUGS_FILE) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing slugs file: {path}")
    slugs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#"):
            slugs.append(cleaned)
    return slugs


def fetch_slug_payload(
        slug: str, browser, force: bool = False, delay_sec: float = 1.5
) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{slug}.txt"
    if cache_path.exists() and not force:
        return cache_path.read_text(encoding="utf-8")

    url = f"{BASE_META_URL}/{slug}"
    page = browser.new_page()
    page.goto(url, wait_until="networkidle", timeout=30000)
    page.wait_for_timeout(1200)
    content = page.content()
    page.close()

    cache_path.write_text(content, encoding="utf-8")
    time.sleep(delay_sec)
    return content


def run_scraper(force: bool = False) -> None:
    slugs = load_slugs()
    all_decks = []
    all_matchups = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for slug in slugs:
            print(f"scraping slug: {slug}")
            raw_text = fetch_slug_payload(slug, browser, force=force)
            decks_df, matchups_df = parse_20cards_archetype_payload(raw_text, slug)
            if len(decks_df):
                all_decks.append(decks_df)
            if len(matchups_df):
                all_matchups.append(matchups_df)
        browser.close()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if all_decks:
        combined_decks = pd.concat(all_decks, ignore_index=True)
        combined_decks.to_csv(config.DECKS_CSV, index=False)
        print(f"saved {len(combined_decks)} deck rows to {config.DECKS_CSV}")
        deck_sums = combined_decks.groupby("deck_id")["count"].sum()
        print(
            "decks summing to 20:",
            int((deck_sums == config.DECK_SIZE).sum()),
            "of",
            len(deck_sums),
        )
    else:
        print("no deck rows parsed")

    if all_matchups:
        combined_matchups = pd.concat(all_matchups, ignore_index=True)
        combined_matchups.to_csv(config.MATCHUPS_CSV, index=False)
        print(f"saved {len(combined_matchups)} matchup rows to {config.MATCHUPS_CSV}")


if __name__ == "__main__":
    run_scraper()