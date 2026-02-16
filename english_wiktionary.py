import time
import json
import requests
import pandas as pd
from urllib.parse import quote
from pathlib import Path

IN_CSV = Path("finnish_vocab_fixed.csv")
OUT_CSV = Path("finnish_vocab_wiktionary.csv")
CACHE_JSON = Path("wiktionary_cache_fi_en.json")

# polite delay (avoid hammering Wiktionary)
DELAY_SECONDS = 0.25

def load_cache():
    if CACHE_JSON.exists():
        try:
            return json.loads(CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_cache(cache: dict):
    CACHE_JSON.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

def wiktionary_definition_fi_to_en(term: str) -> str:
    """
    Uses Wiktionary REST endpoint:
    https://en.wiktionary.org/api/rest_v1/page/definition/<term>
    Returns a short "dictionary-like" gloss for Finnish entries if found.
    """
    url = f"https://en.wiktionary.org/api/rest_v1/page/definition/{quote(term)}"
    r = requests.get(url, timeout=20, headers={"User-Agent": "FinnishVocabBot/1.0 (personal study)"})
    if r.status_code == 404:
        return ""
    r.raise_for_status()
    data = r.json()

    # Structure: data is dict of languages. We want Finnish section.
    # Example key: "Finnish"
    finnish = data.get("Finnish")
    if not finnish:
        return ""

    # finnish is a list of entries (parts of speech)
    # Each entry has "partOfSpeech" and "definitions" (list)
    best = []
    for entry in finnish:
        pos = entry.get("partOfSpeech", "")
        defs = entry.get("definitions", [])
        for d in defs:
            definition = d.get("definition", "")
            if definition:
                # Keep it short: strip newlines
                definition = " ".join(definition.split())
                best.append((pos, definition))

    if not best:
        return ""

    # Return first definition; include POS if available
    pos, definition = best[0]
    return f"{pos}: {definition}" if pos else definition

def main():
    df = pd.read_csv(IN_CSV)
    cache = load_cache()

    out_english = []
    total = len(df)

    for i, term in enumerate(df["lemma_fi"].astype(str), start=1):
        term = term.strip()
        if not term:
            out_english.append("")
            continue

        if term in cache:
            out_english.append(cache[term])
            continue

        try:
            gloss = wiktionary_definition_fi_to_en(term)
        except Exception:
            gloss = ""

        cache[term] = gloss
        out_english.append(gloss)

        if i % 50 == 0:
            save_cache(cache)
            print(f"Looked up {i}/{total}...")

        time.sleep(DELAY_SECONDS)

    df["english"] = out_english
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    save_cache(cache)

    print("Saved:", OUT_CSV.resolve())

if __name__ == "__main__":
    main()
