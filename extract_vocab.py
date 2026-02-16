import re
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
from pypdf import PdfReader
from docx import Document
import stanza

# Read files from CURRENT folder
INPUT_DIR = Path(".")
OUT_CSV = Path("finnish_vocab_fixed.csv")

WORD_RE = re.compile(r"[A-Za-zÅÄÖåäö\-]+", re.UNICODE)

def fix_mojibake(s: str) -> str:
    """
    Fix common Finnish character corruption like:
    minÄ¤ -> minä, tÃ¤mÃ¤ -> tämä
    """
    if not s:
        return s
    # Try typical "UTF-8 bytes mis-decoded as Latin-1" repair
    try:
        repaired = s.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
        # Only use repaired if it actually improved (contains Finnish chars or changed)
        if repaired and (repaired != s):
            return repaired
    except Exception:
        pass
    return s

def extract_text_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)

def extract_text_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)

def normalize_tokens(text: str):
    text = fix_mojibake(text)
    tokens = [t.lower() for t in WORD_RE.findall(text)]
    return [t for t in tokens if len(t) >= 3 and not t.isnumeric()]

def main():
    print("Starting extraction from:", INPUT_DIR.resolve())

    nlp = stanza.Pipeline("fi", processors="tokenize,pos,lemma", use_gpu=False, verbose=False)

    lemma_counts = Counter()
    lemma_sources = defaultdict(set)

    processed_files = 0

    for f in INPUT_DIR.glob("*"):
        if f.is_dir():
            continue
        if f.name.lower().endswith(".py"):
            continue

        if f.suffix.lower() == ".pdf":
            text = extract_text_pdf(f)
        elif f.suffix.lower() == ".docx":
            text = extract_text_docx(f)
        else:
            continue

        processed_files += 1
        toks = normalize_tokens(text)
        if not toks:
            continue

        doc = nlp(" ".join(toks))

        for sent in doc.sentences:
            for w in sent.words:
                lemma = (w.lemma or "").lower().strip()
                lemma = fix_mojibake(lemma)

                if not lemma:
                    continue
                if not WORD_RE.fullmatch(lemma):
                    continue
                if len(lemma) < 3:
                    continue

                lemma_counts[lemma] += 1
                lemma_sources[lemma].add(f.name)

    df = pd.DataFrame(
        [(lemma, "", count, ";".join(sorted(lemma_sources[lemma])))
         for lemma, count in lemma_counts.most_common()],
        columns=["lemma_fi", "english", "frequency", "source_files"]
    )

    # Use UTF-8 with BOM so Excel displays ä/ö correctly
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("Processed files:", processed_files)
    print("Saved:", OUT_CSV.resolve(), "rows:", len(df))

if __name__ == "__main__":
    main()
