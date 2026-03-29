"""
MedStrip AI — Tablet Matcher (Approach 1: TF-IDF + Fuzzy Matching)
===================================================================
Loads the 253,974-row Indian medicine CSV once (on first use), builds a
character-level TF-IDF index, then matches noisy OCR fragments to the
closest real tablet entry in two fast stages:

  Stage 1 — TF-IDF cosine similarity  → candidate shortlist (top 30)
  Stage 2 — RapidFuzz edit distance   → picks the single best winner

The result includes the canonical tablet name, manufacturer, composition,
pack size, price, and a confidence score (0–100).
"""

import re
import os
import csv
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np
from rapidfuzz import fuzz, process as rfprocess
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Paths ──────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
DATA_CSV   = _HERE / "indian_medicine_data.csv"
CACHE_FILE = _HERE / "tablet_matcher_cache.pkl"    # pre-built index → fast reload

# ─── Config ─────────────────────────────────────────────────────────────────
TFIDF_CANDIDATES = 40    # pull top-N from TF-IDF before fuzzy re-ranking
MIN_CONFIDENCE   = 35    # below this → no match returned
TOP_K_RESULTS    = 5     # how many suggestions to return to the UI


# ────────────────────────────────────────────────────────────────────────────
class TabletMatcher:
    """
    Matches noisy OCR text against the 230k+ Indian medicine database.
    Thread-safe after construction (read-only inference).
    """

    def __init__(self):
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None          # (N, vocab) sparse matrix
        self._records: list[dict] = []     # the raw rows
        self._names: list[str] = []        # lowercased canonical names (for fuzzy re-rank)
        self._search_docs: list[str] = []  # name+composition+mfr (for TF-IDF similarity)
        self._loaded = False

    # ── Public API ───────────────────────────────────────────────────────────

    def load(self):
        """Load (or rebuild) the index. Call once at server startup."""
        if self._loaded:
            return
        if CACHE_FILE.exists():
            self._load_cache()
        else:
            self._build_index()
        self._loaded = True

    def match(self, ocr_text: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Given raw OCR text, return up to `top_k` best matching tablet records.

        Returns a list of dicts:
        {
            "name": str,
            "manufacturer": str,
            "composition": str,
            "pack_size": str,
            "price": str,
            "type": str,
            "confidence": float,   # 0 – 100
        }
        """
        if not self._loaded:
            self.load()

        query = self._clean(ocr_text)
        if not query:
            return []

        # Stage 1: TF-IDF cosine similarity → top candidates
        q_vec = self._vectorizer.transform([query])
        sims  = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        top_indices = np.argpartition(sims, -TFIDF_CANDIDATES)[-TFIDF_CANDIDATES:]
        top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]

        candidates = [(i, self._names[i]) for i in top_indices if sims[i] > 0.01]
        if not candidates:
            return []

        # Stage 2: RapidFuzz over the TF-IDF shortlist
        # Score against BOTH the medicine name AND the composition so that
        # OCR reading a generic/brand name can find the correct entry.
        scored = []
        for idx, name in candidates:
            comp = self._clean(
                self._records[idx].get('short_composition1', '') + ' ' +
                self._records[idx].get('short_composition2', '')
            )
            score = max(
                fuzz.token_set_ratio(query, name),
                fuzz.partial_ratio(query, name),
                fuzz.WRatio(query, name),
                fuzz.token_set_ratio(query, comp) if comp else 0,
                fuzz.partial_ratio(query, comp) if comp else 0,
            )
            scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        seen_names = set()
        for score, idx in scored[:top_k * 2]:    # extra headroom before dedup
            if score < MIN_CONFIDENCE:
                continue
            rec = self._records[idx]
            canonical = rec["name"]
            if canonical.lower() in seen_names:
                continue
            seen_names.add(canonical.lower())

            # Build composition string from the two columns
            comp_parts = [
                rec.get("short_composition1", "").strip(),
                rec.get("short_composition2", "").strip(),
            ]
            composition = " + ".join(p for p in comp_parts if p)

            results.append({
                "name":         canonical,
                "manufacturer": rec.get("manufacturer_name", "").strip(),
                "composition":  composition,
                "pack_size":    rec.get("pack_size_label", "").strip(),
                "price":        rec.get("price(₹)", "").strip(),
                "type":         rec.get("type", "").strip(),
                "discontinued": rec.get("Is_discontinued", "FALSE").strip().upper() == "TRUE",
                "confidence":   round(score, 1),
                "description":  self._build_description(rec, composition),
            })
            if len(results) >= top_k:
                break

        return results

    # ── Private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _clean(text: str) -> str:
        """Normalise OCR text for matching: lowercase, strip junk chars."""
        text = text.lower()
        # Keep letters, digits, spaces; remove stray punctuation / OCR artefacts
        text = re.sub(r"[^a-z0-9\s\(\)\+\.\-\/]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _build_description(rec: dict, composition: str) -> str:
        """Build a human-readable one-line description from CSV columns."""
        name  = rec.get("name", "").strip()
        mfr   = rec.get("manufacturer_name", "").strip()
        mtype = rec.get("type", "").strip().capitalize()
        pack  = rec.get("pack_size_label", "").strip()
        price = rec.get("price(₹)", "").strip()
        disc  = rec.get("Is_discontinued", "FALSE").strip().upper() == "TRUE"

        parts = []
        if mtype:
            parts.append(f"{name} is an {mtype} medicine")
        else:
            parts.append(name)
        if mfr:
            parts[-1] += f" manufactured by {mfr}"
        if composition:
            parts.append(f"containing {composition}")
        if pack:
            parts.append(f"available as {pack}")
        if price:
            parts.append(f"priced at ₹{price}")
        if disc:
            parts.append("(discontinued)")

        return ". ".join(parts) + "." if parts else ""

    def _build_index(self):
        """Read the CSV, train TF-IDF vectorizer, cache everything to disk."""
        print("📊 Building multi-field TF-IDF index from CSV … (first run, ~30s)")
        t0 = time.time()

        self._records = []
        with open(DATA_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["name"].strip():
                    self._records.append(row)

        self._names = [self._clean(r["name"]) for r in self._records]

        # Build richer search corpus:
        #   name × 2  (brand name gets double weight)
        #   + composition1 + composition2  (generic name / active ingredient)
        #   + manufacturer  (sometimes printed on strip)
        # This lets OCR reading either brand OR generic name find the medicine.
        self._search_docs = []
        for r in self._records:
            name   = self._clean(r["name"])
            comp1  = self._clean(r.get("short_composition1", ""))
            comp2  = self._clean(r.get("short_composition2", ""))
            mfr    = self._clean(r.get("manufacturer_name", ""))
            doc = f"{name} {name} {comp1} {comp2} {mfr}".strip()
            self._search_docs.append(doc)

        # Character n-gram TF-IDF — ideal for handling OCR typos
        self._vectorizer = TfidfVectorizer(
            analyzer     = "char_wb",
            ngram_range  = (2, 4),
            min_df       = 1,
            sublinear_tf = True,
            max_features = 250_000,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self._search_docs)

        elapsed = time.time() - t0
        print(f"✅ Index built in {elapsed:.1f}s — {len(self._records):,} medicines indexed (name + composition).")

        # Cache to disk so subsequent startups are instant
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "vectorizer":    self._vectorizer,
                "tfidf_matrix":  self._tfidf_matrix,
                "records":       self._records,
                "names":         self._names,
                "search_docs":   self._search_docs,
            }, f, protocol=5)
        print(f"💾 Index cached to {CACHE_FILE.name}")

    def _load_cache(self):
        """Load pre-built index from disk (< 2s)."""
        print("⚡ Loading cached TF-IDF index …")
        t0 = time.time()
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
        self._vectorizer   = data["vectorizer"]
        self._tfidf_matrix = data["tfidf_matrix"]
        self._records      = data["records"]
        self._names        = data["names"]
        self._search_docs  = data.get("search_docs", self._names)  # back-compat
        print(f"✅ Index loaded in {time.time()-t0:.1f}s — {len(self._records):,} medicines ready.")


# ─── Singleton used by app.py ────────────────────────────────────────────────
_matcher: Optional[TabletMatcher] = None


def get_matcher() -> TabletMatcher:
    """Return the globally cached TabletMatcher (lazy-loaded)."""
    global _matcher
    if _matcher is None:
        _matcher = TabletMatcher()
        _matcher.load()
    return _matcher
