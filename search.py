"""Hybrid product search: BM25 keywords + CLIP embeddings, fused with RRF, plus filters.

Why hybrid: embeddings understand meaning ("something for the beach"), while BM25
catches exact words (brands, product types). Reciprocal rank fusion combines the
two rankings without having to tune score scales against each other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from .config import ARTIFACTS_DIR, EMBED_MODEL, RRF_K

GENDER_WORDS = {
    "women": "Women", "woman": "Women", "womens": "Women", "ladies": "Women", "female": "Women",
    "men": "Men", "man": "Men", "mens": "Men", "male": "Men",
    "boys": "Boys", "boy": "Boys", "girls": "Girls", "girl": "Girls", "unisex": "Unisex",
}
PRICE_PATTERNS = [
    (re.compile(r"(?:under|below|less than|max|upto|up to)\s*(?:aed\s*)?(\d+)"), "max_price"),
    (re.compile(r"(?:over|above|more than|min)\s*(?:aed\s*)?(\d+)"), "min_price"),
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def squash(text: str) -> str:
    """Lowercase and drop spaces/punctuation: 'T-Shirts' -> 'tshirts'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


@dataclass
class Filters:
    gender: str | None = None
    colour: str | None = None
    article_type: str | None = None
    max_price: int | None = None
    min_price: int | None = None
    in_stock_only: bool = True

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in (None, False)}


@dataclass
class Catalog:
    """Loads the index built by build_index.py and answers search queries."""

    artifacts_dir: str = str(ARTIFACTS_DIR)
    encoder: object | None = None  # anything with .encode(list, normalize_embeddings=True)
    df: pd.DataFrame = field(init=False)

    def __post_init__(self) -> None:
        from pathlib import Path
        d = Path(self.artifacts_dir)
        self.dir = d
        self.df = pd.read_parquet(d / "catalog.parquet").reset_index(drop=True)
        self.text_emb = np.load(d / "text_emb.npy").astype(np.float32)
        self.img_emb = np.load(d / "img_emb.npy").astype(np.float32)
        self.bm25 = BM25Okapi([tokenize(t) for t in self.df["text"]])
        self.colours = sorted({c.lower() for c in self.df["colour"].dropna()}, key=len, reverse=True)
        # Product types, matched loosely: "t-shirt", "t shirt", "tshirt" all map to "Tshirts".
        self.article_types: dict[str, str] = {}
        for at in self.df["article_type"].dropna().unique():
            key = squash(at)
            for variant in (key, key[:-1] if key.endswith("s") else key,
                            key[:-2] if key.endswith("es") else key):
                self.article_types.setdefault(variant, at)

    @cached_property
    def model(self):
        if self.encoder is not None:
            return self.encoder
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL)

    # ---------- query understanding ----------
    def parse_query(self, query: str) -> tuple[str, Filters]:
        """Pull simple filters (gender, colour, price) out of free text."""
        q = query.lower()
        f = Filters()
        for word in tokenize(q):
            if word in GENDER_WORDS:
                f.gender = GENDER_WORDS[word]
                break
        for colour in self.colours:  # longest first, so "navy blue" beats "blue"
            if re.search(rf"\b{re.escape(colour)}\b", q):
                f.colour = colour.title()
                break
        # Product type: try 3-, 2- and 1-word phrases so "sports shoes" wins over "shoes".
        words = tokenize(q)
        found = False
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                key = "".join(words[i:i + n])
                if key in self.article_types:
                    f.article_type = self.article_types[key]
                    found = True
                    break
            if found:
                break
        for pattern, attr in PRICE_PATTERNS:
            m = pattern.search(q)
            if m:
                setattr(f, attr, int(m.group(1)))
        return query, f

    def _mask(self, f: Filters) -> np.ndarray:
        m = np.ones(len(self.df), dtype=bool)
        if f.gender:
            m &= (self.df["gender"] == f.gender).to_numpy()
        if f.colour:
            m &= (self.df["colour"].str.lower() == f.colour.lower()).to_numpy()
        if f.article_type:
            m &= (self.df["article_type"] == f.article_type).to_numpy()
        if f.max_price is not None:
            m &= (self.df["price"] <= f.max_price).to_numpy()
        if f.min_price is not None:
            m &= (self.df["price"] >= f.min_price).to_numpy()
        if f.in_stock_only:
            m &= self.df["in_stock"].to_numpy()
        return m

    # ---------- retrievers ----------
    def _rank_bm25(self, query: str, mask: np.ndarray) -> np.ndarray:
        scores = self.bm25.get_scores(tokenize(query))
        scores[~mask] = -np.inf
        order = np.argsort(-scores)
        return order[np.isfinite(scores[order]) & (scores[order] > 0)]

    def _rank_dense(self, query: str, mask: np.ndarray) -> np.ndarray:
        q = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype=np.float32)[0]
        scores = self.text_emb @ q
        scores[~mask] = -np.inf
        order = np.argsort(-scores)
        return order[np.isfinite(scores[order])]

    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               filters: Filters | None = None) -> list[dict]:
        """mode: 'bm25', 'dense' or 'hybrid'. Filters are parsed from the query if not given."""
        _, parsed = self.parse_query(query)
        f = filters or parsed
        mask = self._mask(f)
        if f.article_type and not mask.any():
            # Product type was too strict for this query: fall back to the other filters.
            f = Filters(**{**f.__dict__, "article_type": None})
            mask = self._mask(f)
        if mode == "bm25":
            ranked = self._rank_bm25(query, mask)[:k]
        elif mode == "dense":
            ranked = self._rank_dense(query, mask)[:k]
        else:
            fused: dict[int, float] = {}
            for ranking in (self._rank_bm25(query, mask)[:100], self._rank_dense(query, mask)[:100]):
                for rank, idx in enumerate(ranking):
                    fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)
            ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self._record(i) for i in ranked]

    def search_by_image(self, image, k: int = 6) -> list[dict]:
        """Photo search (like AIVI Snap): nearest catalogue images to the uploaded photo."""
        q = np.asarray(self.model.encode([image], normalize_embeddings=True), dtype=np.float32)[0]
        scores = self.img_emb @ q
        scores[~self.df["in_stock"].to_numpy()] = -np.inf
        return [self._record(int(i)) for i in np.argsort(-scores)[:k]]

    def similar_items(self, product_id: str, k: int = 5) -> list[dict]:
        """'You may also like': nearest neighbours by image, same gender, excluding itself."""
        hits = self.df.index[self.df["id"] == str(product_id)]
        if len(hits) == 0:
            return []
        i = int(hits[0])
        scores = self.img_emb @ self.img_emb[i]
        scores[i] = -np.inf
        scores[(self.df["gender"] != self.df.at[i, "gender"]).to_numpy()] = -np.inf
        return [self._record(int(j)) for j in np.argsort(-scores)[:k]]

    def _record(self, i: int) -> dict:
        r = self.df.iloc[i]
        return {
            "id": r["id"], "name": r["name"], "colour": r["colour"], "gender": r["gender"],
            "article_type": r["article_type"], "price": int(r["price"]),
            "in_stock": bool(r["in_stock"]), "image": str(self.dir / r["image_path"]),
        }
