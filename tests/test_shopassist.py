"""Fast tests that run without downloading models: a fake encoder and a tiny catalogue."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from shopassist import orders
from shopassist.agent import ShopAssistant, price_grounding
from shopassist.search import Catalog

PRODUCTS = [
    ("1", "Puma Men Black Running Shoes", "Men", "Sports Shoes", "Black", 299, True),
    ("2", "Nike Women White Running Shoes", "Women", "Sports Shoes", "White", 349, True),
    ("3", "Adidas Men Blue Tshirt", "Men", "Tshirts", "Blue", 99, True),
    ("4", "Roadster Women Black Tshirt", "Women", "Tshirts", "Black", 79, True),
    ("5", "Fossil Men Silver Watch", "Men", "Watches", "Silver", 899, True),
    ("6", "Puma Men Black Sports Shoes", "Men", "Sports Shoes", "Black", 599, False),
    ("7", "Bata Men Brown Formal Shoes", "Men", "Formal Shoes", "Brown", 279, True),
    ("8", "Mango Women Navy Blue Dress", "Women", "Dresses", "Navy Blue", 249, True),
]


class FakeEncoder:
    """Bag-of-words hashing encoder: deterministic, no downloads."""
    dim = 64

    def encode(self, items, normalize_embeddings=True):
        out = []
        for it in items:
            v = np.zeros(self.dim, dtype=np.float32)
            text = it if isinstance(it, str) else "image"
            for tok in text.lower().split():
                v[hash(tok) % self.dim] += 1
            if normalize_embeddings and np.linalg.norm(v) > 0:
                v /= np.linalg.norm(v)
            out.append(v)
        return np.vstack(out)


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    rows = []
    for pid, name, gender, art, colour, price, stock in PRODUCTS:
        rows.append({"id": pid, "name": name, "gender": gender, "category": "Apparel",
                     "sub_category": "", "article_type": art, "colour": colour, "season": "",
                     "usage": "Casual", "price": price, "in_stock": stock,
                     "image_path": f"images/{pid}.jpg",
                     "text": f"{name}. {colour} {art} for {gender}."})
    df = pd.DataFrame(rows)
    enc = FakeEncoder()
    df.to_parquet(d / "catalog.parquet")
    np.save(d / "text_emb.npy", enc.encode(df["text"].tolist()).astype(np.float16))
    np.save(d / "img_emb.npy", enc.encode(df["name"].tolist()).astype(np.float16))
    return Catalog(artifacts_dir=str(d), encoder=enc)


def test_parse_query_extracts_filters(catalog):
    _, f = catalog.parse_query("navy blue dress for women under 300 AED")
    assert f.gender == "Women" and f.colour == "Navy Blue" and f.max_price == 300


def test_men_does_not_match_women(catalog):
    _, f = catalog.parse_query("shoes for women")
    assert f.gender == "Women"


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_respects_filters_and_stock(catalog, mode):
    results = catalog.search("black running shoes for men", k=5, mode=mode)
    assert results, mode
    for r in results:
        assert r["gender"] == "Men" and r["colour"] == "Black" and r["in_stock"]
    assert results[0]["id"] == "1"  # id 6 matches too but is out of stock


def test_price_filter(catalog):
    results = catalog.search("men shoes under 290", k=5)
    assert results and all(r["price"] <= 290 for r in results)


def test_similar_items_excludes_itself(catalog):
    sims = catalog.similar_items("1", k=3)
    assert sims and all(s["id"] != "1" and s["gender"] == "Men" for s in sims)


def test_orders_and_returns():
    assert orders.get_order_status("ag1002")["status"] == "Out for delivery"
    assert orders.start_return("AG1001", "size")["ok"] is True
    assert orders.start_return("AG1003")["ok"] is False   # outside 30-day window
    assert orders.start_return("AG1004")["ok"] is False   # not delivered yet
    assert orders.get_order_status("XX9999")["found"] is False


def test_price_grounding():
    products = [{"price": 299}, {"price": 99}]
    assert price_grounding("Try the Puma shoes at AED 299.", products)["grounded"]
    bad = price_grounding("They cost 150 AED.", products)
    assert not bad["grounded"] and bad["unsupported_prices"] == [150]


def test_fallback_without_llm(catalog):
    bot = ShopAssistant(catalog, client=None)
    bot.client = None
    out = bot.chat("black running shoes for men")
    assert out["products"] and out["grounding"]["grounded"]
    assert "AG1002" in bot.chat("where is AG1002")["answer"]


class FakeLLM:
    """Scripted OpenAI-style client: first asks for a search, then answers from the result."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="search_products",
                                         arguments=json.dumps({"query": "black running shoes men"})),
                model_dump=lambda: {"id": "call_1", "type": "function",
                                    "function": {"name": "search_products", "arguments": "{}"}})
            msg = SimpleNamespace(content=None, tool_calls=[tc])
        else:
            tool_msg = json.loads(kwargs["messages"][-1]["content"])
            top = tool_msg["products"][0]
            msg = SimpleNamespace(content=f"Try the {top['name']} at AED {top['price']}.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_agent_tool_loop(catalog):
    out = ShopAssistant(catalog, client=FakeLLM()).chat("I need black running shoes")
    assert out["tool_calls"][0]["tool"] == "search_products"
    assert "Puma Men Black Running Shoes" in out["answer"]
    assert out["grounding"]["grounded"]


def test_evaluate_runs(catalog):
    from evaluate import evaluate, to_markdown
    queries = [{"query": "black running shoes for men",
                "relevant_if": {"article_type": ["Sports Shoes"], "colour": "Black", "gender": ["Men"]}},
               {"query": "silver watch for men", "relevant_if": {"article_type": ["Watches"]}}]
    res = evaluate(catalog, queries)
    assert set(res) == {"bm25", "dense", "hybrid"}
    assert res["hybrid"]["hit@5"] == 1.0
    assert "| hybrid |" in to_markdown(res, 2)


@pytest.mark.parametrize("query,expected", [
    ("red tshirt", "Tshirts"), ("red t-shirt", "Tshirts"), ("blue t shirt for men", "Tshirts"),
    ("navy blue dress", "Dresses"), ("silver watch", "Watches"), ("brown formal shoes", "Formal Shoes"),
    ("black running shoes", None),
])
def test_article_type_detection(catalog, query, expected):
    _, f = catalog.parse_query(query)
    assert f.article_type == expected


def test_tshirt_query_returns_only_tshirts(catalog):
    results = catalog.search("black tshirt", k=5)
    assert results and all(r["article_type"] == "Tshirts" for r in results)
