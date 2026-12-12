---
title: ShopAssist
emoji: 🛍️
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# ShopAssist: a GenAI shopping assistant

ShopAssist is a small, end-to-end shopping assistant over a catalogue of 5,000 fashion products. It answers questions like *"black running shoes for men under 400"*, handles order status and returns through tool calls, and finds products from a customer's photo.

**Live demo:** _add your Hugging Face Space link here_

## What it does

| Feature | How it works |
| --- | --- |
| Product search | Hybrid retrieval: BM25 keyword search + CLIP text embeddings, fused with reciprocal rank fusion (RRF) |
| Filters | Product type, gender, colour and price limits parsed from the query ("t-shirt", "tshirt" and "t shirt" all match), plus an in-stock filter |
| Chat answers (RAG) | An LLM answers using only the products returned by search, and quotes their prices |
| Orders and returns | Tool calling: `get_order_status` and `start_return` against a mock order system with a 30-day return rule |
| Photo search | The uploaded image is embedded with CLIP and matched against catalogue images |
| Similar items | Nearest neighbours by image embedding, same gender |
| Guardrails | The model must call tools for prices, stock and orders; a grounding check flags any quoted price that no retrieved product has |
| Evaluation | `evaluate.py` compares BM25, dense and hybrid retrieval on 25 test queries (precision@5, hit@5, MRR) |

## Architecture

```
user ─▶ Gradio UI / FastAPI
          │
          ▼
     ShopAssistant (LLM + tools) ──▶ get_order_status / start_return (mock order API)
          │
          ▼ search_products
     Catalog: parse filters ─▶ BM25 ┐
                              ─▶ CLIP dense ┼─▶ RRF fusion ─▶ top-k products
                                            ┘
     Photo ─▶ CLIP image embedding ─▶ nearest catalogue images
```

## Project layout

```
shopassist/
  config.py      settings (models, paths) from environment variables
  search.py      hybrid search, filters, photo search, similar items
  agent.py       LLM tool-calling loop, system prompt, grounding check, no-LLM fallback
  orders.py      mock order and returns system
build_index.py   downloads the dataset, embeds text and images, saves artifacts/
evaluate.py      retrieval evaluation (writes eval_results.md)
eval_queries.json  25 test queries with relevance rules
api.py           FastAPI: /search, /similar/{id}, /search-image, /chat, /health
app.py           Gradio demo (used by Hugging Face Spaces)
tests/           fast unit tests with a fake encoder (no downloads)
```

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                 # 20 fast tests, no downloads needed
python build_index.py            # ~10-20 min on CPU for 5,000 products
                                 # quicker trial: set CATALOG_SIZE=1000 first
python evaluate.py               # prints and saves the retrieval comparison

# optional: enable the LLM (otherwise it falls back to plain search results)
export OPENAI_API_KEY=sk-...     # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."

python app.py                    # Gradio demo at http://127.0.0.1:7860
uvicorn api:app --reload         # API docs at http://127.0.0.1:8000/docs
```

Any OpenAI-compatible provider works by setting `LLM_BASE_URL` and `LLM_MODEL` (for example Azure OpenAI, Groq, or a local Ollama server).

## Evaluation

Results from `python evaluate.py` on 25 queries over the 5,000-product catalogue:

| Retriever | precision@5 | hit@5 | MRR |
| --- | --- | --- | --- |
| BM25 | 0.86 | 0.96 | 0.96 |
| Dense (CLIP) | 0.87 | 0.92 | 0.92 |
| Hybrid (RRF) | 0.85 | 1.00 | 0.92 |

The three are close because the parsed filters (type, colour, gender, price) already narrow the candidates. Hybrid was the only retriever with a relevant product in the top 5 for every query; BM25 ranked exact requests best. A real test set of customer queries with human labels would separate them more fairly, since these relevance rules use the same attributes as the filters.

Relevance is judged automatically from catalogue attributes (product type, colour, gender, price), so the test set needs no manual labels. The queries mix exact requests ("brown belt for men") with vague ones ("something comfortable to wear at the beach") to show where keyword and semantic search each help.

## Data

[Fashion Product Images (Small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small): product photos with attributes such as type, colour, gender and usage. Prices (in AED) and stock levels are **synthetic**, generated per product type, so the demo can show price filters and stock checks.

## What I would add for production

- A real search engine (OpenSearch k-NN + BM25) instead of in-memory arrays
- Redis caching for frequent queries and embeddings
- LLM tracing and cost tracking (for example Langfuse), with alerts on latency and cost
- Model routing: a small model for simple questions, a larger one for complex ones
- A/B tests on click-through and add-to-cart against the current search
- Arabic query support with a multilingual embedding model
