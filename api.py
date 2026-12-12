"""REST API for ShopAssist (FastAPI).

Run:  uvicorn api:app --reload      then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import io
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from shopassist.agent import ShopAssistant
from shopassist.search import Catalog

app = FastAPI(title="ShopAssist", version="1.0")
catalog = Catalog()
assistant = ShopAssistant(catalog)


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "products": len(catalog.df), "llm": assistant.client is not None}


@app.get("/search")
def search(q: str, k: int = 5, mode: str = "hybrid") -> dict:
    if mode not in {"bm25", "dense", "hybrid"}:
        raise HTTPException(400, "mode must be bm25, dense or hybrid")
    start = time.perf_counter()
    results = catalog.search(q, k=k, mode=mode)
    _, filters = catalog.parse_query(q)
    return {"query": q, "filters": filters.as_dict(), "results": results,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1)}


@app.get("/similar/{product_id}")
def similar(product_id: str, k: int = 5) -> dict:
    results = catalog.similar_items(product_id, k=k)
    if not results:
        raise HTTPException(404, "product not found")
    return {"product_id": product_id, "results": results}


@app.post("/search-image")
async def search_image(file: UploadFile = File(...), k: int = 6) -> dict:
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    return {"results": catalog.search_by_image(image, k=k)}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    start = time.perf_counter()
    out = assistant.chat(req.message, req.history)
    out["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return out
