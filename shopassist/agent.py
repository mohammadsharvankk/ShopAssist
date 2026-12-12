"""The shopping assistant: an LLM that answers through tools (search, orders, returns).

Design choices worth explaining in an interview:
- The LLM never states prices, stock or order details from memory; it must call a tool.
- Product search goes through the hybrid retriever (RAG over the catalogue).
- A grounding check flags any price in the answer that no retrieved product has.
- Without an API key it falls back to plain search results, so the demo never breaks.
"""
from __future__ import annotations

import json
import re

from . import orders
from .config import CURRENCY, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from .search import Catalog

SYSTEM_PROMPT = f"""You are ShopAssist, a friendly shopping assistant for a fashion retailer.
Rules:
- To recommend products, ALWAYS call search_products first and recommend only products it returns.
- Quote prices in {CURRENCY} exactly as returned. Never invent products, prices, stock or order details.
- For order status or returns, call the order tools. Ask for the order ID if the customer has not given one.
- Before starting a return, confirm the order ID and reason with the customer.
- Keep answers short: 2-4 sentences, then the products by name."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the product catalogue. Put colour, gender and price limits in the query text.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "e.g. 'black running shoes for men under 300'"},
            "k": {"type": "integer", "default": 5}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Look up the status of an order by its ID, e.g. AG1001.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "start_return",
        "description": "Start a return for a delivered order. Only call after the customer confirms.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["order_id"]}}},
]


def price_grounding(answer: str, products: list[dict]) -> dict:
    """Every price mentioned in the answer must belong to a retrieved product."""
    quoted = set()
    for before, after in re.findall(r"AED\s?(\d{2,5})|(\d{2,5})\s?AED", answer, flags=re.I):
        quoted.add(int(before or after))
    known = {p["price"] for p in products}
    unsupported = sorted(quoted - known)
    return {"prices_quoted": sorted(quoted), "unsupported_prices": unsupported,
            "grounded": not unsupported}


class ShopAssistant:
    def __init__(self, catalog: Catalog, client=None, max_tool_rounds: int = 4):
        self.catalog = catalog
        self.max_tool_rounds = max_tool_rounds
        self.client = client
        if self.client is None and LLM_API_KEY:
            from openai import OpenAI
            self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    def _run_tool(self, name: str, args: dict, shown: list[dict]) -> dict:
        if name == "search_products":
            results = self.catalog.search(args["query"], k=int(args.get("k", 5)))
            shown.extend(results)
            return {"products": [{k: v for k, v in r.items() if k != "image"} for r in results]}
        if name == "get_order_status":
            return orders.get_order_status(args["order_id"])
        if name == "start_return":
            return orders.start_return(args["order_id"], args.get("reason", ""))
        return {"error": f"Unknown tool {name}"}

    def chat(self, message: str, history: list[dict] | None = None) -> dict:
        """Returns {'answer', 'products', 'tool_calls', 'grounding'}."""
        if self.client is None:
            return self._fallback(message)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []),
                    {"role": "user", "content": message}]
        shown: list[dict] = []
        calls_made: list[dict] = []
        for _ in range(self.max_tool_rounds):
            resp = self.client.chat.completions.create(
                model=LLM_MODEL, messages=messages, tools=TOOLS, temperature=0.2)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = msg.content or ""
                return {"answer": answer, "products": shown, "tool_calls": calls_made,
                        "grounding": price_grounding(answer, shown)}
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = self._run_tool(tc.function.name, args, shown)
                calls_made.append({"tool": tc.function.name, "args": args})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, default=str)})
        answer = "Sorry, I couldn't complete that. Please try rephrasing."
        return {"answer": answer, "products": shown, "tool_calls": calls_made,
                "grounding": price_grounding(answer, shown)}

    def _fallback(self, message: str) -> dict:
        """No LLM configured: handle order IDs directly, otherwise show search results."""
        order_id = re.search(r"\bAG\d{4}\b", message.upper())
        if order_id:
            status = orders.get_order_status(order_id.group(0))
            answer = status["message"] if not status["found"] else (
                f"Order {status['order_id']} ({status['item']}) is {status['status'].lower()}.")
            return {"answer": answer, "products": [], "tool_calls": [{"tool": "get_order_status"}],
                    "grounding": {"grounded": True}}
        products = self.catalog.search(message, k=5)
        if not products:
            answer = "I couldn't find matching products in stock. Try a different colour or price."
        else:
            answer = "Here are the closest matches: " + "; ".join(
                f"{p['name']} ({CURRENCY} {p['price']})" for p in products) + "."
        return {"answer": answer, "products": products, "tool_calls": [{"tool": "search_products"}],
                "grounding": price_grounding(answer, products)}
