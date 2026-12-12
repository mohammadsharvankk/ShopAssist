"""Gradio demo for ShopAssist (this is the file Hugging Face Spaces runs).

Run locally:  python app.py   then open http://127.0.0.1:7860
"""
from __future__ import annotations

import gradio as gr

from shopassist.agent import ShopAssistant
from shopassist.config import CURRENCY
from shopassist.search import Catalog

catalog = Catalog()
assistant = ShopAssistant(catalog)

# Load the embedding model now, so the first customer query isn't slow.
print("Loading the embedding model ...")
catalog.model.encode(["warm-up"], normalize_embeddings=True)
print("Model ready.")

EXAMPLES = [
    "Black running shoes for men under 400",
    "Something comfortable to wear at the beach",
    "A smart watch gift for my dad",
    "Where is my order AG1002?",
    "I want to return order AG1001, it doesn't fit",
]


def to_gallery(products: list[dict]) -> list[tuple[str, str]]:
    return [(p["image"], f"{p['name']} · {CURRENCY} {p['price']}") for p in products]


def respond(message: str, history: list[dict]):
    # Keep only role/content so the history is valid input for the LLM.
    clean = [{"role": m["role"], "content": m["content"]} for m in history
             if isinstance(m.get("content"), str)]
    out = assistant.chat(message, clean)
    answer = out["answer"]
    if not out["grounding"].get("grounded", True):
        answer += "\n\n_(Check: a price above did not match any retrieved product.)_"
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": answer}]
    tools = ", ".join(c["tool"] for c in out["tool_calls"]) or "none"
    return "", history, to_gallery(out["products"]), f"Tools used: {tools}"


def photo_search(image):
    if image is None:
        return []
    return to_gallery(catalog.search_by_image(image, k=8))


with gr.Blocks(title="ShopAssist") as demo:
    gr.Markdown(
        "# ShopAssist\nA GenAI shopping assistant over 5,000 fashion products: hybrid search, "
        "RAG answers, order and return tools, and photo search. Prices and stock are synthetic."
    )
    with gr.Tab("Chat"):
        chatbot = gr.Chatbot(type="messages", height=380)
        box = gr.Textbox(placeholder="Ask for a product, or about an order (try AG1001 to AG1004)",
                         show_label=False)
        gr.Examples(EXAMPLES, inputs=box)
        tools_used = gr.Markdown()
        gallery = gr.Gallery(label="Products", columns=5, height=260)
        box.submit(respond, [box, chatbot], [box, chatbot, gallery, tools_used])
    with gr.Tab("Photo search"):
        gr.Markdown("Upload a photo of a clothing item or accessory to find similar products.")
        with gr.Row():
            img = gr.Image(type="pil", label="Your photo", height=300)
            photo_results = gr.Gallery(label="Similar products", columns=4, height=300)
        img.change(photo_search, img, photo_results)

if __name__ == "__main__":
    demo.launch()
