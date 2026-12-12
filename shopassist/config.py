"""Central settings, overridable with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
IMAGES_DIR = ARTIFACTS_DIR / "images"

# One CLIP model embeds both product text and product photos into the same space,
# so text search, photo search and "similar items" all share one index.
EMBED_MODEL = os.getenv("EMBED_MODEL", "clip-ViT-B-32")

# Any OpenAI-compatible endpoint works (OpenAI, Azure OpenAI, Groq, Ollama, ...).
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")  # None = default OpenAI endpoint
LLM_API_KEY = os.getenv("OPENAI_API_KEY")

CATALOG_SIZE = int(os.getenv("CATALOG_SIZE", "5000"))
RRF_K = 60  # standard constant for reciprocal rank fusion
CURRENCY = "AED"
