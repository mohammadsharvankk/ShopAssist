"""Download the product catalogue and build the search index.

Run once before starting the app:
    python build_index.py              # 5,000 products (default)
    CATALOG_SIZE=1000 python build_index.py   # quicker test run

Outputs go to artifacts/: catalog.parquet, text_emb.npy, img_emb.npy, images/*.jpg
Prices and stock are synthetic (the source dataset has none); they exist so the
assistant can demonstrate price filters and stock checks.
"""
import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from shopassist.config import ARTIFACTS_DIR, CATALOG_SIZE, EMBED_MODEL, IMAGES_DIR

DATASET = "ashraq/fashion-product-images-small"

# Rough AED price bands per product type, used to generate synthetic prices.
PRICE_BANDS = {
    "Tshirts": (49, 149), "Shirts": (89, 249), "Jeans": (129, 349), "Trousers": (99, 299),
    "Dresses": (149, 499), "Tops": (59, 199), "Kurtas": (99, 299), "Sarees": (199, 699),
    "Casual Shoes": (149, 449), "Sports Shoes": (199, 599), "Formal Shoes": (249, 699),
    "Heels": (149, 499), "Flats": (79, 249), "Sandals": (79, 249), "Flip Flops": (29, 99),
    "Handbags": (149, 899), "Watches": (199, 1499), "Sunglasses": (99, 699),
    "Backpacks": (99, 349), "Belts": (49, 199), "Wallets": (49, 249),
}
DEFAULT_BAND = (49, 299)


def product_text(row: dict) -> str:
    """The text that gets embedded and keyword-indexed for each product."""
    return (
        f"{row['name']}. {row['colour']} {row['article_type']} for {row['gender']}. "
        f"Category: {row['category']} / {row['sub_category']}. "
        f"Usage: {row['usage']}. Season: {row['season']}."
    )


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    print(f"Loading {DATASET} ...")
    ds = load_dataset(DATASET, split="train").shuffle(seed=42).select(range(CATALOG_SIZE))

    rows, image_paths = [], []
    for ex in tqdm(ds, desc="Saving products"):
        if not ex.get("productDisplayName") or ex.get("image") is None:
            continue
        pid = str(ex["id"])
        path = IMAGES_DIR / f"{pid}.jpg"
        ex["image"].convert("RGB").save(path, quality=85)
        low, high = PRICE_BANDS.get(ex["articleType"], DEFAULT_BAND)
        row = {
            "id": pid,
            "name": ex["productDisplayName"],
            "gender": ex["gender"],
            "category": ex["masterCategory"],
            "sub_category": ex["subCategory"],
            "article_type": ex["articleType"],
            "colour": ex["baseColour"] or "Multi",
            "season": ex["season"] or "",
            "usage": ex["usage"] or "",
            "price": int(rng.integers(low, high + 1) // 10 * 10 + 9),
            "in_stock": bool(rng.random() > 0.1),
            "image_path": f"images/{pid}.jpg",
        }
        row["text"] = product_text(row)
        rows.append(row)
        image_paths.append(path)

    catalog = pd.DataFrame(rows)
    print(f"Embedding {len(catalog)} products with {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)
    text_emb = model.encode(catalog["text"].tolist(), batch_size=64,
                            normalize_embeddings=True, show_progress_bar=True)

    from PIL import Image
    img_emb = []
    for i in tqdm(range(0, len(image_paths), 32), desc="Embedding images"):
        batch = [Image.open(p).convert("RGB") for p in image_paths[i:i + 32]]
        img_emb.append(model.encode(batch, normalize_embeddings=True))
    img_emb = np.vstack(img_emb)

    # float16 halves the file size with no practical loss for cosine search.
    np.save(ARTIFACTS_DIR / "text_emb.npy", text_emb.astype(np.float16))
    np.save(ARTIFACTS_DIR / "img_emb.npy", img_emb.astype(np.float16))
    catalog.to_parquet(ARTIFACTS_DIR / "catalog.parquet", index=False)
    print(f"Done. Index saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
