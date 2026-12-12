# Publishing ShopAssist (GitHub + Hugging Face Spaces)

Steps for Windows. Work in `C:\shopassist`.

## 1. Run it locally first

```powershell
cd C:\shopassist
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
$env:CATALOG_SIZE="1000"; python build_index.py      # quick trial run (~3-5 min)
python app.py                                          # check http://127.0.0.1:7860
```

If the trial works, build the full index:

```powershell
Remove-Item Env:CATALOG_SIZE
python build_index.py
python evaluate.py          # copy the table into README.md
```

If `build_index.py` fails with a `KeyError` on a column name, the dataset's column names
differ from what the script expects. Print them with:
`python -c "from datasets import load_dataset; print(load_dataset('ashraq/fashion-product-images-small', split='train').column_names)"`
and adjust the names in `build_index.py`.

## 2. Push the code to GitHub

1. Create an empty public repo on GitHub named `shopassist` (no README).
2. Then:

```powershell
git init
git add .
git commit -m "ShopAssist: GenAI shopping assistant with hybrid search, RAG, tools and photo search"
git branch -M main
git remote add origin https://github.com/mohammadsharvankk/shopassist.git
git push -u origin main
```

`artifacts/` is git-ignored, so the large index stays out of GitHub.

## 3. Deploy the demo to Hugging Face Spaces

1. Create a free account at huggingface.co, then **New Space**: name `shopassist`, SDK **Gradio**, hardware **CPU basic (free)**, public.
2. Create an access token with **write** permission (Settings > Access Tokens).
3. Upload the code and the index:

```powershell
pip install huggingface_hub
huggingface-cli login            # paste the write token
python -c "from huggingface_hub import HfApi; api=HfApi(); r='mohammadsharvankk/shopassist'; api.upload_folder(folder_path='.', repo_id=r, repo_type='space', ignore_patterns=['.venv/*','artifacts/*','.git/*','__pycache__/*']); api.upload_folder(folder_path='artifacts', path_in_repo='artifacts', repo_id=r, repo_type='space')"
```

Replace `mohammadsharvankk` with your Hugging Face username if it is different.

4. Optional, for LLM answers: in the Space, go to **Settings > Variables and secrets**, add a secret
   `OPENAI_API_KEY`. Without it the demo still works, showing search results instead of chat answers.
   Set a low monthly spend limit on the API key, because the demo is public.
5. Wait for the build (5-10 minutes), then add the Space link to the README and your CV.

## 4. Before the interview

- Try every example in the demo and one photo from your phone.
- Know your evaluation numbers and why hybrid beats BM25 or dense alone (or why it doesn't on some queries).
- Be ready to explain the "What I would add for production" list in the README.
