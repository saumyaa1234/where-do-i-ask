import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

DATA_DIR = Path("data")
INDEX_PATH = Path("vector_index.json")
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1600
CHUNK_OVERLAP = 200
BATCH_SIZE = 10  # ~4,000 tokens per batch: stays safely under Free Tier TPM limit


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        start += chunk_size - overlap
    return chunks


def load_existing_embeddings() -> dict[str, list[float]]:
    if not INDEX_PATH.exists():
        return {}
    try:
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            old_records = json.load(f)
        return {
            rec["text"]: rec["embedding"]
            for rec in old_records
            if "text" in rec and "embedding" in rec
        }
    except Exception:
        return {}


def extract_documents() -> list[dict]:
    records = []
    if not DATA_DIR.exists():
        print("No 'data/' directory found.")
        return records

    for pdf_path in sorted(DATA_DIR.rglob("*.pdf")):
        category = pdf_path.parent.name
        print(f"Reading [{category}] -> {pdf_path.name}")
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for idx, chunk in enumerate(chunk_text(page_text)):
                records.append(
                    {
                        "id": f"{category}_{pdf_path.stem}_p{page_num}_c{idx}",
                        "category": category,
                        "source": pdf_path.name,
                        "page": page_num,
                        "text": chunk,
                    }
                )
    return records


def save_progress(records: list[dict]):
    embedded_only = [rec for rec in records if "embedding" in rec]
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(embedded_only, f)


def build_index():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env file.")

    client = genai.Client(api_key=api_key)
    records = extract_documents()
    if not records:
        print("No PDF text found inside data/<category>/ folders.")
        return

    cached = load_existing_embeddings()
    to_embed = []
    for rec in records:
        if rec["text"] in cached:
            rec["embedding"] = cached[rec["text"]]
        else:
            to_embed.append(rec)

    print(
        f"Total chunks: {len(records)} | Reused from cache: {len(records) - len(to_embed)} | New to embed: {len(to_embed)}"
    )

    for start in range(0, len(to_embed), BATCH_SIZE):
        batch = to_embed[start : start + BATCH_SIZE]
        texts = [rec["text"] for rec in batch]

        while True:
            try:
                response = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
                for rec, emb in zip(batch, response.embeddings):
                    rec["embedding"] = emb.values
                save_progress(records)
                print(f"  Embedded {start + len(batch)} / {len(to_embed)} new chunks (saved)")
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print("  Rate limit hit—waiting 62 seconds for quota reset...")
                    time.sleep(62)
                else:
                    raise

        if start + BATCH_SIZE < len(to_embed):
            time.sleep(3)

    save_progress(records)
    print(f"Done! Saved {len(records)} total embedded chunks to {INDEX_PATH}")


if __name__ == "__main__":
    build_index()