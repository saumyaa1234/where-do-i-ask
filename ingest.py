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
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
BATCH_SIZE = 50  # Sends 50 chunks per request (stays well under 100 RPM free-tier limit)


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


def build_index():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env file.")

    client = genai.Client(api_key=api_key)
    records = extract_documents()
    if not records:
        print("No PDF text found inside data/<category>/ folders.")
        return

    print(f"Generating embeddings for {len(records)} chunks in batches of {BATCH_SIZE}...")

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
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
                print(f"  Embedded chunks {start + 1} to {start + len(batch)} / {len(records)}")
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print("  Rate limit hit—waiting 20 seconds before retrying...")
                    time.sleep(20)
                else:
                    raise

        time.sleep(1.5)

    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f)

    print(f"Saved {len(records)} embedded chunks to {INDEX_PATH}")


if __name__ == "__main__":
    build_index()