import json
from pathlib import Path
from dotenv import load_dotenv
import pypdf
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

DATA_DIR = Path("data")
INDEX_FILE = Path("vector_index.json")

CATEGORIES = [
    "deadlines",
    "extenuating",
    "grades",
    "attendance",
    "integrity",
    "accommodation",
    "contacts",
    "food",
    "library",
]


def setup_folders():
    """Creates the 9 category folders inside data/ so you know where to drop PDFs."""
    for cat in CATEGORIES:
        (DATA_DIR / cat).mkdir(parents=True, exist_ok=True)


def extract_chunks_from_pdf(pdf_path: Path, category: str, chunk_size: int = 900, overlap: int = 150):
    reader = pypdf.PdfReader(str(pdf_path))
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if len(text) < 40:
            continue
        start = 0
        while start < len(text):
            chunk_text = text[start : start + chunk_size].strip()
            if len(chunk_text) > 50:
                chunks.append({
                    "category": category,
                    "source": pdf_path.name,
                    "page": page_num,
                    "text": chunk_text,
                })
            start += chunk_size - overlap
    return chunks


def build_index():
    setup_folders()
    all_chunks = []

    for cat in CATEGORIES:
        folder = DATA_DIR / cat
        for pdf_file in folder.glob("*.pdf"):
            print(f"Reading [{cat}] -> {pdf_file.name}")
            all_chunks.extend(extract_chunks_from_pdf(pdf_file, cat))

    if not all_chunks:
        print("Created data/ folders! Place public university PDFs inside data/<category>/ and re-run.")
        return

    print(f"Generating embeddings for {len(all_chunks)} chunks using gemini-embedding-001...")
    batch_size = 50
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        for chunk, emb in zip(batch, response.embeddings):
            chunk["embedding"] = emb.values

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f)
    print(f"Saved {len(all_chunks)} embedded chunks to {INDEX_FILE}.")


if __name__ == "__main__":
    build_index()