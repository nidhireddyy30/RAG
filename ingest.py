
import os
import re
import pdfplumber
import chromadb
from pathlib import Path
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PDF_PATH = Path(os.getenv(
    "PDF_PATH", str(BASE_DIR / "data" / "KLH_Document.pdf")
))

CHROMA_PATH = os.getenv(
    "CHROMA_PATH", str(BASE_DIR / "chroma_db")
)

COLLECTION_NAME = "klh_regulations"


def table_to_markdown(table):
    if not table:
        return ""

    rows = []

    for row in table:
        rows.append([
            str(cell).replace("\n", " ").strip()
            if cell else ""
            for cell in row
        ])

    if not rows:
        return ""

    header = rows[0]
    separator = ["---"] * len(header)

    result = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |"
    ]

    for row in rows[1:]:
        row += [""] * (len(header) - len(row))
        result.append("| " + " | ".join(row) + " |")

    return "\n".join(result)


def detect_section_title(text, fallback):
    for line in text.splitlines():
        line = line.strip()

        if (
            len(line) < 80
            and re.match(
                r"^(\d+(\.\d+)*\s+[A-Z]|Section\s+\d+)",
                line,
                re.IGNORECASE
            )
        ):
            return line

    return fallback


def chunk_text(text, max_chars=1200, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start + max_chars // 2:
                end = boundary

        chunk = text[start:end].strip()

        if len(chunk) > 40:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


def ingest_pdf():

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    print(f"Reading PDF: {PDF_PATH}")

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    current_section = "General Regulations"
    chunk_counter = 0

    with pdfplumber.open(PDF_PATH) as pdf:

        for page_index, page in enumerate(pdf.pages):

            page_number = page_index + 1

            print(f"Processing page {page_number}...")

            raw_text = page.extract_text() or ""

            detected = detect_section_title(
                raw_text,
                current_section
            )

            current_section = detected

            for chunk in chunk_text(raw_text):

                documents.append(
                    f"[Page {page_number} | "
                    f"Section: {current_section}]\n{chunk}"
                )

                metadatas.append({
                    "page": page_number,
                    "section": current_section,
                    "type": "text"
                })

                ids.append(f"chunk_{chunk_counter}")
                chunk_counter += 1

            tables = page.extract_tables() or []

            for table_index, table in enumerate(tables):

                markdown_table = table_to_markdown(table)

                if not markdown_table.strip():
                    continue

                documents.append(
                    f"[Page {page_number} | "
                    f"Section: {current_section} | "
                    f"Table {table_index + 1}]\n"
                    f"{markdown_table}"
                )

                metadatas.append({
                    "page": page_number,
                    "section": current_section,
                    "type": "table"
                })

                ids.append(f"chunk_{chunk_counter}")
                chunk_counter += 1

    if not documents:
        raise ValueError(
            "No text or tables could be extracted from the PDF."
        )

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("\nPDF indexing completed!")
    print(f"Total chunks: {len(documents)}")
    print(f"Text and tables indexed into: {CHROMA_PATH}")


if __name__ == "__main__":
    ingest_pdf()
