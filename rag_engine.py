
import os
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
COLLECTION_NAME = "klh_regulations"

OUT_OF_SCOPE_MSG = (
    "The requested information is not available in the provided "
    "KLH_Document.pdf."
)

GREETINGS = {
    "hi", "hello", "hey", "hii", "hiii",
    "good morning", "good afternoon", "good evening"
}

STOPWORDS = {
    "the", "and", "for", "with", "from", "that",
    "this", "what", "when", "where", "which", "how",
    "why", "are", "is", "was", "were", "be", "been",
    "to", "of", "in", "on", "at", "by", "or",
    "an", "a", "can", "do", "does", "did",
    "will", "would", "should", "could", "have",
    "has", "had", "i", "my", "me", "we", "you",
    "your", "they", "them", "it"
}

client_chroma = chromadb.PersistentClient(path=CHROMA_PATH)

emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client_chroma.get_collection(
    name=COLLECTION_NAME,
    embedding_function=emb_fn
)


def query_terms(query):
    words = re.findall(r"[a-zA-Z0-9%]+", query.lower())

    return [
        word for word in words
        if (len(word) > 2 or word.isdigit() or "%" in word)
        and word not in STOPWORDS
    ]


def split_sentences(text):
    text = re.sub(r"\|\s*\[Page\s+\d+.*?\]", "", text)
    text = re.sub(r"\s*\|\s*", ". ", text)
    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9(])",
        text
    )

    return [
        sentence.strip(" -•|\t")
        for sentence in sentences
        if len(sentence.strip()) >= 20
    ]


def answer_question(query, top_k=8):

    clean_query = (query or "").strip()

    if not clean_query:
        return {
            "answer": "Please enter a question.",
            "citations": [],
            "out_of_scope": False
        }

    if clean_query.lower() in GREETINGS:
        return {
            "answer": (
                "Hello! Ask me about KLH academic regulations, "
                "attendance, grading, examinations or credits."
            ),
            "citations": [],
            "out_of_scope": False
        }

    terms = query_terms(clean_query)

    if not terms:
        return {
            "answer": OUT_OF_SCOPE_MSG,
            "citations": [],
            "out_of_scope": True
        }

    results = collection.query(
        query_texts=[clean_query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    matches = []
    seen = set()

    for rank, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances)
    ):

        if distance > 0.65:
            continue

        page = metadata.get("page", "N/A")
        section = metadata.get("section", "General")

        for sentence in split_sentences(document):

            normalized = re.sub(r"\W+", "", sentence.lower())

            if normalized in seen:
                continue

            seen.add(normalized)

            hits = sum(
                1 for term in terms
                if re.search(
                    rf"\b{re.escape(term)}\b",
                    sentence.lower()
                )
            )

            if hits == 0:
                continue

            score = hits * 10 - rank * 0.5 - distance

            matches.append({
                "score": score,
                "text": sentence,
                "page": page,
                "section": section,
                "distance": distance
            })

    if not matches:
        return {
            "answer": OUT_OF_SCOPE_MSG,
            "citations": [],
            "out_of_scope": True
        }

    matches.sort(key=lambda item: item["score"], reverse=True)

    selected = matches[:3]

    answer = "**Answer:**\n"

    for item in selected:
        answer += f"- {item['text']}\n"

    citations = []
    seen_sources = set()

    for item in selected:

        key = (item["page"], item["section"])

        if key in seen_sources:
            continue

        seen_sources.add(key)

        citations.append({
            "page": item["page"],
            "section": item["section"],
            "type": "text",
            "relevance": round(
                max(0, (1 - item["distance"]) * 100), 1
            )
        })

    answer += "\n**Sources:**\n"

    for citation in citations:
        answer += (
            f"- {citation['section']}, "
            f"Page {citation['page']}\n"
        )

    return {
        "answer": answer,
        "citations": citations,
        "out_of_scope": False
    }
