"""
Enterprise AI Knowledge Assistant - Agentic RAG Platform
Skills: Python, LLMs, RAG, document processing, text embeddings, semantic retrieval,
prompt engineering, agent workflow, tool/function calling.

Put .txt and/or .pdf files in ./knowledge_base, then run:
    pip install -r requirements.txt
    python 02_enterprise_agentic_rag.py

Set OPENAI_API_KEY in your environment to enable generated answers.
Without an API key, the app returns retrieved document excerpts (retrieval-only mode).
"""

import os
from pathlib import Path
from typing import List, Dict

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

KB_DIR = Path("knowledge_base")
CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def read_documents(folder: Path) -> List[Dict[str, str]]:
    """Load plain-text and PDF documents from the knowledge-base folder."""
    documents = []
    folder.mkdir(exist_ok=True)
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".txt":
            content = path.read_text(encoding="utf-8", errors="ignore")
        elif path.suffix.lower() == ".pdf":
            if PdfReader is None:
                print("Install pypdf to read PDF files.")
                continue
            reader = PdfReader(str(path))
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        if content.strip():
            documents.append({"source": str(path), "text": content})
    return documents


def split_into_chunks(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


class KnowledgeAssistant:
    def __init__(self, documents):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.chunks = []
        for doc in documents:
            for chunk in split_into_chunks(doc["text"]):
                self.chunks.append({"source": doc["source"], "text": chunk})
        if not self.chunks:
            raise ValueError("No documents found. Add .txt or .pdf files to ./knowledge_base.")
        self.embeddings = self.model.encode(
            [item["text"] for item in self.chunks], normalize_embeddings=True
        )
        self.client = None
        if os.getenv("OPENAI_API_KEY") and OpenAI:
            self.client = OpenAI()

    def retrieve(self, question: str, top_k=4):
        query_vector = self.model.encode([question], normalize_embeddings=True)
        scores = cosine_similarity(query_vector, self.embeddings)[0]
        best_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in best_indices
        ]

    def choose_tool(self, question: str):
        """Small agent router: choose a retrieval strategy from the user's intent."""
        q = question.lower()
        if any(word in q for word in ["summarize", "summary", "overview"]):
            return "summary"
        if any(word in q for word in ["compare", "difference", "versus"]):
            return "comparison"
        return "question_answering"

    def answer(self, question: str):
        tool = self.choose_tool(question)
        retrieved = self.retrieve(question, top_k=6 if tool == "comparison" else 4)
        context = "\n\n".join(
            f"[Source: {item['source']} | relevance: {item['score']:.3f}]\n{item['text']}"
            for item in retrieved
        )

        if not self.client:
            return "RETRIEVED CONTEXT (configure OPENAI_API_KEY for an LLM answer):\n\n" + context

        system_prompt = (
            "You are an enterprise knowledge assistant. Answer only from the supplied context. "
            "If the context does not contain the answer, say so. Cite source filenames in your answer. "
            "Do not invent policies, facts, or figures."
        )
        user_prompt = f"Task type: {tool}\nQuestion: {question}\n\nRetrieved context:\n{context}"
        response = self.client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            instructions=system_prompt,
            input=user_prompt
        )
        return response.output_text


def main():
    docs = read_documents(KB_DIR)
    if not docs:
        print("No documents found. Add .txt or .pdf files to the knowledge_base folder.")
        return
    assistant = KnowledgeAssistant(docs)
    print(f"Indexed {len(docs)} documents into {len(assistant.chunks)} chunks.")
    print("Enterprise Knowledge Assistant (type 'exit' to stop)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            print("\nAssistant:", assistant.answer(question))


if __name__ == "__main__":
    main()
