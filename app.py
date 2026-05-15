"""
AI Vaidya - Ayurveda Q&A Backend
FastAPI + Groq + In-memory RAG pipeline
"""

import os
import re
import math
from collections import Counter
from typing import List, Optional

import fitz  # PyMuPDF
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Vaidya API")

# Allow frontend to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Groq client ──────────────────────────────────────────────────────────────
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── In-memory store ──────────────────────────────────────────────────────────
chunks: List[str] = []          # text chunks
doc_name: str = ""              # uploaded file name


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_text_from_pdf(data: bytes) -> str:
    doc = fitz.open(stream=data, filetype="pdf")
    return "\n".join(page.get_text() for page in doc)


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    result = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i: i + size])
        result.append(chunk)
        i += size - overlap
    return result


def tokenize(text: str) -> List[str]:
    return re.findall(r'\b[a-z]{2,}\b', text.lower())


def tfidf_score(query_tokens: List[str], chunk: str, all_chunks: List[str]) -> float:
    """Simple TF-IDF relevance score."""
    chunk_tokens = tokenize(chunk)
    chunk_counter = Counter(chunk_tokens)
    total = len(chunk_tokens) or 1
    score = 0.0
    for token in query_tokens:
        tf = chunk_counter.get(token, 0) / total
        df = sum(1 for c in all_chunks if token in c.lower())
        idf = math.log((len(all_chunks) + 1) / (df + 1)) + 1
        score += tf * idf
    return score


def retrieve_top_chunks(query: str, k: int = 4) -> List[str]:
    if not chunks:
        return []
    q_tokens = tokenize(query)
    scored = [(tfidf_score(q_tokens, c, chunks), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:k]]


# ── API models ────────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    source_snippet: str
    doc_name: str


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "AI Vaidya API running", "doc_loaded": bool(chunks)}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global chunks, doc_name

    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(400, "Only PDF or TXT files are supported.")

    data = await file.read()

    if file.filename.endswith(".pdf"):
        text = extract_text_from_pdf(data)
    else:
        text = data.decode("utf-8", errors="ignore")

    if len(text.strip()) < 200:
        raise HTTPException(400, "File appears empty or too short.")

    chunks = chunk_text(text)
    doc_name = file.filename

    return {
        "message": f"Loaded '{doc_name}' — {len(chunks)} chunks created.",
        "chunks": len(chunks),
        "filename": doc_name,
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):
    if not chunks:
        raise HTTPException(400, "No document loaded. Please upload an Ayurveda text first.")

    top_chunks = retrieve_top_chunks(req.question, k=4)
    context = "\n\n---\n\n".join(top_chunks)

    prompt = f"""You are AI Vaidya, an expert Ayurvedic assistant.
Answer the user's question using ONLY the provided Ayurvedic text excerpts below.
If the answer is not in the text, say "This information is not found in the uploaded text."
Be clear, helpful, and cite the relevant concept when possible.

TEXT EXCERPTS:
{context}

QUESTION: {req.question}

ANSWER:"""

    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.3,
    )

    answer = response.choices[0].message.content.strip()
    snippet = top_chunks[0][:400] + "..." if top_chunks else ""

    return AnswerResponse(answer=answer, source_snippet=snippet, doc_name=doc_name)


@app.get("/status")
def status():
    return {
        "doc_loaded": bool(chunks),
        "doc_name": doc_name,
        "total_chunks": len(chunks),
    }
