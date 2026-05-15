# 🌿 AI Vaidya – Ayurveda Intelligence Assistant

An AI-powered Q&A system for Ayurvedic knowledge. Upload any Ayurveda PDF or text, then ask natural-language questions. Answers are generated strictly from your uploaded document using Groq's LLaMA 3 model.

---

## 📁 Project Structure

```
ai-vaidya/
├── backend/
│   ├── app.py               # FastAPI server + RAG pipeline
│   ├── requirements.txt
│   └── .env.example         # Template — copy this to .env
├── frontend/
│   └── index.html           # Web UI (open directly in browser)
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/ai-vaidya.git
cd ai-vaidya
```

### 2. Set up your Groq API key

> **🔒 IMPORTANT: Never share or commit your actual API key.**

```bash
cd backend
cp .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your real key:
```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
```

Get a free key at: https://console.groq.com

### 3. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 4. Run the backend
```bash
uvicorn app:app --reload
```
Backend will start at: `http://localhost:8000`

### 5. Open the frontend
Just open `frontend/index.html` in your browser — no server needed.

---

## 🧠 How It Works

1. **Upload** — User uploads a PDF/TXT Ayurveda book
2. **Chunk** — Text is split into overlapping 500-word chunks
3. **Retrieve** — On each question, TF-IDF ranks the most relevant chunks
4. **Generate** — Top 4 chunks are sent to Groq (LLaMA 3) as context
5. **Display** — Answer + source snippet shown in the UI

---

## 🧪 Example Questions

- *What are the three doshas in Ayurveda?*
- *How is digestion described in Ayurveda?*
- *Which herbs are useful for cough and cold according to classical texts?*
- *What are the three Gunas?*
- *How does turmeric help in wound healing?*

---

## 🛠 APIs & Libraries Used

| Tool | Purpose |
|------|---------|
| [Groq](https://groq.com) | LLM inference (LLaMA 3 8B) — free tier |
| [FastAPI](https://fastapi.tiangolo.com) | Backend REST API |
| [PyMuPDF](https://pymupdf.readthedocs.io) | PDF text extraction |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Secure env variable loading |
| TF-IDF (built-in) | Semantic chunk retrieval |

---

## 🔭 Future Scope

- Replace TF-IDF with proper vector embeddings (sentence-transformers)
- Add ChromaDB or FAISS for persistent vector storage
- Support multi-document ingestion
- Add Hindi/Sanskrit query support
- Deploy on Hugging Face Spaces or Render

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
