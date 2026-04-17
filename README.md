# 🔍 RAG Assistant — Gemini + FAISS + Streamlit

A full **Retrieval-Augmented Generation (RAG)** system that lets you chat with your own documents using Google Gemini and a local FAISS vector store.

## ✨ Features

- 📄 **Multi-format ingestion** — PDF, TXT, Markdown, and Web URLs
- 🧠 **Google Gemini Embeddings** (`models/embedding-001`)
- ⚡ **FAISS vector store** — fast local similarity search, no cloud setup
- 💬 **Gemini 1.5 Flash** for grounded, context-aware answers
- 🌐 **Streamlit UI** — upload docs, ask questions, see sources
- ☁️ **One-click deploy** to Streamlit Community Cloud

---

## 🗂 Project Structure

```
rag-gemini-faiss/
├── app.py                    # Streamlit web app
├── rag_gemini_faiss.ipynb    # Full notebook walkthrough
├── requirements.txt          # Python dependencies
├── .env.example              # API key template
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/rag-gemini-faiss.git
cd rag-gemini-faiss
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

Get a free key at [aistudio.google.com](https://aistudio.google.com/app/apikey).

### 3. Run the notebook

```bash
jupyter notebook rag_gemini_faiss.ipynb
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ☁️ Deploy to Streamlit Community Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo and set `app.py` as the entry point
4. Under **Advanced settings → Secrets**, add:

```toml
GOOGLE_API_KEY = "your-key-here"
```

5. Click **Deploy** 🎉

---

## 🏗 Architecture

```
Documents (PDF / TXT / MD / URL)
        ↓
   Text Extraction
        ↓
  Chunking (RecursiveCharacterTextSplitter)
        ↓
  Gemini Embeddings (models/embedding-001)
        ↓
   FAISS Vector Store  ←── saved to disk
        ↓
  Similarity Search (top-k chunks)
        ↓
  Gemini 1.5 Flash  →  Answer + Sources
```

## 🛠 Tech Stack

| Layer | Tool |
|-------|------|
| LLM | Gemini 1.5 Flash |
| Embeddings | Google `models/embedding-001` |
| Vector DB | FAISS (local) |
| Framework | LangChain |
| UI | Streamlit |

## 📄 License

MIT
