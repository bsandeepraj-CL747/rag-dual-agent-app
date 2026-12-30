# RAG Dual-Agent App

A Retrieval-Augmented Generation (RAG) application with **two distinct AI agent personalities** that answer the same question using the same retrieved context — each in their own style.

| Agent | Personality |
|-------|-------------|
| **Robert** | Analytical, concise, data-driven |
| **Sana Querishi** | Empathetic, detailed, narrative |

## Features

- **Document upload** — PDF and TXT files
- **RAG pipeline** — chunking → sentence-transformer embeddings → FAISS vector retrieval → context assembly
- **Dual-agent responses** — side-by-side comparison of two prompt-style personalities
- **Mock/fallback mode** — works without an OpenAI API key (returns template responses showing retrieved context)

## Prerequisites

- Python 3.10+
- (Optional) An OpenAI API key for live LLM responses

## Installation

```bash
# Clone the repository
git clone https://github.com/bsandeepraj-CL747/rag-dual-agent-app.git
cd rag-dual-agent-app

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Copy the example environment file and add your OpenAI API key:

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-...your-key-here...
```

> **No key?** Leave the value as `your-key-here` or empty — the app will use mock responses that still show the full RAG pipeline output.

## Running the App

```bash
streamlit run app.py
```

The app opens at [http://localhost:8501](http://localhost:8501).

## Usage

1. **Upload documents** — Use the sidebar to upload one or more PDF/TXT files, then click **Process Documents**.
2. **Ask a question** — Type your question in the text input.
3. **Compare responses** — Robert's analytical answer appears on the left; Sana Querishi's narrative answer appears on the right.

## Project Structure

```
rag-dual-agent-app/
├── app.py              # Streamlit UI
├── rag_pipeline.py     # Document parsing, chunking, embedding, retrieval
├── agents.py           # Agent personalities and OpenAI / mock calling
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## Tech Stack

- **Streamlit** — web UI
- **FAISS** (faiss-cpu) — vector similarity search
- **sentence-transformers** — text embeddings (all-MiniLM-L6-v2)
- **OpenAI API** — LLM responses (with mock fallback)
- **PyPDF2** — PDF text extraction
- **python-dotenv** — environment variable loading
