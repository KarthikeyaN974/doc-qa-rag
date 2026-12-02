# DocuMind — Grounded Document Q&A

A production-style Streamlit RAG application for asking questions about one or more PDF documents. Answers are generated only from retrieved document context and include inline source citations.

## Features

- Multi-PDF upload and per-page text extraction
- Overlapping text chunks with filename and page metadata
- Cached `all-MiniLM-L6-v2` embeddings with cosine similarity
- Fast local retrieval using FAISS `IndexFlatIP`
- Gemini `gemini-3.5-flash-lite` answers with grounded, cited responses
- Chat history and expandable retrieved-context transparency
- Server-side API-key configuration and clean API failure handling

## Tech Stack

- Streamlit
- pypdf
- sentence-transformers
- FAISS CPU
- Google Gen AI SDK (`google-genai`)
- NumPy

## Setup

### 1. Create and activate a virtual environment

From the project directory in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure the Gemini API key

Create `.streamlit/secrets.toml` locally:

```toml
GEMINI_API_KEY = "your-gemini-api-key"
```

For Streamlit Community Cloud, open **App settings → Secrets** and add:

```toml
GEMINI_API_KEY = "your-gemini-api-key"
```

Never commit the real key or `.streamlit/secrets.toml`.

### 4. Run the app

```powershell
streamlit run app.py
```

### 5. Use the app

1. Upload one or more PDF files.
2. Click **Process & Index PDFs**. Retrieval depth is selected automatically from the indexed corpus size.
3. Ask questions in the chat box.

No uploaded PDF or customer API key is written to disk by the application.
