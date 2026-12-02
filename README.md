# DocuMind — Grounded Document Q&A

A production-style Streamlit RAG application for asking questions about one or more PDF documents. Answers are generated only from retrieved document context and include inline source citations.

## Features

- Multi-PDF upload and per-page text extraction
- Overlapping text chunks with filename and page metadata
- Cached `all-MiniLM-L6-v2` embeddings with cosine similarity
- Fast local retrieval using FAISS `IndexFlatIP`
- Gemini `gemini-2.5-flash` answers with grounded, cited responses
- Chat history and expandable retrieved-context transparency
- Clean handling for unreadable PDFs, missing API keys, and API failures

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

### 3. Run the app

```powershell
streamlit run app.py
```

### 4. Use the app

1. Enter a Gemini API key in the sidebar.
2. Upload one or more PDF files.
3. Select Top-K and click **Process & Index PDFs**.
4. Ask questions in the chat box.

No API key or uploaded document data is written to disk by the application.
