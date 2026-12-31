# Paystack AI Customer Support Assistant

A Retrieval-Augmented Generation (RAG) application that answers questions about Paystack products, services, payments, transfers, and account management using Paystack's public documentation.

## Overview

The Paystack AI Customer Support Assistant combines semantic document retrieval with Google's Gemini language model to provide context-grounded answers to user questions.

Instead of relying entirely on the language model's pretrained knowledge, the application retrieves relevant information from a knowledge base of Paystack documentation before generating responses.

## Architecture

1. **Document Processing:** Loads and extracts text from Paystack PDF documentation.
2. **Text Chunking:** Splits extracted documents into smaller overlapping chunks.
3. **Embeddings:** Converts text chunks into numerical representations using Sentence Transformers (`all-MiniLM-L6-v2`).
4. **Vector Database:** Stores and searches document embeddings using FAISS.
5. **Retrieval:** Uses Maximum Marginal Relevance (MMR) to retrieve relevant information.
6. **Generation:** Uses Google Gemini to generate answers grounded in retrieved documentation.
7. **Backend API:** FastAPI exposes the question-answering functionality.
8. **Frontend:** Streamlit provides an interactive chat interface.

## Technology Stack

- Python
- LangChain
- Google Gemini
- Sentence Transformers
- FAISS
- FastAPI
- Streamlit
- Uvicorn

## Project Structure

```text
RAG/
├── api.py
├── app.py
├── llm.py
├── pyproject.toml
├── requirements.txt
├── uv.lock
├── README.md
├── vector_store/
│   ├── index.faiss
│   └── index.pkl
└── src/
    └── rag/
        ├── audit_document.py
        ├── load_documents.py
        ├── chuck_documents.py
        ├── text_embedding.py
        ├── vector_store.py
        ├── retrieve.py
        └── retrieve_document.py
```

## Running Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

### 4. Start the FastAPI backend

```bash
uv run uvicorn api:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the Streamlit frontend

In another terminal:

```bash
uv run streamlit run app.py
```

## Environment Variables

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | Google Gemini API key |

Never commit your API key or `.env` file to GitHub.

## Limitations

- Answer quality depends on the relevance and coverage of retrieved documentation.
- Responses are limited to information available in the indexed knowledge base.
- Gemini API availability and usage quotas can affect response generation.
- The application does not represent an official Paystack support channel.

## Future Improvements

- Improve retrieval accuracy and document coverage.
- Add source-level references for answer verification.
- Add response caching and API rate limiting.

## Author

**Sodiq Raifu**

GitHub: https://github.com/Sodiq-Raifu

Portfolio: https://sodiq-raifu.github.io/sodiqraifu.github.io/