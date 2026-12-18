# Enterprise RAG Document Intelligence Platform

**Inspired by:** Microsoft Copilot • Google NotebookLM • Glean • Notion AI

## Description
Complete Enterprise RAG (Retrieval-Augmented Generation) system. Upload PDFs, ask questions in natural language, and get accurate answers with source citations.

## Features
- Multi-PDF upload and processing
- Intelligent text chunking
- Vector embeddings + ChromaDB
- Conversational RAG with memory
- Source citations
- Clean Streamlit interface

## How to Run

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then add your OpenAI key
streamlit run app.py
```

## GitHub
https://github.com/kbsksa2006/Enterprise-RAG-Document-Intelligence-Platform
