# Agentic RAG PDF Extractor

This project implements an **Agentic RAG (Retrieval-Augmented Generation)** system using `smolagents` and `LangChain`. Unlike traditional RAG, this system uses an LLM-based agent that can intelligently decide how to query the document store to provide the most relevant answers.

## Features
- **Dynamic PDF Upload**: Upload one or multiple PDFs directly in the environment.
- **Document Processing**: Uses `RecursiveCharacterTextSplitter` and `PyPDFLoader` for efficient text handling.
- **Vector Search**: Leverages Meta's `FAISS` and `HuggingFace` embeddings (`all-MiniLM-L6-v2`) for semantic search.
- **Agentic Logic**: Utilizes `smolagents` `CodeAgent` to perform multi-step reasoning over retrieved documents.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements
   ```
2. Set up your Hugging Face Token or paste it once running the script, when requested

## Usage
Run the script, upload your PDF when prompted, and ask questions about the content.