# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RAG-Lite is a fully local Retrieval Augmented Generation (RAG) application that provides a Q&A interface over CIS Benchmark PDF documents. It uses a local LLM via LM Studio, local embeddings, FAISS for vector storage, and a BGE reranker—all running on your machine with no cloud dependencies.

## Commands

### Development
```bash
# Install dependencies
uv pip install -e .

# Run the Streamlit app
streamlit run src/app.py

# Run with Docker
docker build -t rag-lite .
docker run -p 8501:8501 rag-lite
```

### Local LLM Setup (LM Studio)
1. Download and install [LM Studio](https://lmstudio.ai/)
2. Load your preferred model (e.g., `deepseek-r1`)
3. Start the local server (default: `http://localhost:1234/v1`)
4. Update `config.yaml` with your model name

### Alternative: Ollama
```bash
ollama pull deepseek-r1:latest      # Inference
ollama pull mxbai-embed-large       # Embedding
```
Note: Ollama uses `http://localhost:11434/v1` as the base URL.

## Configuration

All service configuration lives in `config.yaml`. This file controls:

| Section | Purpose |
|---------|---------|
| `llm` | Local LLM server URL, model name, API key |
| `embedding` | Embedding server URL, model, vector dimension |
| `reranker` | HuggingFace reranker model, enable/disable |
| `vector_db` | Vector DB type (faiss), local path, index name |
| `documents` | Local paths for chunks and corpus |

To swap providers, edit the relevant section. The code uses OpenAI-compatible APIs, so any server implementing that spec (LM Studio, Ollama, vLLM, text-generation-webui) works.

### Config Access Pattern
Use dot notation to access nested config values:
```python
from helpers import load_config
load_config("llm.base_url")       # -> "http://localhost:1234/v1"
load_config("embedding.dimension") # -> 1024
load_config("reranker.enabled")    # -> True
```

## Architecture

### RAG Pipeline Flow
1. **Query Processing** (`QueryProcessor` in `rag_pipeline.py`): Orchestrates the full RAG pipeline
2. **Embedding** (`LocalEmbeddingService` in `openai_services.py`): Converts query text to vectors via local embedding server
3. **Retrieval** (`RetrievalService` in `rag_pipeline.py`): Queries local FAISS index, loads chunk metadata from local JSON files, applies BGE reranker
4. **Prompt Augmentation** (`PromptAugmenter` in `rag_pipeline.py`): Combines query with retrieved chunks using template from `rag_prompt.md`
5. **Generation** (`LocalGenerationService` in `openai_services.py`): Generates response via local LLM with chat memory

### Key Components
- **Protocol-based interfaces**: `EmbeddingService`, `SimilarityMetric`, `GenerationService` define contracts for dependency injection
- **Frozen dataclasses with validation**: `DocumentChunk`, `Query`, `RetrievalConfig`, `RetrievedChunk` ensure immutability and valid state
- **Configuration via `config.yaml`**: All service endpoints and model names loaded through `helpers.load_config()`

### Local Vector Storage
- **FAISS index** at `vector_db.path`: Stores embeddings for similarity search (file: `{index_name}.index`)
- **ID mapping** at `vector_db.path`: Maps FAISS indices to chunk IDs (file: `{index_name}_mapping.json`)
- **Chunk JSON files** at `documents.chunks_path`: Document content and metadata (file per document: `{doc_hash}.json`)

### Reranking
The `RetrievalService` uses a BGE cross-encoder (`BAAI/bge-reranker-large`) running locally via HuggingFace transformers. Disable in config with `reranker.enabled: false`.

## Testing

Test cases are defined in `tests/retrieval_tests.yaml` as question-expected section pairs for validating retrieval accuracy.
