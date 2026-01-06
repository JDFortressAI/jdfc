from dataclasses import dataclass
from typing import List, Protocol, Optional, Dict
from datetime import datetime
import json
import os
import numpy as np
import faiss
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from logger import logger
from helpers import load_config
from log_time import log_time

# === Data Classes ===

@dataclass(frozen=True)
class DocumentMetadata:
    file_name: str
    file_version: str
    file_date: datetime
    section_number: str
    section_heading: str
    section_page: Optional[int] = None
    document_id: Optional[str] = None
    document_tags: Optional[List[str]] = None

    def __post_init__(self):
        if not self.file_name:
            raise ValueError("file_name cannot be empty")
        if not self.section_number:
            raise ValueError("section_number cannot be empty")

@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    content: str
    metadata: DocumentMetadata
    embedding: Optional[List[float]] = None

    def __post_init__(self):
        if not self.chunk_id.strip():
            raise ValueError("chunk_id cannot be empty")
        if not self.content.strip():
            raise ValueError("content cannot be empty")

@dataclass(frozen=True)
class Query:
    text: str
    embedding: List[float]

    def __post_init__(self):
        if not self.text.strip():
            raise ValueError("query text cannot be empty")
        if not self.embedding:
            raise ValueError("embedding cannot be empty")
        if not isinstance(self.embedding, list):
            raise ValueError("embedding must be a list")
        if not all(isinstance(x, float) for x in self.embedding):
            raise ValueError("embedding must contain only floats")

@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int
    similarity_threshold: float

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if not 0 <= self.similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")

@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    similarity_score: float

    def __post_init__(self):
        if not 0 <= self.similarity_score <= 1:
            raise ValueError("similarity_score must be between 0 and 1")

@dataclass(frozen=True)
class ProcessorConfig:
    retrieval: RetrievalConfig

# === Service Interfaces ===

class EmbeddingService(Protocol):
    def embed_text(self, text: str) -> List[float]:
        ...

class SimilarityMetric(Protocol):
    def compute(self, a: List[float], b: List[float]) -> float:
        ...

class GenerationService(Protocol):
    def generate_response(self, augmented_prompt: str) -> str:
        ...

# === Core Corpus ===

class Corpus:
    """Repository for document chunks with duplicate prevention."""

    def __init__(self):
        self._chunks: List[DocumentChunk] = []
        self._chunk_ids: Dict[str, bool] = {}  # Using dict for O(1) lookup

    def _make_chunk_id(self, chunk: DocumentChunk) -> str:
        """Create a unique identifier for a chunk."""
        return f"{chunk.metadata.document_id}:{chunk.metadata.section_number}"

    def add_chunk(self, chunk: DocumentChunk) -> bool:
        """
        Add a chunk to the corpus if it doesn't exist.
        Returns True if added, False if duplicate.
        """
        chunk_id = self._make_chunk_id(chunk)
        if chunk_id in self._chunk_ids:
            logger.debug("Skipping duplicate chunk: %s", chunk_id)
            return False

        self._chunk_ids[chunk_id] = True
        self._chunks.append(chunk)
        return True

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        """
        Add multiple chunks to the corpus.
        Returns number of chunks actually added (excluding duplicates).
        """
        return sum(1 for chunk in chunks if self.add_chunk(chunk))

    def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all chunks in the corpus."""
        return self._chunks.copy()  # Return a copy to prevent modification

    def clear(self) -> None:
        """Clear all chunks from the corpus."""
        self._chunks.clear()
        self._chunk_ids.clear()

    def __len__(self) -> int:
        return len(self._chunks)

# === Similarity Implementation ===

class CosineSimilarity:
    """Compute cosine similarity between two vectors."""

    def compute(self, a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            raise ValueError("Vectors must have same dimension")

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            raise ValueError("Zero vectors are not allowed")

        return dot / (norm_a * norm_b)

# === Local Retrieval Service ===

class RetrievalService:
    """Service for retrieving relevant chunks using local FAISS index."""

    def __init__(self, reranker_model_name: str = None):
        self.vector_path = load_config("vector_db.path")
        self.index_name = load_config("vector_db.index_name")
        self.chunks_path = load_config("documents.chunks_path")

        # Load FAISS index
        index_file = os.path.join(self.vector_path, f"{self.index_name}.index")
        if os.path.exists(index_file):
            self.index = faiss.read_index(index_file)
            logger.info("Loaded FAISS index from %s with %d vectors", index_file, self.index.ntotal)
        else:
            logger.warning("FAISS index not found at %s, creating empty index", index_file)
            dimension = load_config("embedding.dimension")
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

        # Load chunk ID mapping (index position -> chunk_id)
        mapping_file = os.path.join(self.vector_path, f"{self.index_name}_mapping.json")
        if os.path.exists(mapping_file):
            with open(mapping_file, 'r') as f:
                self.id_mapping = json.load(f)
            logger.info("Loaded ID mapping with %d entries", len(self.id_mapping))
        else:
            self.id_mapping = []
            logger.warning("ID mapping not found at %s", mapping_file)

        # Initialize BGE reranker if requested
        if reranker_model_name:
            self.reranker_tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
            self.reranker_model = AutoModelForSequenceClassification.from_pretrained(reranker_model_name)
            logger.info("Loaded BGE re-ranker model: %s", reranker_model_name)
        else:
            self.reranker_tokenizer = None
            self.reranker_model = None

    def _load_chunk_data(self, chunk_id: str) -> Optional[dict]:
        """Load chunk data from local JSON file."""
        # chunk_id format: {doc_hash}_{section_id}
        doc_hash = chunk_id.split("_")[0]
        chunk_file = os.path.join(self.chunks_path, f"{doc_hash}.json")

        if not os.path.exists(chunk_file):
            logger.warning("Chunk file not found: %s", chunk_file)
            return None

        with open(chunk_file, 'r') as f:
            all_chunks = json.load(f)

        for chunk in all_chunks:
            if chunk["chunk_id"] == chunk_id:
                return chunk

        logger.warning("Chunk ID %s not found in %s", chunk_id, chunk_file)
        return None

    @log_time("rerank_with_bge")
    def rerank_with_bge(
        self,
        query_text: str,
        retrieved_chunks: List[RetrievedChunk],
        top_n: int = 1
    ) -> List[RetrievedChunk]:
        """Re-rank retrieved chunks with BGE cross-encoder."""
        if not self.reranker_model:
            logger.warning("BGE re-ranker is not configured, skipping reranking.")
            return retrieved_chunks

        pairs = [(query_text, rc.chunk.content) for rc in retrieved_chunks]

        inputs = self.reranker_tokenizer(
            [q for q, c in pairs],
            [c for q, c in pairs],
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        with torch.no_grad():
            outputs = self.reranker_model(**inputs)
            scores = outputs.logits.squeeze(-1)

        # Rank the retrieved chunks by BGE re-ranker scores
        sorted_indices = torch.topk(scores, k=min(top_n, len(retrieved_chunks))).indices.tolist()
        sorted_indices = [x for x in sorted_indices if scores[x].item() > scores[sorted_indices[0]].item() * 0.5]

        reranked_chunks = [retrieved_chunks[i] for i in sorted_indices]

        for idx, rc in enumerate(reranked_chunks):
            logger.info("Re-ranked chunk from section %s with BGE score %.3f",
                        rc.chunk.metadata.section_number, scores[sorted_indices[idx]].item())

        logger.info("Re-ranked chunks with BGE cross-encoder.")
        return reranked_chunks

    @log_time("retrieve_similar_chunks")
    def retrieve_similar_chunks(
        self, query: Query, config: RetrievalConfig
    ) -> List[RetrievedChunk]:
        """
        Retrieve chunks similar to the query using local FAISS index.
        Returns list of chunks sorted by similarity score.
        """
        if self.index.ntotal == 0:
            logger.warning("FAISS index is empty, no chunks to retrieve")
            return []

        # Normalize query vector for cosine similarity
        query_vector = np.array([query.embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)

        # Search FAISS index
        scores, indices = self.index.search(query_vector, config.top_k)

        logger.info("Retrieved %d chunks from FAISS index", len(indices[0]))
        logger.info("  with scores: %s", [round(s, 2) for s in scores[0]])

        # Build RetrievedChunk list
        results = []
        for idx, (faiss_idx, score) in enumerate(zip(indices[0], scores[0])):
            if faiss_idx < 0 or faiss_idx >= len(self.id_mapping):
                continue

            chunk_id = self.id_mapping[faiss_idx]
            data = self._load_chunk_data(chunk_id)

            if not data:
                continue

            # Reconstruct DocumentMetadata + DocumentChunk
            meta = data["metadata"]
            metadata = DocumentMetadata(
                file_name=meta["file_name"],
                file_version=meta["file_version"],
                file_date=datetime.fromisoformat(meta["file_date"]),
                section_number=meta["section_number"],
                section_heading=meta["section_heading"],
                section_page=meta.get("section_page"),
                document_id=meta.get("document_id")
            )
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                content=data["content"],
                metadata=metadata
            )

            # Convert inner product score to 0-1 range (already normalized, so it's cosine similarity)
            similarity_score = float(max(0, min(1, (score + 1) / 2)))  # Map [-1,1] to [0,1]
            results.append(RetrievedChunk(chunk=chunk, similarity_score=similarity_score))

        # Filter by threshold and sort
        results = [r for r in results if r.similarity_score >= config.similarity_threshold]
        results.sort(key=lambda r: r.similarity_score, reverse=True)

        logger.info("Retrieved %d chunks above threshold %.2f", len(results), config.similarity_threshold)
        for r in results:
            logger.info("Chunk %s score %.3f", r.chunk.chunk_id, r.similarity_score)

        # Rerank if enabled
        if self.reranker_model and len(results) > 1:
            logger.info("Reranking %d chunks...", len(results))
            results = self.rerank_with_bge(query.text, results)

        return results

# === Prompt Augmentation ===

class PromptAugmenter:
    """Service for augmenting queries with retrieved context."""

    def __init__(self, prompt_template_path: Optional[str] = None):
        """
        Initialize with optional prompt template path.
        If not provided, uses default template.
        """
        self.prompt_template = self._load_template(prompt_template_path)

    def _load_template(self, template_path: Optional[str]) -> str:
        """Load prompt template from file or use default."""
        if template_path:
            with open(template_path, 'r') as f:
                return f.read()
        return "{user_query}\n\nContext:\n{retrieved_chunks_text}"

    def augment_query(self, query: Query, retrieved_chunks: List[RetrievedChunk]) -> str:
        """Augment query with retrieved chunks using template."""
        logger.info("Augmenting query with %d retrieved chunks", len(retrieved_chunks))

        retrieved_chunk_text = ""
        for rc in retrieved_chunks:
            md = rc.chunk.metadata
            context_line = f"[Section {md.section_number} of {md.file_name}]: {rc.chunk.content}"
            retrieved_chunk_text += context_line + "\n"

        prompt = self.prompt_template.format(
            user_query=query.text,
            retrieved_chunks_text=retrieved_chunk_text
        )

        estimated_tokens = len(prompt) // 4
        logger.debug("Generated augmented prompt with ~%d tokens", estimated_tokens)
        return prompt

# === Query Processor ===

class QueryProcessor:
    """Main service for processing queries using RAG pipeline."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        retrieval_service: RetrievalService,
        prompt_augmenter: PromptAugmenter,
        generation_service: GenerationService,
        config: ProcessorConfig
    ):
        self.embedding_service = embedding_service
        self.retrieval_service = retrieval_service
        self.prompt_augmenter = prompt_augmenter
        self.generation_service = generation_service
        self.config = config
        logger.info("Initialized QueryProcessor with config: %s", config)

    def pre_gen_process(self, query_text: str) -> str:
        """
        Process a query through the RAG pipeline until the generation.
        Returns augmented response.
        """
        if not query_text.strip():
            raise ValueError("Query text cannot be empty")

        logger.info("Processing query: %s", query_text)
        query_embedding = self.embedding_service.embed_text(query_text)
        query = Query(text=query_text, embedding=query_embedding)

        retrieved_chunks = self.retrieval_service.retrieve_similar_chunks(
            query, self.config.retrieval
        )
        if retrieved_chunks:
            augmented_prompt = self.prompt_augmenter.augment_query(query, retrieved_chunks)
        else:
            augmented_prompt = query_text
        logger.info("Augmented prompt: %s", augmented_prompt)
        return augmented_prompt

    def process_query(self, query_text: str) -> str:
        """
        Process a query through the RAG pipeline after retrieval.
        Returns generated response.
        """
        augmented_prompt = self.pre_gen_process(query_text)
        if augmented_prompt == query_text:
            response = "Your query is unrelated to the subject in corpus. "
            response += "Would you like to make another query?\n\n\n\n"
            response += "Did You Know?\n\n"
            didyouknowprompt = f"Generate a random and fun and insightful did-you-know factoid about CIS Benchmarks in less than 30 words. If possible, make it relevant to the user query here: ***{query_text}***; it can even be technical if relevant to user query. Just give the factoid, nothing else. (no preamble etc)"
            response += self.generation_service.generate_response(didyouknowprompt)
        else:
            response = self.generation_service.generate_response(augmented_prompt)
        logger.info("Query processing completed")
        logger.info("Response: %s", response)
        return response
