from openai import OpenAI
from typing import List, Protocol, Dict
from logger import logger

# === Embedding Service Protocol ===

class EmbeddingService(Protocol):
    def embed_text(self, text: str) -> List[float]:
        ...

# === Generation Service Protocol ===

class GenerationService(Protocol):
    def generate_response(self, augmented_prompt: str) -> str:
        ...

# === Local LLM Implementation (OpenAI-compatible API) ===

class LocalEmbeddingService:
    """Embedding service using local server (LM Studio, Ollama, etc.)."""

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        logger.info("Initialized LocalEmbeddingService at %s with model: %s", base_url, model)

    def embed_text(self, text: str) -> List[float]:
        if not text.strip():
            raise ValueError("Cannot embed empty text.")

        estimated_tokens = len(text) // 4
        logger.debug("Embedding text with ~%d tokens", estimated_tokens)

        response = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        logger.debug("Successfully generated embedding")
        return response.data[0].embedding


class LocalGenerationService:
    """Generation service using local LLM server (LM Studio, Ollama, etc.)."""

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed", memory_window: int = 1):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.memory_window = memory_window
        self.chat_memory: List[Dict[str, str]] = [
            {"role": "system", "content": "You are a helpful assistant."}
        ]
        logger.info("Initialized LocalGenerationService at %s with model: %s", base_url, model)

    def generate_response(self, augmented_prompt: str) -> str:
        if not augmented_prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        estimated_input_tokens = len(augmented_prompt) // 4
        logger.info("Generating response for prompt with ~%d tokens", estimated_input_tokens)
        logger.debug("Full prompt: %s", augmented_prompt)

        self.chat_memory.append({"role": "user", "content": augmented_prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.chat_memory,
        )

        assistant_reply = response.choices[0].message.content.strip()
        estimated_output_tokens = len(assistant_reply) // 4
        logger.info("Generated response with ~%d tokens", estimated_output_tokens)
        logger.debug("Full response: %s", assistant_reply)

        # Add only the last N lines of the assistant's response to memory
        reply_lines = assistant_reply.splitlines()
        truncated_reply = "\n".join(reply_lines[-self.memory_window:])

        self.chat_memory.append({"role": "assistant", "content": truncated_reply})
        logger.debug("Updated chat memory with truncated response")

        return assistant_reply
