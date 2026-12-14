"""Build the configured LLM and embedder from settings."""

from socraticrag.deps import Settings
from socraticrag.llm.base import Embedder, LLMClient
from socraticrag.llm.fake import FakeLLM, HashEmbedder


def build_llm(settings: Settings, *, fast: bool = False) -> LLMClient:
    """Return the configured chat model (with Groq fallback when a key is set).

    Args:
        settings: App settings.
        fast: Build the background-work model (`gemini_fast_model`, minimal thinking)
            instead of the tutoring model.

    Returns:
        An `LLMClient`.
    """
    if settings.llm_provider == "fake":
        return FakeLLM()
    from socraticrag.llm.gemini import GeminiClient

    primary: LLMClient = (
        GeminiClient(settings.gemini_api_key, settings.gemini_fast_model, thinking_level="minimal")
        if fast
        else GeminiClient(
            settings.gemini_api_key,
            settings.gemini_model,
            thinking_level=settings.gemini_thinking_level or None,
        )
    )
    if settings.groq_api_key.get_secret_value():
        from socraticrag.llm.groq import FallbackLLM, GroqClient

        return FallbackLLM(primary, GroqClient(settings.groq_api_key, settings.groq_model))
    return primary


def build_embedder(settings: Settings) -> Embedder:
    """Return the configured embedder.

    Args:
        settings: App settings.

    Returns:
        An `Embedder`.
    """
    if settings.embedding_provider == "hash":
        return HashEmbedder(settings.embedding_dim)
    if settings.embedding_provider == "fastembed":
        from socraticrag.llm.local import FastEmbedEmbedder

        return FastEmbedEmbedder(settings.fastembed_model)
    from socraticrag.llm.gemini import GeminiEmbedder

    return GeminiEmbedder(
        settings.gemini_api_key, settings.gemini_embedding_model, settings.embedding_dim
    )
