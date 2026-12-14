"""Build the configured LLM and embedder from settings."""

from socraticrag.deps import Settings
from socraticrag.llm.base import Embedder, LLMClient
from socraticrag.llm.fake import FakeLLM, HashEmbedder
from socraticrag.llm.guard import CachedLLM, GuardedLLM, UsageGuards


def build_llm(
    settings: Settings, *, fast: bool = False, guards: UsageGuards | None = None
) -> LLMClient:
    """Return the configured chat model (with Groq fallback when a key is set).

    Args:
        settings: App settings.
        fast: Build the background-work model (`gemini_fast_model`, minimal thinking)
            instead of the tutoring model.
        guards: Budget, breaker and cache shared by all clients; None disables them.

    Returns:
        An `LLMClient`.
    """
    if settings.llm_provider == "fake":
        return FakeLLM()
    from socraticrag.llm.gemini import GeminiClient

    model = settings.gemini_fast_model if fast else settings.gemini_model
    thinking = "minimal" if fast else (settings.gemini_thinking_level or None)
    gemini = GeminiClient(settings.gemini_api_key, model, thinking_level=thinking)
    chain: LLMClient = GuardedLLM(gemini, model, guards) if guards else gemini
    if settings.groq_api_key.get_secret_value():
        from socraticrag.llm.groq import FallbackLLM, GroqClient

        groq: LLMClient = GroqClient(settings.groq_api_key, settings.groq_model)
        if guards:
            groq = GuardedLLM(groq, settings.groq_model, guards)
        chain = FallbackLLM(chain, groq)
    if guards and guards.cache:
        chain = CachedLLM(chain, guards.cache)
    return chain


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
