from abc import ABC, abstractmethod

class LLMProvider(ABC):
    """Abstract base class for all AI providers."""

    @abstractmethod
    async def generate_response(self, prompt: str, **kwargs) -> dict:
        """Generates a response from the provider."""
        pass

    @abstractmethod
    async def _generate(self, prompt: str, **kwargs) -> dict:
        """Abstract method for generating a response."""
        pass
