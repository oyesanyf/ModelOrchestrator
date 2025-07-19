from .base import LLMProvider

class AnthropicProvider(LLMProvider):
    """Manages Claude models."""

    async def generate_response(self, prompt: str, **kwargs) -> dict:
        return await self._generate(prompt, **kwargs)

    async def _generate(self, prompt: str, **kwargs) -> dict:
        return {"provider": "anthropic", "response": f"Anthropic response to: {prompt}"}
