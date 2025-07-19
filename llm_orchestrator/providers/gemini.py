from .base import LLMProvider

class GeminiProvider(LLMProvider):
    """Processes Google Gemini requests."""

    async def generate_response(self, prompt: str, **kwargs) -> dict:
        return await self._generate(prompt, **kwargs)

    async def _generate(self, prompt: str, **kwargs) -> dict:
        return {"provider": "gemini", "response": f"Gemini response to: {prompt}"}
