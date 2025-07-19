from .base import LLMProvider

class ImageClassificationProvider(LLMProvider):
    """Image analysis and classification."""

    async def generate_response(self, prompt: str, **kwargs) -> dict:
        return await self._generate(prompt, **kwargs)

    async def _generate(self, prompt: str, **kwargs) -> dict:
        return {"provider": "image_classification", "response": f"Image classification response to: {prompt}"}
