import os
from typing import Optional

class ApiKeyManager:
    """
    Manages API keys for different providers.
    """

    def __init__(self):
        self._openai_api_key = os.environ.get("OPENAI_API_KEY")
        self._anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        self._gemini_api_key = os.environ.get("GEMINI_API_KEY")
        self._huggingface_token = os.environ.get("HUGGINGFACE_TOKEN")

    def get_api_key(self, provider: str) -> Optional[str]:
        """
        Returns the API key for the specified provider.
        """
        if provider == "openai":
            return self._openai_api_key
        elif provider == "anthropic":
            return self._anthropic_api_key
        elif provider == "gemini":
            return self._gemini_api_key
        elif provider == "huggingface":
            return self._huggingface_token
        return None
