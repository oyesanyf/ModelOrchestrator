from typing import Dict, Any, Optional, List
from .config import ModelConfig, ConfigurationManager
from .model_selector import HybridModelSelector
from .providers.base import LLMProvider
from .providers.openai import OpenAIProvider
from .providers.anthropic import AnthropicProvider
from .providers.gemini import GeminiProvider
from .providers.huggingface import HuggingFaceProvider
from .providers.ocr import OCRProvider
from .providers.image_classification import ImageClassificationProvider
from .decision_engine import MLEnhancedDecisionEngine
from .real_options import RealOptionsManager


class EnhancedMultiLLM_Router:
    """
    Primary orchestrator for all AI operations.
    """

    def __init__(self, budget: float = 1.0):
        self.config_manager = ConfigurationManager()
        self.model_selector = HybridModelSelector()
        self.providers: Dict[str, LLMProvider] = self._init_providers()
        self.decision_engine = MLEnhancedDecisionEngine()
        self.real_options_manager = RealOptionsManager()
        self.budget = budget

    def _init_providers(self) -> Dict[str, LLMProvider]:
        providers = {}
        # This would be more dynamic in a real system, loading from config
        configs = {
            "openai": ModelConfig(name="gpt-4", api_provider="openai", model_id="gpt-4"),
            "anthropic": ModelConfig(name="claude-2", api_provider="anthropic", model_id="claude-2"),
            "gemini": ModelConfig(name="gemini-pro", api_provider="gemini", model_id="gemini-pro"),
            "huggingface": ModelConfig(name="huggingface", api_provider="huggingface", model_id="distilgpt2"),
            "ocr": ModelConfig(name="ocr", api_provider="ocr", model_id="microsoft/layoutlmv3-base"),
            "image_classification": ModelConfig(name="image_classification", api_provider="image_classification", model_id="google/vit-base-patch16-224"),
        }

        for name, config in configs.items():
            self.config_manager.add_model_config(config)
            if config.api_provider == "openai":
                providers[name] = OpenAIProvider()
            elif config.api_provider == "anthropic":
                providers[name] = AnthropicProvider()
            elif config.api_provider == "gemini":
                providers[name] = GeminiProvider()
            elif config.api_provider == "huggingface":
                providers[name] = HuggingFaceProvider()
            elif config.api_provider == "ocr":
                providers[name] = OCRProvider()
            elif config.api_provider == "image_classification":
                providers[name] = ImageClassificationProvider()
        return providers

    async def execute_task(self, user_prompt: str, api_keys: Optional[Dict[str, str]] = None) -> dict:
        """
        Executes a task by selecting the best model and handling fallbacks.
        """
        # 1. Prompt Analysis (simplified)
        task_category = self._detect_task(user_prompt)

        # 2. Model Selection
        selected_model_info = self.model_selector.select_best_model(user_prompt, task_category)
        model_name = selected_model_info["model_name"]
        provider_name = selected_model_info["provider"]
        provider = self.providers.get(provider_name)

        if not provider:
            return {"error": f"Provider '{provider_name}' not found."}

        # 3. Execution
        try:
            response = await provider.generate_response(user_prompt, model=model_name)
            return response
        except Exception as e:
            # 4. Fallback
            backup_option = self.real_options_manager.get_best_backup_option(model_name, self.budget)
            if backup_option:
                backup_provider_name = self.config_manager.get_model_config(backup_option.model_name).api_provider
                backup_provider = self.providers.get(backup_provider_name)
                if backup_provider:
                    try:
                        return await backup_provider.generate_response(user_prompt, model=backup_option.model_name)
                    except Exception as backup_e:
                        return {"error": f"Primary and backup models failed. Primary error: {e}, Backup error: {backup_e}"}
            return {"error": f"Model {model_name} failed and no backup option available. Error: {e}"}

    def _detect_task(self, prompt: str) -> str:
        """Detects the task category from the user prompt."""
        if "extract text from image" in prompt:
            return "ocr_text_extraction"
        if "code" in prompt or "function" in prompt:
            return "code_generation"
        return "general_qa"
