from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, Any

@dataclass
class ModelConfig:
    name: str
    api_provider: str
    model_id: str
    max_tokens: int = 4096
    temperature: float = 0.7
    cost_per_1k_tokens: float = 0.0
    rate_limit_per_minute: int = 60
    timeout_seconds: int = 120

class ConfigurationManager:
    """Manages dynamic configuration of models."""

    def __init__(self, config_path: str = "config/model_configs.json"):
        self.config_path = Path(config_path)
        self.configs: Dict[str, ModelConfig] = self._load_configs()
        self.config_path.parent.mkdir(parents=True, exist_ok=True)


    def _load_configs(self) -> Dict[str, ModelConfig]:
        if not self.config_path.exists():
            return {}
        with open(self.config_path, "r") as f:
            data = json.load(f)
        return {name: ModelConfig(**cfg) for name, cfg in data.items()}

    def save_configs(self):
        with open(self.config_path, "w") as f:
            json.dump({name: cfg.__dict__ for name, cfg in self.configs.items()}, f, indent=4)

    def get_model_config(self, name: str) -> ModelConfig:
        return self.configs.get(name)

    def add_model_config(self, config: ModelConfig):
        self.configs[config.name] = config
        self.save_configs()
