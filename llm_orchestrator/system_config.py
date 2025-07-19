class SystemConfig:
    """
    Centralized configuration management for the LLM Orchestrator.
    """

    def __init__(self):
        # Model defaults
        self.default_max_tokens = 2048
        self.default_temperature = 0.7
        self.default_cost_per_1k_tokens = 0.002  # Default to a reasonable value

        # API settings
        self.api_timeout_seconds = 120

        # Performance parameters
        self.adaptive_rate_limiting_enabled = True

        # Feature toggles
        self.use_hyde = True
