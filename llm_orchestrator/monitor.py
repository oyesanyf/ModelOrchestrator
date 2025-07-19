import time
from collections import defaultdict
from typing import Dict, Any

class PerformanceMonitor:
    """
    Monitors and records performance metrics for the LLM Orchestrator.
    """

    def __init__(self):
        self.model_load_times = defaultdict(list)
        self.response_latencies = defaultdict(list)
        self.success_rates = defaultdict(lambda: {"success": 0, "failure": 0})
        self.costs = defaultdict(float)
        self.cache_hits = defaultdict(int)
        self.cache_misses = defaultdict(int)

    def record_model_load_time(self, model_name: str, load_time: float):
        """Records the loading time for a model."""
        self.model_load_times[model_name].append(load_time)

    def record_response(self, model_name: str, latency: float, success: bool, cost: float):
        """Records the latency, success status, and cost of a model response."""
        self.response_latencies[model_name].append(latency)
        if success:
            self.success_rates[model_name]["success"] += 1
        else:
            self.success_rates[model_name]["failure"] += 1
        self.costs[model_name] += cost

    def record_cache_hit(self, model_name: str):
        """Records a cache hit for a model."""
        self.cache_hits[model_name] += 1

    def record_cache_miss(self, model_name: str):
        """Records a cache miss for a model."""
        self.cache_misses[model_name] += 1

    def get_performance_report(self) -> Dict[str, Any]:
        """Generates a comprehensive performance report."""
        report = {}
        all_models = set(self.model_load_times.keys()) | set(self.response_latencies.keys())

        for model in all_models:
            report[model] = {
                "avg_load_time": sum(self.model_load_times[model]) / len(self.model_load_times[model]) if self.model_load_times[model] else 0,
                "avg_latency": sum(self.response_latencies[model]) / len(self.response_latencies[model]) if self.response_latencies[model] else 0,
                "success_rate": self.success_rates[model]["success"] / (self.success_rates[model]["success"] + self.success_rates[model]["failure"]) if (self.success_rates[model]["success"] + self.success_rates[model]["failure"]) > 0 else 0,
                "total_cost": self.costs[model],
                "cache_hit_rate": self.cache_hits[model] / (self.cache_hits[model] + self.cache_misses[model]) if (self.cache_hits[model] + self.cache_misses[model]) > 0 else 0,
            }
        return report
