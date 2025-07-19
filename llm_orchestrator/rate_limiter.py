import time
from collections import defaultdict

class AdaptiveRateLimiter:
    """
    Dynamically adjusts rate limits based on API responses and performance.
    """

    def __init__(self):
        self.request_timestamps = defaultdict(list)
        self.response_times = defaultdict(list)
        self.failure_counts = defaultdict(int)

    async def wait_if_needed(self, model_name: str = "default", rate_limit_per_minute: int = 60) -> float:
        """Waits if the request rate exceeds the limit."""
        now = time.time()
        timestamps = self.request_timestamps[model_name]

        # Remove timestamps older than 60 seconds
        timestamps = [t for t in timestamps if now - t < 60]
        self.request_timestamps[model_name] = timestamps

        if len(timestamps) >= rate_limit_per_minute:
            wait_time = 60 - (now - timestamps[0])
            time.sleep(wait_time)
            return wait_time
        return 0.0

    def record_response(self, model_name: str, response_time: float, success: bool, tokens_used: int = 0):
        """Records the response time and success status for a model."""
        self.response_times[model_name].append(response_time)
        if not success:
            self.failure_counts[model_name] += 1
