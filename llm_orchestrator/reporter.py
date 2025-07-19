import json
from pathlib import Path
from typing import Dict, Any

class ReportGenerator:
    """
    Generates execution reports for the LLM Orchestrator.
    """

    def __init__(self, report_dir: str = "reports"):
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def generate_execution_report(self, execution_result: dict, user_prompt: str) -> Path:
        """
        Generates a JSON report summarizing the execution of a task.
        """
        report_data = {
            "user_prompt": user_prompt,
            "execution_result": execution_result,
            # In a real system, we'd include more metadata like timestamps, etc.
        }

        # Generate a unique filename for the report
        report_path = self.report_dir / f"report_{hash(user_prompt)}.json"

        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=4)

        return report_path
