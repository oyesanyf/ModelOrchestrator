import asyncio
import argparse
from llm_orchestrator.router import EnhancedMultiLLM_Router
from llm_orchestrator.file_processor import analyze_file_with_ai_models
from pathlib import Path

async def main():
    parser = argparse.ArgumentParser(description="LLM Orchestrator")
    parser.add_argument("prompt", type=str, help="The user prompt")
    parser.add_argument("--file", type=str, help="Path to a file to analyze")
    parser.add_argument("--use-hyde", action="store_true", help="Use HyDE for enhanced query understanding")

    args = parser.parse_args()

    router = EnhancedMultiLLM_Router()

    if args.file:
        file_path = Path(args.file)
        # Simplified file analysis for the main script
        # In a real system, we'd have more sophisticated file type detection
        file_type_info = {"type": file_path.suffix}
        multimodal_analysis = {} # This would be populated by a file analysis module

        result = await analyze_file_with_ai_models(
            file_path=file_path,
            file_type_info=file_type_info,
            multimodal_analysis=multimodal_analysis,
            user_question=args.prompt,
            router=router
        )
    else:
        result = await router.execute_task(args.prompt)

    print(result)

if __name__ == "__main__":
    asyncio.run(main())
