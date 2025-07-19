import pytest
from llm_orchestrator.router import EnhancedMultiLLM_Router

@pytest.mark.asyncio
async def test_execute_task():
    router = EnhancedMultiLLM_Router()
    prompt = "What is the capital of France?"
    result = await router.execute_task(prompt)
    assert "error" not in result
    assert "response" in result
    assert isinstance(result["response"], str)
