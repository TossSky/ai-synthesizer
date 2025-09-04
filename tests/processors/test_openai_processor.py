import os

import pytest
from openai import AuthenticationError

from src.processors import OpenAIProcessor


@pytest.mark.asyncio
async def test_openai_processor_invalid_key():
    openai_processor = OpenAIProcessor(
        openai_key="invalid_key",
        system_prompt="test",
        proxy_address=os.environ.get("OPENAI_PROXY_ADDRESS") if os.environ.get("OPENAI_USE_PROXY") else None,
    )

    assert openai_processor

    with pytest.raises(AuthenticationError):
        await openai_processor.process("print hello world")


@pytest.mark.asyncio
async def test_openai_processor_process():
    openai_processor = OpenAIProcessor(
        openai_key=os.environ.get("OPENAI_API_KEY"),
        system_prompt="test",
        proxy_address=os.environ.get("OPENAI_PROXY_ADDRESS") if os.environ.get("OPENAI_USE_PROXY") else None,
    )

    assert openai_processor

    result = await openai_processor.process("print hello world")

    assert result.lower() == "hello world"
