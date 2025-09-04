import asyncio
import logging
import os
import time
from statistics import median
from typing import Callable

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_one_request(async_client: AsyncClient):
    responce = await async_client.post(
        "/generate_audio",
        json={"prompt": "morning vibe", "styles": "key", "model": "v4.2"},
    )

    assert responce.status_code == 200

    data: dict = responce.json()
    for key in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        assert data.get(key), f"Key {key} in responce data not found or empty"
    assert data.get(
        "vst_settings"
    ), "Key vst_settings in responce data not found or empty"


@pytest.mark.parametrize("n_requests", [5, 15, 25, 50, 100])
@pytest.mark.asyncio
async def test_multiple_requests(n_requests: int, caplog, async_client: AsyncClient):
    start = time.time()
    results = await asyncio.gather(
        *[
            async_client.post(
                "/generate_audio",
                json={"prompt": "morning vibe", "styles": "key", "model": "v4.2"},
            )
            for _ in range(n_requests)
        ]
    )
    end = time.time()
    data = [result.json() for result in results]

    assert all([result.status_code == 200 for result in results])

    if os.environ.get("DEBUG_MODE"):
        assert all([sample["debug"]["elapsed_time"] for sample in data])
        elapsed_time_data = {
            key: [sample["debug"]["elapsed_time"][key] for sample in data]
            for key in data[0]["debug"]["elapsed_time"].keys()
        }
        elapsed_time_string = " ".join(
            [
                f"{key}: {min(elapsed_time_data[key]):.2f}|{median(elapsed_time_data[key]):.2f}|{max(elapsed_time_data[key]):.2f}"
                for key in elapsed_time_data.keys()
            ]
        )
        with caplog.at_level(logging.INFO):
            logging.info(
                f"{n_requests} requests took {end - start:.2f} s. Stages time info (min|median|max): "
                + elapsed_time_string
            )


def count_time(function: Callable):
    async def wrapper(*args, **kwargs):
        start = time.time()
        result = await function(*args, **kwargs)
        end = time.time()
        return (result, end - start)

    return wrapper
