import pytest
from dotenv import load_dotenv
from httpx import AsyncClient

from server import app


@pytest.fixture(scope="session", autouse=True)
async def async_client():
    load_dotenv()
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac
