from typing import Callable

from httpx import AsyncClient, HTTPTransport
from openai import AsyncOpenAI, AuthenticationError, PermissionDeniedError

from src.processors import AbstractProcessor


class OpenAIProcessor(AbstractProcessor):
    _is_using_proxy = False
    _model = "gpt-3.5-turbo"

    def __init__(
        self, openai_key: str, system_prompt: str, proxy_address: str = None, temperature=0, max_tokens=1024
    ) -> None:
        """
        Initializes a new instance of the OpenAIProcessor class with the specified parameters.

        Args:
            openai_key (str): The OpenAI API key.
            system_prompt (str): The system prompt to be used in the OpenAI API request.
            temperature (int, optional): The temperature value for the OpenAI API request. Defaults to 0.
            max_tokens (int, optional): The maximum number of tokens for the OpenAI API request. Defaults to 1024.
        """
        super().__init__()

        self.__OPENAI_KEY = openai_key

        self._proxy_address = proxy_address
        
        if self._proxy_address:
            self._is_using_proxy = True
            
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._max_tokens = max_tokens

    def _openai_error_handler(func: Callable) -> Callable:
        async def wrapper(self, *args, **kwargs):
            try:
                return await func(self, *args, **kwargs)

            except PermissionDeniedError as error:
                if self._is_using_proxy:
                    error_message = "Permission denied. Check your proxy address."
                else:
                    error_message = "Permission denied. Try to use proxy by OpenAIProcessor.set_proxy()."
                error_message += "\n" + "Detailed error: " + error.response.json()["error"]["message"]
                raise PermissionDeniedError(error_message, response=error.response, body=error.body)

            except AuthenticationError as error:
                raise AuthenticationError(
                    "Authentication error. Ensure that your OpenAI API key is valid.\n"
                    + "Detailed error: "
                    + error.response.json()["error"]["message"],
                    response=error.response,
                    body=None
                )

        return wrapper

    @_openai_error_handler
    async def process(self, prompt: str) -> str:
        """
        Asynchronously processes a given prompt using the OpenAI API.

        Args:
            prompt (str): The input prompt to be processed.

        Returns:
            str: The generated response from the OpenAI API.
        """
        http_client = AsyncClient(proxies=self._proxy_address, transport=HTTPTransport(local_address="0.0.0.0")) if self._is_using_proxy else None

        client = AsyncOpenAI(
            api_key=self.__OPENAI_KEY,
            http_client=http_client,
        )

        messages = [{"role": "system", "content": self._system_prompt}, {"role": "user", "content": prompt}]
        response = await client.chat.completions.create(
            model=self._model, messages=messages, temperature=self._temperature, max_tokens=self._max_tokens, timeout=20
        )
        return response.choices[0].message.content

    @property
    def temperature(self) -> int:
        return self._temperature

    @temperature.setter
    def temperature(self, temperature: int) -> None:
        self._temperature = temperature

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @max_tokens.setter
    def max_tokens(self, max_tokens: int) -> None:
        self._max_tokens = max_tokens

    @property
    def is_using_proxy(self) -> bool:
        return self._is_using_proxy
