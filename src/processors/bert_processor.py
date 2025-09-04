import numpy as np
from pytriton.client import AsyncioModelClient

from src.processors import AbstractProcessor


class BertProcessor(AbstractProcessor):
    def __init__(self, triton_address: str, triton_port: int, model_name: str) -> None:
        super().__init__()
        self._address = f"{triton_address}:{triton_port}"
        self._model_name = model_name

    async def process(self, text: str) -> np.ndarray:
        """
        Tokenizes and vectorizes the input text using a pre-trained BERT model.

        Args:
            input_text (str): The input text to tokenize and vectorize.

        Returns:
            numpy.ndarray: The vectorized representation of the input text.
        """
        triton_client = AsyncioModelClient(self._address, self._model_name, init_timeout_s=5)
        encoded_text = np.array([text.encode("utf-8")])
        encoded_text = np.expand_dims(encoded_text, axis=0)

        result_dict = await triton_client.infer_sample(encoded_text)
        await triton_client.close()

        result = result_dict["last_hidden_state"].squeeze().mean(0)
        normalized_result = result / np.linalg.norm(result, ord=2)
        return normalized_result
