import numpy as np
from pytriton.client import AsyncioModelClient

from src.processors import AbstractProcessor


class MusicgenProcessor(AbstractProcessor):
    def __init__(self, triton_address: str, triton_port: int, model_name: str) -> None:
        super().__init__()
        self._address = f"{triton_address}:{triton_port}"
        self._model_name = model_name
        
    async def process(self, text: str) -> np.ndarray:
        """
        Generates music using the model in Triton Inference Server.

        Parameters:
        - prompt (str): The input prompt for music generation.

        Returns:
        - output (np.ndarray): The generated music in numpy ndarray format. Shape is (2, 96000).
        """
        triton_client = AsyncioModelClient(self._address, self._model_name, init_timeout_s=600, inference_timeout_s=600)
        encoded_text = np.array([text.encode("utf-8")])

        duration = np.array([3])

        result_dict = await triton_client.infer_sample(encoded_text, duration)
        await triton_client.close()
        
        return result_dict["output"]
