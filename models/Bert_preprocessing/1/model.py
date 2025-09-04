import logging
from os.path import join
from typing import Dict

import triton_python_backend_utils as pb_utils
from transformers import BertTokenizer


class TritonPythonModel:
    def initialize(self, args: Dict[str, str]) -> None:
        self.model_path = join(args["model_repository"], args["model_version"], "checkpoints")
        self.model_instance_name = args["model_instance_name"]

        self.tokenizer = BertTokenizer.from_pretrained(self.model_path)

    def execute(self, requests):
        responses = []

        logging.info(
            f"{self.model_instance_name}: Got {len(requests)} {'request' if len(requests) == 1 else 'requests'}"
        )

        for request in requests:
            input_text_tensor = pb_utils.get_input_tensor_by_name(request, "text")
            input_texts_unicode_codes = input_text_tensor.as_numpy()

            texts = [text[0].decode() for text in input_texts_unicode_codes]
            tokens = self.tokenizer(texts, padding="longest", return_tensors="pt")

            tokens = {k: v.numpy() for k, v in tokens.items()}

            input_ids = tokens["input_ids"]
            attention_mask = tokens["attention_mask"]
            token_type_ids = tokens["token_type_ids"]

            response = pb_utils.InferenceResponse(
                output_tensors=[
                    pb_utils.Tensor("input_ids", input_ids),
                    pb_utils.Tensor("attention_mask", attention_mask),
                    pb_utils.Tensor("token_type_ids", token_type_ids),
                ]
            )
            responses.append(response)

        logging.info(
            f"{self.model_instance_name}: Processed {len(requests)} {'request' if len(requests) == 1 else 'requests'}"
        )

        return responses
