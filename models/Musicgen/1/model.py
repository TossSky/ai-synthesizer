from typing import Dict
from os.path import join

import torch
import numpy as np
from transformers import MusicgenForConditionalGeneration, MusicgenProcessor
import logging

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args: Dict[str, str]) -> None:
        self.device = torch.device(f"cuda:{args['model_instance_device_id']}")
        self.model_path = join(args["model_repository"], args["model_version"], "checkpoints")
        self.model_instance_name = args["model_instance_name"]
        
        self.model = MusicgenForConditionalGeneration.from_pretrained(
            self.model_path, torchscript=True, return_dict=False
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        self.processor = MusicgenProcessor.from_pretrained(self.model_path)

    def execute(self, requests):
        responses = []
        
        logging.info(f"{self.model_instance_name}: Got {len(requests)} {'request' if len(requests) == 1 else 'requests'}")

        for request in requests:
            input_text_tensor = pb_utils.get_input_tensor_by_name(request, "prompt")
            input_texts_unicode_codes = input_text_tensor.as_numpy()

            texts = [text[0].decode() for text in input_texts_unicode_codes]
            input_data = self.processor(text=texts, padding=True, return_tensors="pt").to(self.device)
            
            duration = pb_utils.get_input_tensor_by_name(request, "duration").as_numpy()
            duration = np.squeeze(duration)

            # To generate accurate 3 seconds with 32kHz Sample rate and duration == 3s
            max_new_tokens = self.model.config.audio_encoder.frame_rate * duration + 3

            out_numpy = (
                self.model.generate(
                    **input_data,
                    max_new_tokens=max_new_tokens,
                )
                .cpu()
                .detach()
                .numpy()
            )
            out_pb = pb_utils.Tensor("output", out_numpy)

            responses.append(pb_utils.InferenceResponse(output_tensors=[out_pb]))
        
        logging.info(f"{self.model_instance_name}: Processed {len(requests)} {'request' if len(requests) == 1 else 'requests'}")    
        
        return responses
