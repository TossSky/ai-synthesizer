from .processor import AbstractProcessor
from .openai_processor import OpenAIProcessor
from .tags_generation_postprocessor import TagsGenerationPostprocessor
from .bert_processor import BertProcessor
from .musicgen_processor import MusicgenProcessor
from .synonyms_processing import CosineSimularitySynonymsProcessor

__all__ = [
    "AbstractProcessor", 
    "OpenAIProcessor", 
    "TagsGenerationPostprocessor",
    "BertProcessor",
    "MusicgenProcessor",
    "CosineSimularitySynonymsProcessor"
]
