from src.processors import AbstractProcessor
from scipy.spatial.distance import cosine
import numpy as np
from typing import List

class CosineSimularitySynonymsProcessor(AbstractProcessor):
    def __init__(self, numpy_database_path: str):
        super().__init__()
        self._database = np.load(numpy_database_path, allow_pickle=True).item()
        
    def process(self, vector: np.ndarray, ntop: int = 1) -> List[str]:
        tags_distances = {tag: cosine(vector, self._database[tag]) for tag in self._database}
        sorted_tags = sorted(tags_distances.keys(), key=lambda key: tags_distances[key])
        return sorted_tags[:ntop]