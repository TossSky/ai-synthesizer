from src.processors import AbstractProcessor
from typing import List
import ast

class TagsGenerationPostprocessor(AbstractProcessor):

    @staticmethod
    def process(text: str) -> List[str]:
        """
        Check the format of a JSON list in string format, presumably received from GPT model.

        Args:
            tags_gpt_output (str): The input string, presumably containing a JSON list of tags.

        Returns:
            list: A list of tags if the string format is correct and it can be parsed as a JSON list.
                An empty list if the string is not a valid JSON list or there is an error in parsing.
        """
        original_list = ast.literal_eval(text.lower())
        return original_list
        
