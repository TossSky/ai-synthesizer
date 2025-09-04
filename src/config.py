import os

from dotenv import load_dotenv


load_dotenv()

OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY")
OPENAI_GET_TAGS_PROMPT: str = os.environ.get("OPENAI_GET_TAGS_PROMPT")
OPENAI_GET_VST_JSON_PROMPT: str = os.environ.get("OPENAI_GET_VST_JSON_PROMPT")
OPENAI_VST_EFFECTS_PATH: str = os.environ.get("OPENAI_VST_EFFECTS_PATH")

OPENAI_USE_PROXY: bool = os.environ.get("OPENAI_USE_PROXY").lower() == "true"
OPENAI_PROXY_ADDRESS: str = os.environ.get("OPENAI_PROXY_ADDRESS")

DEBUG_MODE: bool = os.environ.get("DEBUG_MODE").lower() == "true"

TRITON_ADDRESS: str = os.environ.get("TRITON_ADDRESS")
TRITON_PORT: str = os.environ.get("TRITON_PORT")

MUSICGEN_MODEL_NAME: str = os.environ.get("MUSICGEN_MODEL_NAME")
BERT_MODEL_NAME: str = os.environ.get("BERT_MODEL_NAME")

SYNONYMS_DATABASE_PATH: str = os.environ.get("SYNONYMS_DATABASE_PATH")
CONFIG_PATH: str = os.environ.get("CONFIG_PATH")