import asyncio
import logging

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.config import (
    BERT_MODEL_NAME,
    CONFIG_PATH,
    DEBUG_MODE,
    MUSICGEN_MODEL_NAME,
    OPENAI_API_KEY,
    OPENAI_GET_TAGS_PROMPT,
    OPENAI_GET_VST_JSON_PROMPT,
    OPENAI_PROXY_ADDRESS,
    OPENAI_USE_PROXY,
    OPENAI_VST_EFFECTS_PATH,
    SYNONYMS_DATABASE_PATH,
    TRITON_ADDRESS,
    TRITON_PORT,
)
from src.processors import (
    BertProcessor,
    CosineSimularitySynonymsProcessor,
    MusicgenProcessor,
    OpenAIProcessor,
    TagsGenerationPostprocessor,
)
from src.utils import Config, check_the_dictionary_form, elapsed_time, encode_audio_bytes, get_piano_roll

logging.info("Loading of all models and parameters in the beginning...")
    
args = Config.from_file(CONFIG_PATH)

tags_processor = OpenAIProcessor(
    openai_key=OPENAI_API_KEY,
    system_prompt=OPENAI_GET_TAGS_PROMPT,
    proxy_address=OPENAI_PROXY_ADDRESS if OPENAI_USE_PROXY else None
)

vst_system_prompt = OPENAI_GET_VST_JSON_PROMPT + open(OPENAI_VST_EFFECTS_PATH, "r").read()
vst_processor = OpenAIProcessor(
    openai_key=OPENAI_API_KEY,
    system_prompt=vst_system_prompt,
    proxy_address=OPENAI_PROXY_ADDRESS if OPENAI_USE_PROXY else None
)
    
bert_processor = BertProcessor(TRITON_ADDRESS, TRITON_PORT, BERT_MODEL_NAME)
musicgen_processor = MusicgenProcessor(TRITON_ADDRESS, TRITON_PORT, MUSICGEN_MODEL_NAME)
synonyms_processor = CosineSimularitySynonymsProcessor(SYNONYMS_DATABASE_PATH)

logging.info("All models were successfully loaded.")
app = FastAPI(
    title="AI Synthesizer server",
    description="""The server generates a unique sound based on a user prompt and tags and returns sound in different octaves with recommended VST settings.""",
)

async def vectorize_tags(tags_list):
    return await asyncio.gather(*[bert_processor.process(tag) for tag in tags_list])


@app.post("/generate_audio")
async def generate_audio(request: Request):
    """
    Handles a POST request to generate audio based on input data.

    Args:
        prompt (str): The input text for generating audio.
        styles (str): The string containing styles for generating audio. Example: "R&B, pop, jazz, rock".

    Returns:
        JSONResponse: A response containing the generated audio and VST settings.

    Raises:
        HTTPException: If an error occurs during generation.
    """
    try:
        data = await request.json()
        prompt = data.get("prompt")
        styles = data.get("styles")

        logging.info("VST settings generation started.")
        vst_settings, vst_elapsed_time = await elapsed_time(vst_processor.process)(prompt)
        logging.info("VST settings generation finished.")
        
        logging.info("Musicgen tags generation started.")
        tags_string, generate_tags_elapsed_time = await elapsed_time(tags_processor.process)(prompt)
        tags_list = TagsGenerationPostprocessor.process(tags_string)
        logging.info("Musicgen tags generation finished.")
        
        logging.info("Musicgen tags vectorization and comparison started.")
        vectors, bert_vectorization_elapsed_time = await elapsed_time(vectorize_tags)(tags_list)
        synonyms = [synonyms_processor.process(vector) for vector in vectors]
        logging.info("Musicgen tags vectorization and comparison finished.")
        
        logging.info("Applying styles tags to the generated tags.")
        result_tags = set()
        for synonyms_list in synonyms:
            result_tags.update(synonyms_list)
        musicgen_tags = ", ".join(result_tags)
        musicgen_tags += " " + styles
        
        logging.info("Audio generation started.")
        audio, musicgen_elapsed_time = await elapsed_time(musicgen_processor.process)(musicgen_tags)
        audio_bytes_dict = get_piano_roll(args, torch.tensor(audio))
        audio_data = encode_audio_bytes(audio_bytes_dict)
        logging.info("Audio generation finished.")

        audio_data["vst_settings"] = check_the_dictionary_form(vst_settings)

        if DEBUG_MODE:
            audio_data["debug"] = {
                "elapsed_time": {
                    "audio_generation": musicgen_elapsed_time,
                    "bert_vectorization": bert_vectorization_elapsed_time,
                    "tags_generation": generate_tags_elapsed_time,
                    "vts": vst_elapsed_time,
                }
            }

        return JSONResponse(content=audio_data)  

    except Exception as e:
        logging.error(f"Error: {type(e).__name__} - {e}")
        raise HTTPException(status_code=500, detail=f"Error: {type(e).__name__} - {e}")
