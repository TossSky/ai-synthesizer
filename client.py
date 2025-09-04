# -*- coding: utf-8 -*-
import os
import requests
import time
import base64
import json

HOST = "127.0.0.1"
PORT = "6007"
ENDPOINT = "generate_audio"

prompt = "morning vibe"
styles = "key" 
url = f"http://{HOST}:{PORT}/{ENDPOINT}" 


def save_audio(audio_label, audio_bytes, output_directory = "./audio_files", audio_format = 'wav'):
    """
    Saves audio data to a file.

    Parameters:
    - audio_label (str): The label (musical note) used in the filename.
    - audio_bytes (bytes): The byte representation of audio data.
    - output_directory (str): The path to the directory where the audio file will be saved (default is "./audio_files").
    - audio_format (str): The audio file format (default is 'wav').

    Returns:
    None.

    Actions:
    - Saves the audio data to a file with a name formed based on the label, format, and directory.
    - Prints a message indicating the successful saving of the audio file.
    """
    os.makedirs(output_directory, exist_ok=True)
    filename = os.path.join(output_directory, f"{audio_label}.{audio_format}")
    with open(filename, "wb") as audio_file:
        audio_file.write(audio_bytes)
    print(f"Аудиофайл {filename} сохранен успешно.")


def process_data_for_json_form(response):
    """
    Process audio data received in JSON format from an HTTP response.

    Parameters:
    - response: An HTTP response containing audio data in JSON format.

    Returns:
    None.

    Actions:
    - Parses the JSON data from the provided HTTP response.
    - Iterates over the audio labels and byte representations in the JSON data.
    - Decodes Base64-encoded audio bytes.
    - Saves each audio file with the corresponding label using the save_audio function.
    """
    try:
        audio_data = json.loads(response.json())
    except TypeError:
        audio_data = response.json()
    for audio_label, audio_bytes in audio_data.items():
        if audio_label not in ['vst_settings', "vstSettings"]:
            audio_bytes = base64.b64decode(audio_bytes)
            save_audio(audio_label, audio_bytes)
            print(audio_label, audio_bytes[:40])
        else:
            print(audio_label, audio_bytes)

start = time.time()
model_version = "v4.2" # it works only if test_several_models: true
response = requests.post(url, json={"prompt": prompt, "styles": styles, "model": model_version})
print("Total waiting time on the client: ", time.time() - start)

if response.status_code == 200:
    process_data_for_json_form(response)
else:
    print(f"An error occurred while executing the request. Status code: {response.status_code}")


