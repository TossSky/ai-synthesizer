# AI synthesizer

This service allows you to generate a unique sound for writing your music. The service will return you 6 different octaves of the generated audio so you can choose the octave that suits you.

## Starting the service

Set these variables in `.env` file.
```
OPENAI_API_KEY=[YOUR OPENAI KEY]

# If you need proxy for OpenAI services.
OPENAI_USE_PROXY=True
OPENAI_PROXY_ADDRESS=[YOUR PROXY ADDRESS]
```

1. Configure `.env` if needed. 
2. Download checkpoints as shown in **Checkpoints** topic. 
3. Configurate Triton Inference Server using instructions in **Triton Inference Server configuration**. 
4. Build the Triton Docker image and the FastAPI docker image using Dockerfiles in `docker` folder.
```bash
docker build --tag aisynth_triton_server -f ./docker/triton/Dockerfile .
docker build --tag aisynth_fastapi_server -f ./docker/server/Dockerfile .
```
5. Run these images.
```bash
docker run --gpus=all --shm-size=1g --name AISynth_Triton_Server \
-e HTTP_PORT=8000 -p 8880:8000 \
-e GRPC_PORT=8001 -p 8881:8001 \
-e METRICS_PORT=8002 -p 8882:8002 \
-e MUSICGEN_COUNT=2 \
aisynth_triton_server

docker run --name AISynth_Fastapi_Server \
-e OPENAI_API_KEY=[YOUR OPENAI KEY] \
-e OPENAI_USE_PROXY=True \
-e OPENAI_PROXY_ADDRESS=[YOUR PROXY ADDRESS] \
-e TRITON_PORT=8880 \
-e PORT=8000 -p 8890:8000 \
aisynth_fastapi_server
```

You can manage the number of instance of musicgen model on each available GPU by setting the `MUSICGEN_COUNT` environment variable. 

Enshure that **OPENAI_API_KEY** was specified in .env before docker build or in -e in docker run command. -e overrides the .env variables by default. 

### Note on Proxy Usage

The proxy is required only when running the service from a location in Russia, where GPT is blocked. By setting `OPENAI_USE_PROXY` to `True`, the service will route requests through the specified in `OPENAI_PROXY_ADDRESS` proxy to bypass the restrictions.

## Checkpoints

You must upload all the necessary checkpoints to the checkpoints folder and check the config with paths.
A folder with MusicGen and T5 tokenizer and a folder with the Bert language model are expected.

The checkpoints folder with all the necessary files can be downloaded [here](https://drive.google.com/drive/folders/1-m24-w-nW6Jtrmx2LGQKluUTyLPsKo6k?usp=drive_link): 

## Triton Inference Server configuration

### Musicgen

Prepare data for Triton server:
- Download the checkpoints as mentioned upper
- Choice what model you are going to use and put corresponding folder to `/models/Musicgen/VERSION/checkpoints` directory.

You should get simular folder structure:
```
models
└── Musicgen
    ├── 1
    │   ├── checkpoints
    │   │   ├── ...
    │   │   └── some_config.json
    │   └── model.py
    └── config.pbtxt
```

To manage available GPUs and amount of model instances on them - specify the `MUSICGEN_COUNT` environment variable with `-e` frag when running the container.

### Bert

To get the [Bert](https://huggingface.co/google-bert/bert-large-uncased) ONNX model run this comand using `optimum-cli`:

```bash
optimum-cli export onnx --model google-bert/bert-large-uncased --task feature-extraction ./bert_onnx
```

Then copy the .onnx file to `models/Bert` folder and others files to `models/Bert_preprocessing`. 

```bash
mkdir -p models/Bert/1; mv bert_onnx/model.onnx models/Bert/1/model.onnx
mkdir -p models/Bert_preprocessing/1/checkpoints; mv bert_onnx/* models/Bert_preprocessing/1/checkpoints
rm -rf bert_onnx
```

You should get this folder structure:
```
models
├── Bert
│   ├── 1 
│   │   └── model.onnx
│   └── config.pbtxt
├── Bert_preprocessing
│   ├── 1
│   │   ├── checkpoints
│   │   │   ├── config.json
│   │   │   ├── special_tokens_map.json
│   │   │   ├── tokenizer_config.json
│   │   │   ├── tokenizer.json
│   │   │   └── vocab.txt
│   │   └── model.py
│   └── config.pbtxt
└── ensamble_Bert
    ├── 1
    └── config.pbtxt
```

**ENSHURE** that you have the empty `ensample_Bert/1` folder.

### Building and running

From the root path run:
```bash
docker build --tag aisynth_triton_server -f ./docker/triton/Dockerfile .
docker run --gpus=all --name AISynth_Triton_Server \
-e HTTP_PORT=8000 -p 8880:8000 \
-e GRPC_PORT=8001 -p 8881:8001 \
-e METRICS_PORT=8002 -p 8882:8002 \
-e MUSICGEN_COUNT=2 \
aisynth_triton_server
```

## Testing
To test the service you should have [PyTest](https://docs.pytest.org/en/8.2.x/getting-started.html) and [PyTest-asyncio](https://pypi.org/project/pytest-asyncio/) installed.

To test the application run:
```bash
pytest -v
```

If you need to chech specific logs, run PyTest + Grep. For example:
```bash
pytest -vs | grep "requests took"
```

## Technical Workflow and Architecture

### Workflow Overview
The AI Synthesizer service operates in a highly parallelized and efficient manner to generate unique sounds based on a user prompt and optional tags. The workflow involves two main parallel processes:

1. **Process A: Audio Generation**
2. **Process B: VST Settings Generation**

### Process A: Audio Generation
1. **Client Request**: The client sends a text prompt (description) and optional tags to the FastAPI server.
2. **Tag Generation with GPT-3**: The server uses a GPT-3 model to generate relevant musical tags based on the client's description.
3. **Synonym Embeddings with BERT**: These tags are then converted into embeddings using a BERT language model to find the most similar tags from a pre-existing database.
4. **Tag Combination**: The generated tags and the client-provided tags are combined.
5. **MusicGen Model**: The combined tags are fed into the MusicGen model, which generates an audio output.
6. **Octave Shifting**: The generated audio is shifted across six different octaves.

### Process B: VST Settings Generation
1. **VST Settings Request**: Simultaneously with Process A, the server sends a request to a GPT-3 model to generate VST (Virtual Studio Technology) settings based on the client's description.

### Final Integration
1. **Waiting for Completion**: The server waits for both Process A and Process B to complete.
2. **Response to Client**: The server sends the generated audio (in six different octaves) and the VST settings back to the client.

### Technical Implementation

- **FastAPI**: Used as the web framework to handle client requests and responses.
- **GPT-3 Model**: Utilized for generating musical tags and VST settings from the client's description.
- **BERT Language Model**: Used for converting tags into embeddings and finding similar tags in the database.
- **MusicGen Model**: Responsible for generating the initial audio based on the tags.
- **aiohttp & asyncio**: Used for handling asynchronous operations and making non-blocking calls to the models.
- **Custom Scripts**: Various Python scripts and utilities for loading configurations, managing models, and processing the data flow.

### Workflow diagram
  
<p align="center">
  <img src="./images/scheme.png" alt="Diagram" width="600">
</p>
