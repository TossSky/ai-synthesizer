FROM nvcr.io/nvidia/tritonserver:22.12-py3

COPY ./models /models

RUN apt-get update
RUN pip install transformers==4.40.0 torch==2.0.1

ENV MUSICGEN_COUNT = 1
ENV HTTP_PORT=8000
ENV GRPC_PORT=8001
ENV METRICS_PORT=8002

CMD sed -i "s/count:.*/count: $MUSICGEN_COUNT/" /models/Musicgen/config.pbtxt ; tritonserver --model-repository=/models --http-port=$HTTP_PORT --grpc-port=$GRPC_PORT --metrics-port=$METRICS_PORT