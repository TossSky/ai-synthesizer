FROM python:3.11

COPY src /app/src
COPY requirements.txt /app/requirements.txt
COPY server.py /app/server.py
COPY .env /app/.env
COPY configs /app/configs
COPY data /app/data

WORKDIR /app

RUN apt-get update
RUN pip install -r requirements.txt

# Container takes environment variables from .env file. You can override them by -e flag in docker run command.

ENV HOST=0.0.0.0
ENV PORT=6007

CMD uvicorn server:app --host $HOST --port $PORT