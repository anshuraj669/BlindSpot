# BlindSpot in a container: no API key needed for the offline demo, tests or mutation test.
#
#   docker build -t blindspot .
#   docker run --rm -v "$PWD/runs:/app/runs" blindspot                     # offline demo -> runs/demo/report/index.html
#   docker run --rm blindspot pytest -q                                    # full test suite
#   docker run --rm blindspot blindspot mutate -n 20                       # mutation test of the verifiers
#   docker run --rm -p 8000:8000 -v "$PWD/runs:/app/runs" blindspot blindspot ui --host 0.0.0.0   # browser UI
#   docker run --rm --env-file .env -v "$PWD/runs:/app/runs" blindspot blindspot eval runs/demo --model gemini
#   Ollama on the host: add  --add-host=host.docker.internal:host-gateway -e OLLAMA_HOST=http://host.docker.internal:11434
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY blindspot ./blindspot
RUN pip install ".[dev]"

COPY tests ./tests
COPY samples ./samples

EXPOSE 8000
CMD ["blindspot", "demo", "--out", "runs/demo", "-n", "28"]
