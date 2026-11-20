FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && useradd --create-home runner
USER runner
WORKDIR /home/runner

# `docker run loadcast fetch` downloads checksum-verified data into the mounted ./data volume
ENTRYPOINT ["loadcast"]
CMD ["--help"]
