FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY schemas ./schemas
RUN pip install --no-cache-dir .
# Large model binaries live in approved artifact storage; mount/sync them to /app/artifacts.
ENV KHARCHIFY_ML_CONFIG=/app/configs/default.yaml \
    KHARCHIFY_ML_ARTIFACT_DIR=/app/artifacts \
    KHARCHIFY_ML_DATA_DIR=/app/data
EXPOSE 8080
RUN useradd -m app && mkdir -p /app/data /app/artifacts && chown -R app /app
USER app
CMD ["uvicorn", "src.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
