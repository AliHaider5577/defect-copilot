# Industrial Defect Copilot: web app image (CPU only, works on Apple Silicon and x86)
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HOST=0.0.0.0 \
    PORT=7860 \
    TORCH_HOME=/app/models/torch

WORKDIR /app

# 1) dependencies first, so code changes don't reinstall PyTorch
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -e ".[app]"

# 2) the knowledge base (synthetic manuals + incident log). Data, models and results are mounted at run time.
COPY knowledge ./knowledge

# never bake API keys into the image: pass them with --env-file .env
EXPOSE 7860
CMD ["defect-copilot-app", "--root", "/app"]
