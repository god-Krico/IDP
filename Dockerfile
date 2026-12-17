# Container for the dashboard — used by the Hugging Face Space
# (and runnable anywhere Docker is: `docker build -t idp . && docker run -p 7860:7860 -e HF_REPO=... -e HF_TOKEN=... idp`)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as uid 1000; give it a writable home
# for model weights, EasyOCR/Ultralytics caches and run outputs.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# CPU-only PyTorch first, so ultralytics/easyocr don't pull the multi-GB CUDA build
RUN pip install --no-cache-dir --user torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

EXPOSE 7860
CMD ["streamlit", "run", "dashboard.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableCORS=false", \
     "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
