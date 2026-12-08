FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/home/app/.cache/huggingface
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends antiword libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install -r requirements.txt
COPY --chown=app:app . .
RUN mkdir -p /app/runtime && chown app:app /app/runtime
USER app
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1 DOCUMIND_MODE=paid
EXPOSE 8501
HEALTHCHECK --start-period=45s --interval=30s CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8501/_stcore/health', timeout=5)"
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501"]
