FROM python:3.11-slim

RUN pip install --no-cache-dir chromadb==0.4.22

EXPOSE 8001

CMD ["chroma", "run", "--path", "/data/chroma_db", "--host", "0.0.0.0", "--port", "8001"]
