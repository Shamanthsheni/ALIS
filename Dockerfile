FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY alis/ ./alis/
COPY api/ ./api/
COPY web/ ./web/
COPY models/ ./models/
COPY data/corpus/ ./data/corpus/
EXPOSE 8000
CMD ["python","-m","uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]
