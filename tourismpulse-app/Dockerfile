# Image unique : sert l'interface Streamlit (par défaut) ou l'API FastAPI (voir docker-compose.yml)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY client ./client
COPY models ./models
COPY data ./data
COPY assets ./assets
COPY .streamlit ./.streamlit

# Utilisateur non privilégié
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
# Interface (7860 = port attendu par Hugging Face Spaces). Pour l'API : voir docker-compose.yml
CMD ["sh", "-c", "streamlit run client/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0"]
