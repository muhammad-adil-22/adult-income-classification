FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y nginx \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir streamlit uvicorn fastapi

COPY . .

COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 10000

CMD ["sh", "-c", "uvicorn api:app --host 127.0.0.1 --port 8000 & streamlit run app.py --server.address 127.0.0.1 --server.port 8501 & nginx -g 'daemon off;'"]
