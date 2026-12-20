# S Logo Remover backend — works on any Docker free host
# (Render / Railway / Fly / Koyeb style). Frontend is served at /
# from public/, API on the same port.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY gate.py .
COPY public ./public

# Hosts inject PORT; default 8000 for local docker run.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "python app.py"]
