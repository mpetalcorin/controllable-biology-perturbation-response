FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY controllable/ ./controllable/
COPY results/synthetic_ensemble.pt ./results/synthetic_ensemble.pt
EXPOSE 8000
CMD ["uvicorn","controllable.service:app","--host","0.0.0.0","--port","8000"]
