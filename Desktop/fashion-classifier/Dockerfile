FROM python:3.12-slim
WORKDIR /app
# CPU-only PyTorch keeps the image much smaller
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model.py api.py ui.py ./
COPY models ./models
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
