FROM python:3.11-slim

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies list and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and files
COPY . .

# Expose both Streamlit (8501) and FastAPI (8000) ports
EXPOSE 8501
EXPOSE 8000

# By default, run the FastAPI production backend.
# To run Streamlit instead, override the CMD with:
# ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
