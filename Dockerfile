# Crypto Forecast Service Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install uv
RUN pip install uv

# Copy project files
COPY pyproject.toml .
COPY src/ src/

# Install dependencies
RUN uv sync --no-dev

# Create cache directory
RUN mkdir -p .cache

# Expose port
EXPOSE 8000

# Run the service
CMD ["uv", "run", "uvicorn", "crypto_forecast.main:app", "--host", "0.0.0.0", "--port", "8000"]
