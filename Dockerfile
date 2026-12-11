FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[all]" && useradd --create-home bbr && mkdir -p /data && chown bbr /data
USER bbr
ENV BBR_DATA_DIR=/data HOST=0.0.0.0 PORT=8000
EXPOSE 8000
CMD ["bbr-mcp", "serve"]
