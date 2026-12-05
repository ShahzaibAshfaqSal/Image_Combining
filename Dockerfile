FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2 HOME=/home/user U2NET_HOME=/home/user/.u2net
RUN useradd -m -u 1000 user && chown user:user /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user:user . .
USER user
EXPOSE 7860
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "180", "--access-logfile", "-", "--access-logformat", "%(s)s %(L)s", "app:app"]
