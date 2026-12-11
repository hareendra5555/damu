# Damu service image. Runs as non-root uid 1000 (required by Hugging Face Spaces, good practice elsewhere).
#   docker build -t damu .
#   docker run -p 7860:7860 -e DAMU_API_KEYS=change-me damu

ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# EXTRAS=live,service,local adds the free on-device lung-lesion network (torch; image grows by several GB and
# each job then needs about 6 GB RAM on CPU):  docker build --build-arg EXTRAS=live,service,local -t damu .
ARG EXTRAS=live,service
WORKDIR /src
COPY pyproject.toml README.md ./
COPY damu ./damu
# Optional build secret "pipca": extra CA bundle for builds behind a TLS-intercepting proxy.
RUN --mount=type=secret,id=pipca,required=false \
    if [ -s /run/secrets/pipca ]; then export PIP_CERT=/run/secrets/pipca; fi; \
    pip wheel --wheel-dir /wheels ".[${EXTRAS}]"

FROM ${PYTHON_IMAGE}
ARG EXTRAS=live,service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-index --find-links=/wheels "damu[${EXTRAS}]" \
    && useradd --create-home --uid 1000 damu \
    && mkdir -p /data && chown damu:damu /data
USER damu
WORKDIR /home/damu
ENV PORT=7860 \
    DAMU_DATA_DIR=/data \
    DAMU_LOG_JSON=true \
    MPLCONFIGDIR=/tmp/mpl
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT','7860'), timeout=4)"
CMD ["sh", "-c", "exec damu serve --host 0.0.0.0 --port ${PORT}"]
