FROM python:3.8.18-slim-bullseye@sha256:18b8bae1ea34d6c9cef6f29833c9d0913cea3d5c6d98a1bd2db2037348473450
ENV CUDA_VISIBLE_DEVICES="" \
    TF_CPP_MIN_LOG_LEVEL=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
WORKDIR /opt/braai
COPY requirements.lock /opt/braai/requirements.lock
RUN python -m pip install --no-cache-dir --disable-pip-version-check "pip==23.1.2" \
    && python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.lock
COPY runner.py adapter.py upstream_reference.py /opt/braai/
ENTRYPOINT ["python", "/opt/braai/runner.py"]
