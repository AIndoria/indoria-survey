FROM python:3.6.15-slim-buster@sha256:e10aa83604948c6d8d9f72a9a20193d84bb2dbe550b725eb5208387117fde065
ENV CUDA_VISIBLE_DEVICES="" \
    TF_CPP_MIN_LOG_LEVEL=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
WORKDIR /opt/deepstreaks
COPY requirements.lock /opt/deepstreaks/requirements.lock
RUN python -m pip install --no-cache-dir --disable-pip-version-check "pip==21.3.1" \
    && python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.lock
COPY runner.py adapter.py upstream_reference.py /opt/deepstreaks/
ENTRYPOINT ["python", "/opt/deepstreaks/runner.py"]
