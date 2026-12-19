# SPDX-License-Identifier: Apache-2.0
# CPU-only image for the reference exporters (ref/oracle, ref/nano). Public base image, pinned
# Python packages from ref/requirements.txt; no GPU runtime.
#
#   docker build -t crocinfer-ref:cpu ref/
FROM python:3.14-slim

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt
ENV PATH=/opt/venv/bin:$PATH
