#!/bin/bash
# Runs inside the SageMaker container, from the folder the launcher packed.
set -euo pipefail
export ROSAI_JOB_STARTED=$(date +%s)
cd "$(dirname "$0")"
# A separate environment, so the AWS image's own torch and CUDA cannot clash with the pins.
python -m venv /tmp/env
/tmp/env/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
export HF_HOME=/tmp/hf PYTHONPATH="$PWD" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /tmp/env/bin/python -m rosai.sagemaker_job
