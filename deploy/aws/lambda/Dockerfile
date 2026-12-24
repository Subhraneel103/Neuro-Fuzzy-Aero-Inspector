# aws/lambda/Dockerfile
# Lambda container image: CNN (ONNX) + scikit-fuzzy + OpenCV
# Base: AWS Lambda Python 3.11 container image

FROM public.ecr.aws/lambda/python:3.11

# Install system dependencies for OpenCV
RUN dnf install -y \
    mesa-libGL \
    libgthread-2.0 \
    && dnf clean all

# Copy and install Python dependencies
COPY aws/lambda/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy project source
COPY ml/fuzzy/ ${LAMBDA_TASK_ROOT}/fuzzy/
COPY ml/pipeline/ ${LAMBDA_TASK_ROOT}/pipeline/
COPY aws/lambda/handler.py ${LAMBDA_TASK_ROOT}/handler.py

# Lambda handler entrypoint
CMD ["handler.handler"]

