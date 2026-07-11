# Lambda serving image. Build from repo root after `python -m fraud.pull_model`:
#   docker build -f infra/Dockerfile -t fraud-serve .
FROM public.ecr.aws/lambda/python:3.12

COPY infra/requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/fraud ${LAMBDA_TASK_ROOT}/fraud
COPY models ${LAMBDA_TASK_ROOT}/models

CMD ["fraud.serve.handler"]
