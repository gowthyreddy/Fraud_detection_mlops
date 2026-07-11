#!/usr/bin/env bash
# Pull latest registry model, build the Lambda image, push to ECR, update the function.
# One-time setup (create the function + public URL) is printed at the bottom.
set -euo pipefail

REGION=${AWS_REGION:-us-east-1}
REPO=fraud-serve
FUNC=fraud-serve
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
IMG=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:latest

python -m fraud.pull_model

aws ecr describe-repositories --repository-names $REPO --region "$REGION" >/dev/null 2>&1 ||
  aws ecr create-repository --repository-name $REPO --region "$REGION" >/dev/null
aws ecr get-login-password --region "$REGION" |
  docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"

# Lambda rejects OCI attestation manifests, hence --provenance=false
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
  -f infra/Dockerfile -t "$IMG" --push .

if aws lambda get-function --function-name $FUNC --region "$REGION" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name $FUNC --image-uri "$IMG" --region "$REGION"
  echo "updated $FUNC to model v$(cat models/VERSION)"
else
  cat <<EOF
Function does not exist yet. One-time setup:

  aws iam create-role --role-name fraud-serve-role \\
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
  aws iam attach-role-policy --role-name fraud-serve-role \\
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  aws lambda create-function --function-name $FUNC --package-type Image \\
    --code ImageUri=$IMG --role arn:aws:iam::$ACCOUNT:role/fraud-serve-role \\
    --memory-size 1024 --timeout 30 --region $REGION
  aws lambda create-function-url-config --function-name $FUNC --auth-type NONE --region $REGION
  aws lambda add-permission --function-name $FUNC --action lambda:InvokeFunctionUrl \\
    --principal '*' --function-url-auth-type NONE --statement-id public-url --region $REGION
  # since Oct 2025 function URLs ALSO require plain lambda:InvokeFunction
  aws lambda add-permission --function-name $FUNC --action lambda:InvokeFunction \\
    --principal '*' --statement-id public-url-invoke --region $REGION
EOF
fi
