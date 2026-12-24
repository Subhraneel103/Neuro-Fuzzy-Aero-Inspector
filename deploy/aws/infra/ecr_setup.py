"""
aws/infra/ecr_setup.py
Create ECR repositories and push Docker images for:
  - neuro-fuzzy-inference  (Lambda container: CNN + FIS)
  - neuro-fuzzy-dashboard  (App Runner container: Streamlit UI)

Prerequisites:
  - Docker must be running
  - AWS credentials configured (aws configure)
  - Run s3_setup.py first (writes .aws_config.json)
"""

import boto3
import json
import logging
import subprocess
import sys
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

REPOS = {
    "inference": {
        "name": "neuro-fuzzy-inference",
        "dockerfile": "aws/lambda/Dockerfile",
        "context": ".",
        "description": "CNN + FIS inference container for Lambda",
    },
    "dashboard": {
        "name": "neuro-fuzzy-dashboard",
        "dockerfile": "aws/dashboard/Dockerfile",
        "context": ".",
        "description": "Streamlit dashboard container for App Runner",
    },
}

try:
    with open("aws/infra/.aws_config.json") as f:
        _cfg = json.load(f)
    REGION = _cfg["region"]
except FileNotFoundError:
    REGION = "us-east-1"


def get_account_id(sts_client) -> str:
    return sts_client.get_caller_identity()["Account"]


def create_ecr_repo(ecr_client, repo_name: str, description: str) -> str:
    """Create ECR repo and return its URI."""
    try:
        response = ecr_client.create_repository(
            repositoryName=repo_name,
            imageScanningConfiguration={"scanOnPush": True},
            encryptionConfiguration={"encryptionType": "AES256"},
            tags=[
                {"Key": "Project", "Value": "NeuroFuzzyAeroInspector"},
                {"Key": "Team", "Value": "Hikari"},
            ],
        )
        uri = response["repository"]["repositoryUri"]
        log.info(f"Created ECR repo: {repo_name} → {uri}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "RepositoryAlreadyExistsException":
            response = ecr_client.describe_repositories(repositoryNames=[repo_name])
            uri = response["repositories"][0]["repositoryUri"]
            log.warning(f"ECR repo already exists: {repo_name} → {uri}")
        else:
            raise

    # Lifecycle: keep only the last 5 image tags to save storage
    lifecycle_policy = json.dumps({
        "rules": [
            {
                "rulePriority": 1,
                "description": "Keep last 5 images",
                "selection": {
                    "tagStatus": "any",
                    "countType": "imageCountMoreThan",
                    "countNumber": 5,
                },
                "action": {"type": "expire"},
            }
        ]
    })
    ecr_client.put_lifecycle_policy(
        repositoryName=repo_name,
        lifecyclePolicyText=lifecycle_policy,
    )
    log.info(f"  ✓ Lifecycle policy applied (keep last 5 images): {repo_name}")
    return uri


def get_ecr_login_password(ecr_client) -> str:
    response = ecr_client.get_authorization_token()
    import base64
    token = response["authorizationData"][0]["authorizationToken"]
    password = base64.b64decode(token).decode().split(":")[1]
    return password


def docker_login(password: str, registry: str):
    cmd = ["docker", "login", "--username", "AWS", "--password-stdin", registry]
    result = subprocess.run(cmd, input=password.encode(), capture_output=True)
    if result.returncode != 0:
        log.error(f"Docker login failed: {result.stderr.decode()}")
        sys.exit(1)
    log.info(f"  ✓ Docker logged in to ECR registry: {registry}")


def docker_build_and_push(dockerfile: str, context: str, image_uri: str):
    """Build Docker image and push to ECR."""
    tag = f"{image_uri}:latest"

    log.info(f"Building Docker image: {tag}")
    build_cmd = ["docker", "build", "-f", dockerfile, "-t", tag, context]
    result = subprocess.run(build_cmd, capture_output=False)
    if result.returncode != 0:
        log.error(f"Docker build failed for {dockerfile}")
        sys.exit(1)

    log.info(f"Pushing Docker image: {tag}")
    push_cmd = ["docker", "push", tag]
    result = subprocess.run(push_cmd, capture_output=False)
    if result.returncode != 0:
        log.error(f"Docker push failed for {tag}")
        sys.exit(1)

    log.info(f"  ✓ Image pushed: {tag}")
    return tag


def update_aws_config(repo_uris: dict):
    """Append ECR URIs to shared config for downstream setup scripts."""
    try:
        with open("aws/infra/.aws_config.json") as f:
            config = json.load(f)
    except FileNotFoundError:
        config = {}

    config["ecr_inference_uri"] = repo_uris["inference"]
    config["ecr_dashboard_uri"] = repo_uris["dashboard"]

    with open("aws/infra/.aws_config.json", "w") as f:
        json.dump(config, f, indent=2)
    log.info("  Config updated: aws/infra/.aws_config.json")


def main():
    session = boto3.Session(region_name=REGION)
    ecr = session.client("ecr")
    sts = session.client("sts")

    account_id = get_account_id(sts)
    registry = f"{account_id}.dkr.ecr.{REGION}.amazonaws.com"

    log.info(f"ECR Registry: {registry}")
    log.info("=" * 60)

    repo_uris = {}
    for key, repo_cfg in REPOS.items():
        uri = create_ecr_repo(ecr, repo_cfg["name"], repo_cfg["description"])
        repo_uris[key] = uri

    # Docker login
    password = get_ecr_login_password(ecr)
    docker_login(password, registry)

    # Build and push each image
    image_tags = {}
    for key, repo_cfg in REPOS.items():
        tag = docker_build_and_push(repo_cfg["dockerfile"], repo_cfg["context"], repo_uris[key])
        image_tags[key] = tag

    update_aws_config(repo_uris)

    log.info("\n✅ ECR setup complete.")
    for key, tag in image_tags.items():
        log.info(f"  {key}: {tag}")


if __name__ == "__main__":
    main()

