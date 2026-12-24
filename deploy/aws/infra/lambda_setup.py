"""
aws/infra/lambda_setup.py
Deploy the neuro-fuzzy-inference Lambda function from ECR and:
  - Attach S3 event notification (raw bucket → trigger Lambda on upload)
  - Create IAM execution role with minimal permissions
  - Wire App Runner to serve the dashboard
"""

import boto3
import json
import logging
import time
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

LAMBDA_FUNCTION_NAME = "neuro-fuzzy-process"
LAMBDA_MEMORY_MB = 3008        # Max for container Lambda (needed for PyTorch)
LAMBDA_TIMEOUT_SEC = 60        # Per-image inference budget
APP_RUNNER_SERVICE_NAME = "neuro-fuzzy-dashboard"
APP_RUNNER_PORT = 8501         # Streamlit default

try:
    with open("aws/infra/.aws_config.json") as f:
        cfg = json.load(f)
    REGION = cfg["region"]
    RAW_BUCKET = cfg["raw_bucket"]
    RESULTS_BUCKET = cfg["results_bucket"]
    ECR_INFERENCE_URI = cfg["ecr_inference_uri"]
    ECR_DASHBOARD_URI = cfg["ecr_dashboard_uri"]
except (FileNotFoundError, KeyError) as e:
    raise RuntimeError(
        "Run s3_setup.py and ecr_setup.py first to generate aws/infra/.aws_config.json"
    ) from e


# --------------------------------------------------------------------------- #
# IAM Role                                                                    #
# --------------------------------------------------------------------------- #

LAMBDA_TRUST_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }
    ],
})

LAMBDA_INLINE_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": ["s3:GetObject"],
            "Resource": [f"arn:aws:s3:::{RAW_BUCKET}/*"],
        },
        {
            "Effect": "Allow",
            "Action": ["s3:PutObject"],
            "Resource": [f"arn:aws:s3:::{RESULTS_BUCKET}/*"],
        },
        {
            "Effect": "Allow",
            "Action": [
                "dynamodb:PutItem",
                "dynamodb:UpdateItem",
                "dynamodb:GetItem",
            ],
            "Resource": [f"arn:aws:dynamodb:{REGION}:*:table/AeroInspectionResults"],
        },
        {
            "Effect": "Allow",
            "Action": [
                "logs:CreateLogGroup",
                "logs:CreateLogStream",
                "logs:PutLogEvents",
            ],
            "Resource": "arn:aws:logs:*:*:*",
        },
    ],
})

APP_RUNNER_TRUST_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "tasks.apprunner.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }
    ],
})

APP_RUNNER_INLINE_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": ["s3:GetObject", "s3:ListBucket"],
            "Resource": [
                f"arn:aws:s3:::{RESULTS_BUCKET}",
                f"arn:aws:s3:::{RESULTS_BUCKET}/*",
            ],
        },
        {
            "Effect": "Allow",
            "Action": [
                "dynamodb:Query",
                "dynamodb:Scan",
                "dynamodb:GetItem",
                "dynamodb:UpdateItem",
            ],
            "Resource": [
                f"arn:aws:dynamodb:{REGION}:*:table/AeroInspectionResults",
                f"arn:aws:dynamodb:{REGION}:*:table/AeroInspectionResults/index/*",
            ],
        },
    ],
})


def create_iam_role(iam_client, role_name: str, trust_policy: str, inline_policy: str) -> str:
    """Create IAM role, return ARN."""
    try:
        response = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=trust_policy,
            Description=f"Role for Neuro-Fuzzy Aero-Inspector: {role_name}",
        )
        role_arn = response["Role"]["Arn"]
        log.info(f"Created IAM role: {role_name} → {role_arn}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "EntityAlreadyExists":
            role_arn = iam_client.get_role(RoleName=role_name)["Role"]["Arn"]
            log.warning(f"IAM role already exists: {role_name} → {role_arn}")
        else:
            raise

    iam_client.put_role_policy(
        RoleName=role_name,
        PolicyName=f"{role_name}-inline",
        PolicyDocument=inline_policy,
    )
    # Attach managed policy for basic Lambda execution
    try:
        iam_client.attach_role_policy(
            RoleName=role_name,
            PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
        )
    except ClientError:
        pass

    log.info(f"  ✓ Inline policy attached to: {role_name}")
    time.sleep(10)  # IAM propagation delay
    return role_arn


# --------------------------------------------------------------------------- #
# Lambda                                                                      #
# --------------------------------------------------------------------------- #

def deploy_lambda(lambda_client, role_arn: str) -> str:
    """Create or update Lambda function, return ARN."""
    env_vars = {
        "RESULTS_BUCKET": RESULTS_BUCKET,
        "RAW_BUCKET": RAW_BUCKET,
        "DYNAMODB_TABLE": "AeroInspectionResults",
        "TRIAGE_GREEN_THRESHOLD": "30",
        "TRIAGE_RED_THRESHOLD": "70",
    }

    try:
        response = lambda_client.create_function(
            FunctionName=LAMBDA_FUNCTION_NAME,
            PackageType="Image",
            Code={"ImageUri": f"{ECR_INFERENCE_URI}:latest"},
            Role=role_arn,
            MemorySize=LAMBDA_MEMORY_MB,
            Timeout=LAMBDA_TIMEOUT_SEC,
            Environment={"Variables": env_vars},
            Description="Neuro-Fuzzy Aero-Inspector: CNN + FIS inference on S3 upload",
            Tags={"Project": "NeuroFuzzyAeroInspector", "Team": "Hikari"},
        )
        fn_arn = response["FunctionArn"]
        log.info(f"Created Lambda: {LAMBDA_FUNCTION_NAME} → {fn_arn}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceConflictException":
            # Update existing function
            lambda_client.update_function_code(
                FunctionName=LAMBDA_FUNCTION_NAME,
                ImageUri=f"{ECR_INFERENCE_URI}:latest",
            )
            fn_arn = lambda_client.get_function(FunctionName=LAMBDA_FUNCTION_NAME)["Configuration"]["FunctionArn"]
            log.warning(f"Updated existing Lambda: {LAMBDA_FUNCTION_NAME} → {fn_arn}")
        else:
            raise

    # Wait until function is active
    waiter = lambda_client.get_waiter("function_active")
    waiter.wait(FunctionName=LAMBDA_FUNCTION_NAME)
    log.info(f"  ✓ Lambda is Active: {LAMBDA_FUNCTION_NAME}")
    return fn_arn


def attach_s3_trigger(s3_client, lambda_client, fn_arn: str):
    """Allow S3 to invoke Lambda and attach the ObjectCreated notification."""
    sts = boto3.client("sts", region_name=REGION)
    account_id = sts.get_caller_identity()["Account"]

    # Grant S3 permission to invoke Lambda
    try:
        lambda_client.add_permission(
            FunctionName=LAMBDA_FUNCTION_NAME,
            StatementId="s3-invoke-permission",
            Action="lambda:InvokeFunction",
            Principal="s3.amazonaws.com",
            SourceArn=f"arn:aws:s3:::{RAW_BUCKET}",
            SourceAccount=account_id,
        )
        log.info("  ✓ S3 invoke permission granted to Lambda")
    except ClientError as e:
        if "already exists" in str(e):
            log.warning("  S3 invoke permission already exists")
        else:
            raise

    # Attach S3 event notification
    notification_config = {
        "LambdaFunctionConfigurations": [
            {
                "LambdaFunctionArn": fn_arn,
                "Events": ["s3:ObjectCreated:*"],
                "Filter": {
                    "Key": {
                        "FilterRules": [{"Name": "prefix", "Value": "uploads/"}]
                    }
                },
            }
        ]
    }
    s3_client.put_bucket_notification_configuration(
        Bucket=RAW_BUCKET,
        NotificationConfiguration=notification_config,
    )
    log.info(f"  ✓ S3 event notification attached: s3://{RAW_BUCKET}/uploads/* → Lambda")


# --------------------------------------------------------------------------- #
# App Runner                                                                  #
# --------------------------------------------------------------------------- #

def deploy_app_runner(apprunner_client, role_arn: str) -> str:
    """Create or update App Runner service for Streamlit dashboard."""
    try:
        response = apprunner_client.create_service(
            ServiceName=APP_RUNNER_SERVICE_NAME,
            SourceConfiguration={
                "ImageRepository": {
                    "ImageIdentifier": f"{ECR_DASHBOARD_URI}:latest",
                    "ImageConfiguration": {
                        "Port": str(APP_RUNNER_PORT),
                        "RuntimeEnvironmentVariables": {
                            "RAW_BUCKET": RAW_BUCKET,
                            "RESULTS_BUCKET": RESULTS_BUCKET,
                            "DYNAMODB_TABLE": "AeroInspectionResults",
                            "AWS_DEFAULT_REGION": REGION,
                        },
                    },
                    "ImageRepositoryType": "ECR",
                },
                "AutoDeploymentsEnabled": True,
                "AuthenticationConfiguration": {"AccessRoleArn": role_arn},
            },
            InstanceConfiguration={
                "Cpu": "1 vCPU",
                "Memory": "2 GB",
                "InstanceRoleArn": role_arn,
            },
            AutoScalingConfigurationArn=None,
            Tags=[
                {"Key": "Project", "Value": "NeuroFuzzyAeroInspector"},
                {"Key": "Team", "Value": "Hikari"},
            ],
        )
        service_url = response["Service"]["ServiceUrl"]
        log.info(f"Created App Runner service: {APP_RUNNER_SERVICE_NAME}")
        log.info(f"  Dashboard URL: https://{service_url}")
        return f"https://{service_url}"
    except ClientError as e:
        log.error(f"App Runner creation failed: {e}")
        log.info("  [MANUAL] You can deploy App Runner manually via AWS Console → App Runner → Create Service → ECR image")
        return ""


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main():
    session = boto3.Session(region_name=REGION)
    iam = session.client("iam")
    lmb = session.client("lambda")
    s3 = session.client("s3")
    apprunner = session.client("apprunner")

    log.info("=" * 60)
    log.info("Step 1: Create IAM roles")
    lambda_role_arn = create_iam_role(
        iam, "NeuroFuzzyLambdaRole", LAMBDA_TRUST_POLICY, LAMBDA_INLINE_POLICY
    )
    apprunner_role_arn = create_iam_role(
        iam, "NeuroFuzzyAppRunnerRole", APP_RUNNER_TRUST_POLICY, APP_RUNNER_INLINE_POLICY
    )

    log.info("\nStep 2: Deploy Lambda function")
    fn_arn = deploy_lambda(lmb, lambda_role_arn)

    log.info("\nStep 3: Attach S3 trigger to Lambda")
    attach_s3_trigger(s3, lmb, fn_arn)

    log.info("\nStep 4: Deploy App Runner dashboard")
    dashboard_url = deploy_app_runner(apprunner, apprunner_role_arn)

    # Save deployment info
    try:
        with open("aws/infra/.aws_config.json") as f:
            config = json.load(f)
    except FileNotFoundError:
        config = {}

    config["lambda_arn"] = fn_arn
    config["dashboard_url"] = dashboard_url

    with open("aws/infra/.aws_config.json", "w") as f:
        json.dump(config, f, indent=2)

    log.info("\n✅ Full AWS deployment complete!")
    log.info(f"  Lambda ARN   : {fn_arn}")
    log.info(f"  Dashboard URL: {dashboard_url}")
    log.info(f"\n  Upload an image to test:")
    log.info(f"    python aws/upload_image.py --image <path> --aircraft-id <tail>")


if __name__ == "__main__":
    main()

