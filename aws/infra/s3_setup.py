"""
aws/infra/s3_setup.py
Create S3 buckets for Neuro-Fuzzy Aero-Inspector:
  - neuro-fuzzy-raw-<account_id>   : incoming drone/sensor images
  - neuro-fuzzy-results-<account_id>: processed triage JSON + annotated images
"""

import boto3
import json
import logging
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Config — edit these or set via env vars                                     #
# --------------------------------------------------------------------------- #
REGION = "us-east-1"
RAW_BUCKET_PREFIX = "neuro-fuzzy-raw"
RESULTS_BUCKET_PREFIX = "neuro-fuzzy-results"


def get_account_id(sts_client) -> str:
    return sts_client.get_caller_identity()["Account"]


def create_bucket(s3_client, bucket_name: str, region: str) -> bool:
    """Create a private S3 bucket with versioning and server-side encryption."""
    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        log.info(f"Created bucket: {bucket_name}")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
            log.warning(f"Bucket already exists: {bucket_name}")
        else:
            log.error(f"Failed to create bucket {bucket_name}: {e}")
            return False

    # Block all public access
    s3_client.put_public_access_block(
        Bucket=bucket_name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    log.info(f"  ✓ Public access blocked: {bucket_name}")

    # Enable versioning
    s3_client.put_bucket_versioning(
        Bucket=bucket_name,
        VersioningConfiguration={"Status": "Enabled"},
    )
    log.info(f"  ✓ Versioning enabled: {bucket_name}")

    # Enable SSE-S3 encryption
    s3_client.put_bucket_encryption(
        Bucket=bucket_name,
        ServerSideEncryptionConfiguration={
            "Rules": [
                {"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}
            ]
        },
    )
    log.info(f"  ✓ Encryption enabled: {bucket_name}")

    return True


def put_lifecycle_policy(s3_client, results_bucket: str):
    """
    Move old results to Glacier after 90 days, delete after 365.
    Keeps storage costs minimal for a hackathon demo.
    """
    policy = {
        "Rules": [
            {
                "ID": "archive-old-results",
                "Status": "Enabled",
                "Filter": {"Prefix": "triage/"},
                "Transitions": [
                    {"Days": 90, "StorageClass": "GLACIER"}
                ],
                "Expiration": {"Days": 365},
            }
        ]
    }
    s3_client.put_bucket_lifecycle_configuration(
        Bucket=results_bucket,
        LifecycleConfiguration=policy,
    )
    log.info(f"  ✓ Lifecycle policy applied to: {results_bucket}")


def put_event_notification_placeholder(s3_client, raw_bucket: str):
    """
    Prints the S3 event notification config needed for Lambda.
    (Applied after Lambda ARN is known — see lambda_setup.py)
    """
    config_template = {
        "LambdaFunctionConfigurations": [
            {
                "LambdaFunctionArn": "<LAMBDA_ARN>",
                "Events": ["s3:ObjectCreated:*"],
                "Filter": {
                    "Key": {
                        "FilterRules": [{"Name": "prefix", "Value": "uploads/"}]
                    }
                },
            }
        ]
    }
    log.info(
        f"\n[ACTION REQUIRED] After deploying Lambda, apply this notification config "
        f"to bucket '{raw_bucket}':\n{json.dumps(config_template, indent=2)}"
    )


def main():
    session = boto3.Session(region_name=REGION)
    s3 = session.client("s3")
    sts = session.client("sts")

    account_id = get_account_id(sts)
    raw_bucket = f"{RAW_BUCKET_PREFIX}-{account_id}"
    results_bucket = f"{RESULTS_BUCKET_PREFIX}-{account_id}"

    log.info(f"Account ID: {account_id}")
    log.info(f"Region: {REGION}")
    log.info("=" * 60)

    create_bucket(s3, raw_bucket, REGION)
    create_bucket(s3, results_bucket, REGION)
    put_lifecycle_policy(s3, results_bucket)
    put_event_notification_placeholder(s3, raw_bucket)

    log.info("\n✅ S3 setup complete.")
    log.info(f"  Raw bucket    : s3://{raw_bucket}/")
    log.info(f"  Results bucket: s3://{results_bucket}/")

    # Write bucket names to a shared config file for other setup scripts
    config = {"raw_bucket": raw_bucket, "results_bucket": results_bucket, "region": REGION}
    with open("aws/infra/.aws_config.json", "w") as f:
        json.dump(config, f, indent=2)
    log.info("  Config written to aws/infra/.aws_config.json")


if __name__ == "__main__":
    main()

