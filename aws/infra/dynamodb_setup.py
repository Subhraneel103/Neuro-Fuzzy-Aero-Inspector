"""
aws/infra/dynamodb_setup.py
Create the AeroInspectionResults DynamoDB table with GSIs for:
  - Querying all results for a given aircraft
  - Querying all RED/YELLOW cases across the fleet
"""

import boto3
import json
import logging
import time
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

TABLE_NAME = "AeroInspectionResults"

# Load region from shared config written by s3_setup.py
try:
    with open("aws/infra/.aws_config.json") as f:
        _cfg = json.load(f)
    REGION = _cfg["region"]
except FileNotFoundError:
    REGION = "us-east-1"


def create_table(dynamodb_client) -> dict:
    """
    Table schema:
      PK: image_id  (String) — UUID of the inspected image
      SK: aircraft_id (String) — Aircraft tail number / registration

    GSI 1 — TriageByAircraft:
      PK: aircraft_id  SK: timestamp
      Use case: "Show me all inspection results for aircraft TAIL-001"

    GSI 2 — TriageByLabel:
      PK: triage_label  SK: timestamp
      Use case: "Show me all RED cases across the fleet in the last 24h"
    """
    try:
        response = dynamodb_client.create_table(
            TableName=TABLE_NAME,
            KeySchema=[
                {"AttributeName": "image_id", "KeyType": "HASH"},
                {"AttributeName": "aircraft_id", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "image_id", "AttributeType": "S"},
                {"AttributeName": "aircraft_id", "AttributeType": "S"},
                {"AttributeName": "timestamp", "AttributeType": "S"},
                {"AttributeName": "triage_label", "AttributeType": "S"},
            ],
            GlobalSecondaryIndexes=[
                {
                    "IndexName": "TriageByAircraft",
                    "KeySchema": [
                        {"AttributeName": "aircraft_id", "KeyType": "HASH"},
                        {"AttributeName": "timestamp", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                    "BillingMode": "PAY_PER_REQUEST",
                },
                {
                    "IndexName": "TriageByLabel",
                    "KeySchema": [
                        {"AttributeName": "triage_label", "KeyType": "HASH"},
                        {"AttributeName": "timestamp", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                    "BillingMode": "PAY_PER_REQUEST",
                },
            ],
            BillingMode="PAY_PER_REQUEST",  # On-demand — no capacity planning needed for POC
            Tags=[
                {"Key": "Project", "Value": "NeuroFuzzyAeroInspector"},
                {"Key": "Team", "Value": "Hikari"},
            ],
        )
        log.info(f"Created table: {TABLE_NAME}")
        return response
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceInUseException":
            log.warning(f"Table already exists: {TABLE_NAME}")
            return {}
        raise


def wait_for_table(dynamodb_client):
    """Poll until table is ACTIVE."""
    log.info(f"Waiting for table '{TABLE_NAME}' to become ACTIVE...")
    waiter = dynamodb_client.get_waiter("table_exists")
    waiter.wait(TableName=TABLE_NAME)
    log.info(f"  ✓ Table is ACTIVE: {TABLE_NAME}")


def enable_ttl(dynamodb_client):
    """Enable TTL on 'expires_at' attribute for auto-purging old test records."""
    try:
        dynamodb_client.update_time_to_live(
            TableName=TABLE_NAME,
            TimeToLiveSpecification={"Enabled": True, "AttributeName": "expires_at"},
        )
        log.info("  ✓ TTL enabled on attribute: expires_at")
    except ClientError as e:
        log.warning(f"TTL update skipped: {e}")


def enable_point_in_time_recovery(dynamodb_client):
    """Enable PITR for the table — allows recovery from accidental deletes."""
    dynamodb_client.update_continuous_backups(
        TableName=TABLE_NAME,
        PointInTimeRecoverySpecification={"PointInTimeRecoveryEnabled": True},
    )
    log.info("  ✓ Point-in-time recovery enabled")


def print_schema_reference():
    schema = {
        "image_id": "String (PK) — UUID of the inspected image",
        "aircraft_id": "String (SK) — Aircraft tail/registration number",
        "timestamp": "String — ISO-8601 inspection datetime",
        "triage_label": "String — GREEN | YELLOW | RED",
        "severity_score": "Number — FIS defuzzified score (0–100)",
        "cnn_confidence": "Number — Raw CNN softmax confidence (0–1)",
        "texture_variance": "Number — Laplacian variance (0–1 normalized)",
        "raw_image_s3_key": "String — S3 key of original image",
        "result_s3_key": "String — S3 key of annotated output image",
        "result_json_s3_key": "String — S3 key of full triage result JSON",
        "human_review_status": "String — PENDING | CONFIRMED | OVERRIDDEN",
        "mechanic_notes": "String — Free text from human reviewer",
        "expires_at": "Number — Unix timestamp for TTL (optional)",
        "GSI_TriageByAircraft": "aircraft_id (PK) + timestamp (SK)",
        "GSI_TriageByLabel": "triage_label (PK) + timestamp (SK)",
    }
    log.info("\nTable schema reference:")
    for k, v in schema.items():
        log.info(f"  {k}: {v}")


def main():
    dynamodb = boto3.client("dynamodb", region_name=REGION)

    create_table(dynamodb)
    wait_for_table(dynamodb)
    enable_ttl(dynamodb)
    enable_point_in_time_recovery(dynamodb)
    print_schema_reference()

    log.info(f"\n✅ DynamoDB setup complete. Table: {TABLE_NAME}")


if __name__ == "__main__":
    main()

