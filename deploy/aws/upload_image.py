"""
aws/upload_image.py
CLI tool: upload an image to S3 and poll DynamoDB for the triage result.

Usage:
  python aws/upload_image.py --image path/to/image.jpg --aircraft-id TAIL-001
  python aws/upload_image.py --image path/to/image.jpg --aircraft-id TAIL-001 --no-wait
"""

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def load_config() -> dict:
    try:
        with open("aws/infra/.aws_config.json") as f:
            return json.load(f)
    except FileNotFoundError:
        print("❌ aws/infra/.aws_config.json not found. Run s3_setup.py first.", file=sys.stderr)
        sys.exit(1)


def upload_image(s3_client, bucket: str, image_path: str, aircraft_id: str) -> str:
    """Upload image to S3 raw bucket under uploads/{aircraft_id}/{date}/{uuid}_{filename}."""
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"❌ Image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_uuid = str(uuid.uuid4())[:8]
    s3_key = f"uploads/{aircraft_id}/{ts}/{short_uuid}_{img_path.name}"

    content_type = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"

    print(f"📤 Uploading: {image_path}")
    print(f"   → s3://{bucket}/{s3_key}")

    with open(image_path, "rb") as f:
        s3_client.upload_fileobj(f, bucket, s3_key, ExtraArgs={"ContentType": content_type})

    print("   ✓ Upload complete")
    return s3_key


def poll_dynamodb(dynamodb_resource, table_name: str, aircraft_id: str,
                   s3_key: str, timeout_sec: int = 120) -> dict | None:
    """
    Poll DynamoDB for a result record with matching raw_image_s3_key.
    Lambda writes the record after inference completes (~10–30s cold start).
    """
    table = dynamodb_resource.Table(table_name)
    deadline = time.time() + timeout_sec
    print(f"\n⏳ Waiting for Lambda to process (timeout={timeout_sec}s)...")

    dots = 0
    while time.time() < deadline:
        response = table.query(
            IndexName="TriageByAircraft",
            KeyConditionExpression="aircraft_id = :aid",
            ExpressionAttributeValues={":aid": aircraft_id},
            ScanIndexForward=False,
            Limit=5,
        )
        for item in response.get("Items", []):
            if item.get("raw_image_s3_key") == s3_key:
                return item

        dots += 1
        print("." * dots, end="\r")
        time.sleep(3)

    return None


def print_result(result: dict):
    label = result.get("triage_label", "UNKNOWN")
    score = result.get("severity_score", "?")
    conf = result.get("cnn_confidence", "?")
    tex = result.get("texture_variance", "?")
    img_id = result.get("image_id", "?")
    annotated = result.get("result_s3_key", "?")
    elapsed = result.get("inference_ms", "?")

    emoji = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}.get(label, "⬜")
    action = {
        "GREEN": "Auto-cleared. No human review needed.",
        "YELLOW": "Flagged for human mechanic review.",
        "RED": "IMMEDIATE ESCALATION — Ground aircraft for inspection.",
    }.get(label, "")

    print("\n" + "=" * 60)
    print(f"  TRIAGE RESULT")
    print("=" * 60)
    print(f"  {emoji} Label:           {label}")
    print(f"  Severity Score:    {score} / 100")
    print(f"  CNN Confidence:    {conf}")
    print(f"  Texture Variance:  {tex}")
    print(f"  Inference Time:    {elapsed} ms")
    print(f"  Image ID:          {img_id}")
    print(f"  Annotated Image:   s3://<results-bucket>/{annotated}")
    print(f"\n  → {action}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Upload image to Neuro-Fuzzy Aero-Inspector pipeline")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--aircraft-id", required=True, help="Aircraft tail number / ID")
    parser.add_argument("--no-wait", action="store_true", help="Don't wait for result")
    parser.add_argument("--timeout", type=int, default=120, help="Poll timeout (seconds)")
    args = parser.parse_args()

    config = load_config()
    raw_bucket = config["raw_bucket"]
    results_bucket = config["results_bucket"]
    region = config["region"]
    table_name = config.get("dynamodb_table", "AeroInspectionResults")

    session = boto3.Session(region_name=region)
    s3 = session.client("s3")
    dynamodb = session.resource("dynamodb")

    # Upload
    s3_key = upload_image(s3, raw_bucket, args.image, args.aircraft_id)

    if args.no_wait:
        print("\n  --no-wait specified. Result will appear in DynamoDB shortly.")
        print(f"  Aircraft ID: {args.aircraft_id}")
        print(f"  S3 Key:      {s3_key}")
        return

    # Poll for result
    result = poll_dynamodb(dynamodb, table_name, args.aircraft_id, s3_key, args.timeout)

    if result:
        print_result(result)
        if config.get("dashboard_url"):
            print(f"\n  🖥️  View in dashboard: {config['dashboard_url']}")
    else:
        print(f"\n⚠️  Timed out waiting for result after {args.timeout}s.")
        print("   Check Lambda CloudWatch logs for errors.")
        print(f"   Aircraft ID: {args.aircraft_id} | S3 Key: {s3_key}")


if __name__ == "__main__":
    main()

