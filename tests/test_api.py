"""
test_api.py — Quick end-to-end test of the /predict endpoint.
Saves the returned heatmap to output_heatmap.png so you can inspect it.

Usage:
    python test_api.py --image data/mvtec/leather/test/color/000.png --category leather
    python test_api.py --image data/mvtec/leather/test/good/000.png  --category leather
"""

import argparse
import base64
import json
from pathlib import Path

import requests
from PIL import Image
import io

API_URL = "http://localhost:8000"


def test_predict(image_path: str, category: str, url: str) -> None:
    image_path = Path(image_path)
    print(f"\nImage    : {image_path}")
    print(f"Category : {category}")
    print(f"Sending request to {url}/predict ...")

    with open(image_path, "rb") as f:
        response = requests.post(
            f"{url}/predict",
            params={"category": category},
            files={"file": (image_path.name, f, "image/png")},
        )

    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
        return

    data = response.json()

    print(f"\n── Result ──────────────────────────────")
    print(f"  anomaly_score : {data['anomaly_score']}")
    print(f"  is_anomaly    : {data['is_anomaly']}")

    if data.get("heatmap_b64"):
        heatmap_bytes = base64.b64decode(data["heatmap_b64"])
        heatmap = Image.open(io.BytesIO(heatmap_bytes))
        out_path = Path("output_heatmap.png")
        heatmap.save(out_path)
        print(f"  heatmap       : saved to {out_path}")
    else:
        print("  heatmap       : (none returned)")

    print(f"────────────────────────────────────────\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",    required=True, help="Path to test image")
    parser.add_argument("--category", default="leather", help="MVTec category")
    parser.add_argument("--url",      default="http://localhost:8000", help="API base URL")
    args = parser.parse_args()

    test_predict(args.image, args.category, args.url)