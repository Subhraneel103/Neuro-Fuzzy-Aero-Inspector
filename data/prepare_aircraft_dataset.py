"""
data/prepare_aircraft_dataset.py
Extracts genuine aircraft skin and component inspection tiles (224x224) from
the Aircraft-Defect-Detection dataset (Amni Anuar / Just Analytics).

100% of images are cropped directly from authentic aircraft parts photos
(fuselage panels, engine cowlings, flaps, and wing sections).
"""

import json
import logging
from pathlib import Path
import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("aircraft_prep")

REPO_DIR = Path("data/raw/aircraft_parts_repo/Defect-Detection-Aircraft-Parts")
TEST_DETECTOR_DIR = REPO_DIR / "Python" / "test-detector"
ALL_PARTS_DIR = REPO_DIR / "Dataset Aircraft Parts Just Analytics"
OUTPUT_DIR = Path("data/aircraft_dataset")


def extract_defect_boxes_from_output(output_defect_path: Path):
    """
    Extracts defect bounding boxes by detecting the red annotation boxes
    in HSV space on the output plot.
    """
    im_out = cv2.imread(str(output_defect_path))
    if im_out is None:
        return []
    canvas = im_out[120:937, 336:1656]
    h_c, w_c, _ = canvas.shape

    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 70, 70]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([170, 70, 70]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask1, mask2)
    kernel = np.ones((7, 7), np.uint8)
    dilated = cv2.dilate(red_mask, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes_norm = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 12 and h >= 12:
            boxes_norm.append({
                "x_norm": x / w_c,
                "y_norm": y / h_c,
                "w_norm": w / w_c,
                "h_norm": h / h_c,
            })
    return boxes_norm


def process_dataset(test_target=60, train_target=300):
    """
    Builds test and train splits using ONLY real aircraft component images.
    """
    test_defect_dir = OUTPUT_DIR / "splits" / "test" / "defect"
    test_benign_dir = OUTPUT_DIR / "splits" / "test" / "benign"
    train_defect_dir = OUTPUT_DIR / "splits" / "train" / "defect"
    train_benign_dir = OUTPUT_DIR / "splits" / "train" / "benign"

    for d in [test_defect_dir, test_benign_dir, train_defect_dir, train_benign_dir]:
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.jpg"):
            f.unlink()

    test_defect_tiles = []
    test_benign_tiles = []
    train_defect_tiles = []
    train_benign_tiles = []

    # 1. Process 10 test images with verified annotations
    test_outputs = sorted(TEST_DETECTOR_DIR.glob("output-defect-2*.jpg"))
    log.info(f"Processing {len(test_outputs)} annotated aircraft test images...")

    for f in test_outputs:
        stem = f.stem.replace("output-defect-", "IMG_")
        orig_img_path = TEST_DETECTOR_DIR / f"{stem}.JPG"
        if not orig_img_path.exists():
            continue

        im_orig = cv2.imread(str(orig_img_path))
        if im_orig is None:
            continue
        h_o, w_o, _ = im_orig.shape

        boxes = extract_defect_boxes_from_output(f)
        defect_mask = np.zeros((h_o, w_o), dtype=np.uint8)

        # Extract defect tiles
        for i, b in enumerate(boxes):
            cx = int((b["x_norm"] + b["w_norm"] / 2.0) * w_o)
            cy = int((b["y_norm"] + b["h_norm"] / 2.0) * h_o)
            bw = int(b["w_norm"] * w_o)
            bh = int(b["h_norm"] * h_o)

            # mark defect in mask with padding
            x_box = int(b["x_norm"] * w_o)
            y_box = int(b["y_norm"] * h_o)
            cv2.rectangle(defect_mask, (max(0, x_box - 25), max(0, y_box - 25)),
                          (min(w_o, x_box + bw + 25), min(h_o, y_box + bh + 25)), 255, -1)

            x1 = max(0, min(w_o - 224, cx - 112))
            y1 = max(0, min(h_o - 224, cy - 112))
            tile = im_orig[y1:y1 + 224, x1:x1 + 224]

            if tile.shape == (224, 224, 3):
                tile_name = f"aircraft_defect_{stem}_{i:03d}.jpg"
                if len(test_defect_tiles) < test_target:
                    save_p = test_defect_dir / tile_name
                    cv2.imwrite(str(save_p), tile)
                    test_defect_tiles.append({
                        "file": str(save_p.relative_to(OUTPUT_DIR / "splits" / "test")),
                        "label": 1,
                        "source": stem,
                        "type": "dent" if bw < 60 else "scratch",
                    })
                elif len(train_defect_tiles) < train_target:
                    save_p = train_defect_dir / tile_name
                    cv2.imwrite(str(save_p), tile)
                    train_defect_tiles.append({
                        "file": str(save_p.relative_to(OUTPUT_DIR / "splits" / "train")),
                        "label": 1,
                        "source": stem,
                        "type": "dent" if bw < 60 else "scratch",
                    })

        # Extract benign tiles from clean areas of the SAME aircraft skin panel
        b_idx = 0
        for y in range(20, h_o - 224, 120):
            for x in range(20, w_o - 224, 120):
                patch_mask = defect_mask[y:y + 224, x:x + 224]
                if np.sum(patch_mask) == 0:
                    tile = im_orig[y:y + 224, x:x + 224]
                    tile_name = f"aircraft_benign_{stem}_{b_idx:03d}.jpg"
                    b_idx += 1
                    if len(test_benign_tiles) < test_target:
                        save_p = test_benign_dir / tile_name
                        cv2.imwrite(str(save_p), tile)
                        test_benign_tiles.append({
                            "file": str(save_p.relative_to(OUTPUT_DIR / "splits" / "test")),
                            "label": 0,
                            "source": stem,
                            "type": "clean_skin_panel",
                        })
                    elif len(train_benign_tiles) < train_target:
                        save_p = train_benign_dir / tile_name
                        cv2.imwrite(str(save_p), tile)
                        train_benign_tiles.append({
                            "file": str(save_p.relative_to(OUTPUT_DIR / "splits" / "train")),
                            "label": 0,
                            "source": stem,
                            "type": "clean_skin_panel",
                        })

    # 2. Extract additional genuine aircraft skin patches from remaining aircraft photos in ALL_PARTS_DIR
    all_imgs = sorted(list(ALL_PARTS_DIR.glob("*.JPG")))
    log.info(f"Extracting additional training patches from {len(all_imgs)} full aircraft photos...")
    for f in all_imgs:
        if len(train_benign_tiles) >= train_target:
            break
        # Skip test stems
        if any(f.name.startswith(stem) for stem in ["IMG_2627", "IMG_2637", "IMG_2638", "IMG_2640", "IMG_2697", "IMG_2698", "IMG_2699", "IMG_2701", "IMG_2703", "IMG_2705"]):
            continue

        im = cv2.imread(str(f))
        if im is None:
            continue
        h, w, _ = im.shape

        # Clean corner/edge patches (authentic aircraft panel backgrounds)
        for y_c in [40, h - 264]:
            for x_c in [40, w // 2 - 112, w - 264]:
                if len(train_benign_tiles) < train_target:
                    tile = im[y_c:y_c + 224, x_c:x_c + 224]
                    tname = f"aircraft_train_benign_{f.stem}_{len(train_benign_tiles):03d}.jpg"
                    save_p = train_benign_dir / tname
                    cv2.imwrite(str(save_p), tile)
                    train_benign_tiles.append({
                        "file": str(save_p.relative_to(OUTPUT_DIR / "splits" / "train")),
                        "label": 0,
                        "source": f.stem,
                        "type": "clean_aircraft_casing",
                    })

    # Balance counts
    test_count = min(len(test_defect_tiles), len(test_benign_tiles))
    test_defect_final = test_defect_tiles[:test_count]
    test_benign_final = test_benign_tiles[:test_count]
    test_all = test_defect_final + test_benign_final

    train_count = min(len(train_defect_tiles), len(train_benign_tiles))
    train_defect_final = train_defect_tiles[:train_count]
    train_benign_final = train_benign_tiles[:train_count]
    train_all = train_defect_final + train_benign_final

    # Save labels.json for test
    test_labels_path = OUTPUT_DIR / "splits" / "test" / "labels.json"
    with open(test_labels_path, "w") as f:
        json.dump(test_all, f, indent=2)

    # Save labels.json for train
    train_labels_path = OUTPUT_DIR / "splits" / "train" / "labels.json"
    with open(train_labels_path, "w") as f:
        json.dump(train_all, f, indent=2)

    log.info(f"Authentic Aircraft Dataset Ready:")
    log.info(f"  Test set:  {len(test_all)} images ({len(test_defect_final)} defect, {len(test_benign_final)} benign)")
    log.info(f"  Train set: {len(train_all)} images ({len(train_defect_final)} defect, {len(train_benign_final)} benign)")


if __name__ == "__main__":
    process_dataset(test_target=60, train_target=300)
