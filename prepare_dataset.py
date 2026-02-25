"""
prepare_dataset.py  (v2)
------------------------
Converts D:\\dataset\\dataset\\crop\\  into a YOLO detection dataset.

Source layout:
  crop/
    <ClassName>/
      <MD5>_<N>.jpg    ← already-cropped bounding box images

Each cropped image = one aircraft of the class named by its folder.
We assign a full-image bounding box label  (cx=0.5, cy=0.5, w=1.0, h=1.0)
so YOLO sees a single centred object per image.

Train / val split comes from labels_with_split.csv  (filename = MD5 of the
original image; so crop images whose MD5 prefix appears in the CSV under
split=train go to train, split=validation → val).
Any crop image whose MD5 is NOT found in the CSV defaults to train.

Output:
  D:\\dataset\\yolo_dataset\\
    data.yaml
    train\\images\\   train\\labels\\
    val\\images\\     val\\labels\\
"""

import csv, os, shutil
from collections import defaultdict

# ── config ─────────────────────────────────────────────────────────────────────
CROP_DIR = r"D:\dataset\dataset\crop"
CSV_PATH = r"D:\dataset\dataset\labels_with_split.csv"
OUT_DIR  = r"D:\dataset\yolo_dataset"

# ── 1. Build split lookup from CSV: MD5 → "train" | "val" ─────────────────────
def build_split_map(csv_path):
    split_map = {}                      # md5 → "train" | "val"
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn    = row["filename"].strip()
            split = row["split"].strip().lower()
            # normalise "validation" → "val"
            if split.startswith("val"):
                split = "val"
            elif split == "test":
                split = "val"           # fold test into val
            else:
                split = "train"
            split_map[fn] = split
    return split_map

# ── 2. Collect all class names (sorted so IDs are stable) ─────────────────────
def collect_classes(crop_dir):
    classes = sorted(
        d for d in os.listdir(crop_dir)
        if os.path.isdir(os.path.join(crop_dir, d))
    )
    return classes

# ── 3. Create output directories ───────────────────────────────────────────────
def make_dirs(out_dir):
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, split, "labels"), exist_ok=True)

# ── 4. Main conversion ─────────────────────────────────────────────────────────
def main():
    print("Reading CSV split map …")
    split_map = build_split_map(CSV_PATH)
    print(f"  {len(split_map):,} source-image entries")

    print("Collecting class names …")
    classes    = collect_classes(CROP_DIR)
    cls_index  = {c: i for i, c in enumerate(classes)}
    print(f"  {len(classes)} classes: {classes[:5]} …")

    make_dirs(OUT_DIR)

    counts     = defaultdict(int)   # split → count
    skipped    = 0
    total_imgs = 0

    print("Converting …")
    for cls_name in classes:
        cls_dir  = os.path.join(CROP_DIR, cls_name)
        cls_id   = cls_index[cls_name]
        label_line = f"{cls_id} 0.500000 0.500000 1.000000 1.000000\n"

        for img_file in os.listdir(cls_dir):
            if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            # Derive the MD5 hash: stem is  "<MD5>_<N>"
            stem = os.path.splitext(img_file)[0]           # e.g. abc123_0
            parts = stem.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                md5 = parts[0]
            else:
                md5 = stem  # fallback: treat whole stem as key

            split = split_map.get(md5, "train")

            src      = os.path.join(cls_dir, img_file)
            dst_img  = os.path.join(OUT_DIR, split, "images", img_file)
            dst_lbl  = os.path.join(OUT_DIR, split, "labels",
                                    stem + ".txt")

            shutil.copy2(src, dst_img)

            with open(dst_lbl, "w") as lf:
                lf.write(label_line)

            counts[split] += 1
            total_imgs    += 1

            if total_imgs % 5000 == 0:
                print(f"  … processed {total_imgs:,} images")

    # ── 5. Write data.yaml ─────────────────────────────────────────────────────
    yaml_path = os.path.join(OUT_DIR, "data.yaml")
    with open(yaml_path, "w") as yf:
        yf.write(f"path: {OUT_DIR}\n")
        yf.write(f"train: train/images\n")
        yf.write(f"val:   val/images\n")
        yf.write(f"nc: {len(classes)}\n")
        yf.write(f"names:\n")
        for i, name in enumerate(classes):
            yf.write(f"  {i}: {name}\n")

    print(f"\n✓ Done!")
    print(f"  train : {counts['train']:>6,} images")
    print(f"  val   : {counts['val']:>6,} images")
    print(f"  total : {total_imgs:>6,} images")
    print(f"\n  data.yaml → {yaml_path}")
    print(f"\nNow update your .env:")
    print(f"  DATASET_DIR={OUT_DIR}")

if __name__ == "__main__":
    main()
