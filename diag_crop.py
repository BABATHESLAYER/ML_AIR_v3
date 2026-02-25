import os, csv

crop_dir = r"D:\dataset\dataset\crop"
total = 0
all_stems = {}  # stem -> full_path

for cls in os.listdir(crop_dir):
    cls_path = os.path.join(crop_dir, cls)
    if os.path.isdir(cls_path):
        for img in os.listdir(cls_path):
            if img.lower().endswith(('.jpg', '.jpeg', '.png')):
                stem = os.path.splitext(img)[0]
                all_stems[stem] = os.path.join(cls_path, img)
                total += 1

print(f"Total crop images: {total}")

with open(r"D:\dataset\dataset\labels_with_split.csv", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    filenames = set(r["filename"].strip() for r in reader)

matches = sum(1 for fn in filenames if fn in all_stems)
print(f"CSV unique images: {len(filenames)}")
print(f"Matches in crop/: {matches}")

# Sample a few matches
print("\nSample matches:")
count = 0
for fn in filenames:
    if fn in all_stems:
        print(f"  {fn} -> {all_stems[fn]}")
        count += 1
        if count >= 3:
            break

# Sample non-matches
print("\nSample non-matches:")
count = 0
for fn in filenames:
    if fn not in all_stems:
        print(f"  {fn}")
        count += 1
        if count >= 3:
            break
