import os
import csv
from PIL import Image


def make_contact_sheet(csv_path, image_dir, out_path="models/contact_sheet.jpg", top_n=25, thumb_size=(128, 128), cols=5):
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    rows = rows[:top_n]
    if not rows:
        print("No candidates found in CSV.")
        return

    thumbs = []
    for r in rows:
        fname = r["filename"]
        prob = float(r["probability"])
        img_path = os.path.join(image_dir, fname)

        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert("RGB")
        img = img.resize(thumb_size)
        thumbs.append((img, fname, prob))

    if not thumbs:
        print("No images found to build contact sheet.")
        return

    rows_count = (len(thumbs) + cols - 1) // cols
    sheet_w = cols * thumb_size[0]
    sheet_h = rows_count * thumb_size[1]

    sheet = Image.new("RGB", (sheet_w, sheet_h), (0, 0, 0))

    for i, (img, fname, prob) in enumerate(thumbs):
        x = (i % cols) * thumb_size[0]
        y = (i // cols) * thumb_size[1]
        sheet.paste(img, (x, y))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    print(f"Saved contact sheet: {out_path}")


if __name__ == "__main__":
    make_contact_sheet(
        csv_path="models/weak_candidates.csv",
        image_dir="data/unlabeled",
        out_path="models/weak_contact_sheet.jpg",
        top_n=25,
        cols=5
    )
