import os
import random
from PIL import Image, ImageDraw, ImageFilter


def add_arc(image):
    """
    Draw a bright curved arc to mimic lensing.
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)

    w, h = img.size
    cx, cy = w // 2, h // 2

    r = random.randint(18, 45)
    thickness = random.randint(2, 5)
    start_angle = random.randint(0, 180)
    end_angle = start_angle + random.randint(80, 160)

    bbox = [cx - r, cy - r, cx + r, cy + r]

    for t in range(thickness):
        draw.arc(
            [bbox[0]-t, bbox[1]-t, bbox[2]+t, bbox[3]+t],
            start=start_angle,
            end=end_angle,
            fill=(255, 255, 255)
        )

    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return img


def generate_simulated_lenses(
    source_dir="data/processed/non_lens",
    out_dir="data/processed/lens",
    n=50
):
    os.makedirs(out_dir, exist_ok=True)

    files = [f for f in os.listdir(source_dir) if f.lower().endswith((".jpg", ".png"))]
    if not files:
        print("No non-lens images found to simulate from.")
        return

    for i in range(n):
        fname = random.choice(files)
        img_path = os.path.join(source_dir, fname)

        img = Image.open(img_path).convert("RGB")
        sim = add_arc(img)

        out_path = os.path.join(out_dir, f"simlens_{i:05d}.jpg")
        sim.save(out_path)

        print(f"[{i+1}/{n}] Saved {out_path}")

    print(f"Done. Created {n} simulated lenses in {out_dir}")


if __name__ == "__main__":
    generate_simulated_lenses(n=1500)
