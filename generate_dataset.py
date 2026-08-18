"""
generate_dataset.py
--------------------
This script creates our own training images from scratch, since we don't
have an internet photo library to download from.

We draw simple shapes (circle, square, triangle) in different colors and
positions, and save each one as a small PNG image. Each image's filename
tells us its correct label — this becomes our labeled dataset, similar to
identifying what shape a CubeSat's onboard camera might see.
"""

import os
import random
from PIL import Image, ImageDraw

OUTPUT_DIR = "dataset"
IMAGE_SIZE = 64
SHAPES = ["circle", "square", "triangle"]
COLORS = {
    "red": (220, 50, 50),
    "green": (50, 180, 80),
    "blue": (50, 90, 220),
}
IMAGES_PER_COMBINATION = 15  # shapes x colors x this = total images

random.seed(42)

def draw_shape(shape, color):
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    # random size and position so images aren't all identical
    size = random.randint(30, 48)
    x = random.randint(5, IMAGE_SIZE - size - 5)
    y = random.randint(5, IMAGE_SIZE - size - 5)

    if shape == "circle":
        draw.ellipse([x, y, x + size, y + size], fill=color)
    elif shape == "square":
        draw.rectangle([x, y, x + size, y + size], fill=color)
    elif shape == "triangle":
        draw.polygon([
            (x + size // 2, y),
            (x, y + size),
            (x + size, y + size)
        ], fill=color)

    return img


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    count = 0
    rows = []

    for shape in SHAPES:
        for color_name, color_rgb in COLORS.items():
            for i in range(IMAGES_PER_COMBINATION):
                img = draw_shape(shape, color_rgb)
                filename = f"{shape}_{color_name}_{i}.png"
                filepath = os.path.join(OUTPUT_DIR, filename)
                img.save(filepath)
                rows.append((filename, shape, color_name))
                count += 1

    # save labels as csv
    import csv
    with open(os.path.join(OUTPUT_DIR, "labels.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "shape", "color"])
        writer.writerows(rows)

    print(f"Generated {count} training images in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
