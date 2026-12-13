"""Make labelled, paired views of the selected errors for human inspection."""
from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageOps

from data import center_crop


def make_sheets(output, image_dir):
    with (output / "audit_selection.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for offset in range(0, len(rows), 4):
        group = rows[offset:offset + 4]
        sheet = Image.new("RGB", (920, 285 * len(group)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(group):
            y = i * 285
            with Image.open(image_dir / (row["image_id"] + ".jpg")) as file:
                rgb = file.convert("RGB")
                original = ImageOps.contain(rgb, (300, 238))
                crop = center_crop(rgb)
            sheet.paste(original, (10, y+30))
            sheet.paste(crop, (335, y+30))
            draw.text((10,y+6), "Original photograph", fill="black")
            draw.text((335,y+6), "Classifier input before normalization", fill="black")
            for j, line in enumerate((row["image_id"], f"True breed: {row['truth']}",
                                       f"Predicted: {row['predicted']}", f"Species: {row['species']}",
                                       f"Confidence: {float(row['confidence']):.1%}")):
                draw.text((585, y+40+25*j),line,fill="black")
        sheet.save(output / f"audit_views_{offset//4 + 1:02}.jpg", quality=90)
