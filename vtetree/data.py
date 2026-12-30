"""Each sample has one request.json and its own input images."""

import json
from pathlib import Path

from natsort import natsorted
from PIL import Image


def load_examples(directory):
    samples = []
    for path in natsorted(Path(directory).glob("*/request.json"), key=str):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["query"] = row["query"].split("'>")[-1].strip()
        if not row["query"] or not isinstance(row["images"], list) or not row["images"]:
            raise ValueError(f"Missing query or images in {path}")
        images = []
        for filename in row["images"]:
            image = path.parent / Path(filename).name
            with Image.open(image) as source:
                source.verify()
            images.append(str(image))
        row["images"] = images
        row["sample_id"] = path.parent.name
        samples.append(row)
    if not samples:
        raise FileNotFoundError(f"No */request.json under {directory}")
    return samples
