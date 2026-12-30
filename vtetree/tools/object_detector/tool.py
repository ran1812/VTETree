import os
import re

from gradio_client import Client, file
from PIL import Image

from vtetree.tools.base import BaseTool

GROUNDING_DINO_ADDRESS = os.getenv("GROUNDING_DINO_ADDRESS", "http://localhost:8081/")


class Object_Detector_Tool(BaseTool):
    def __init__(self, model_string=""):
        self.gd_client = Client(GROUNDING_DINO_ADDRESS)
        super().__init__(
            tool_name="Object_Detector_Tool",
            tool_description="A tool that detects objects in an image using the Grounding DINO model and saves individual object images. ",
            tool_version="1.0.0",
            input_types={
                "image": "str - The path to the image file.",
                "labels": "list - A list of object labels to detect.",
                "threshold": "float - The confidence threshold for detection (default: 0.35).",
            },
            output_type="list - A list of detected objects with their confidence scores, bounding boxes in the original image, and zoomed saved_image_paths for the detected objects.",
            demo_commands=[
                {
                    "command": 'execution = object_detector.execute(image="path/to/image.png", labels=["baseball", "basket"])',
                    "description": "Detect baseball and basket in an image, save the detected objects with default empty padding, and return their paths.",
                },
                {
                    "command": 'execution = object_detector.execute(image="path/to/image.png", labels=["car", "person"], threshold=0.35)',
                    "description": "Detect car and person in an image using the base model, save the detected objects with 15 pixels of empty padding, and return their paths.",
                },
            ],
            user_metadata={
                "limitation": "The model only accept the name of one object in a noun, such as 'bus', 'car', 'people'. Complex prompt require reasoning is not acceptable, such as 'fruit with vitamin','type of shop'.",
                "plan_instruction": "If the object is detected, you don't need to call the Zoom_in_image Tool. The zoomed image of the detected object is provided in the saved image paths in the output.",
                "param_instruction": "The input threshold is given with a default value of 0.35, which is suitable for most cases. Higher value may unacceptable since it will mask almost all probable objects.",
                "verify_instruction": "This tool may not detect all the objects you expected, especially when the object is small or occluded. You cannot conclude the absence of objects even the object is not detected.",
                "multiple": True,
            },
        )

    def get_next_filename(self, folder_path, image_name, label, suffix=".png"):
        pattern = re.compile(
            rf"^{re.escape(image_name)}_{re.escape(label)}_(\d+){re.escape(suffix)}$"
        )
        max_c = -1

        for filename in os.listdir(folder_path):
            match = pattern.fullmatch(filename)

            if match:
                number = int(match.group(1))
                if number > max_c:
                    max_c = number

        next_c = max_c + 1

        return next_c

    def overlay_images(
        self, background_img, overlay_img, alpha=0.3, bounding_box=[0, 0, 1, 1]
    ):
        bg_width, bg_height = background_img.size
        x = int(bounding_box[0] * bg_width)
        y = int(bounding_box[1] * bg_height)
        w = int(bounding_box[2] * bg_width)
        h = int(bounding_box[3] * bg_height)

        overlay_resized = overlay_img.resize((w, h), Image.Resampling.LANCZOS)

        overlay_with_alpha = overlay_resized.copy()
        overlay_with_alpha.putalpha(int(255 * alpha))
        new_img = Image.new("RGBA", background_img.size, (255, 255, 255, 255))
        new_img.paste(background_img, (0, 0))

        new_img.paste(overlay_with_alpha, (x, y, x + w, y + h), overlay_with_alpha)

        return new_img.convert("RGB")

    def xyxy_to_cxywh(self, box):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        return [cx, cy, w, h]

    def cxywh_to_xyxy(self, box):
        cx, cy, w, h = box
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)]

    def save_detected_object(self, image, box, image_name, label, index):
        x, y, width, height = box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]
        w, h = image.size

        # limit the range of x and y
        x = min(max(0, x), 1)
        y = min(max(0, y), 1)
        x2 = min(max(0, x + width), 1)
        y2 = min(max(0, y + height), 1)

        object_image = image.crop((x * w, y * h, x2 * w, y2 * h))

        filename = f"{image_name}_{label}_{index}.png"

        save_path = os.path.join(self.output_dir, filename)
        object_image.save(save_path)
        return save_path

    def execute(
        self,
        image,
        labels,
        threshold=0.35,
        max_retries=10,
        retry_delay=5,
        clear_cuda_cache=False,
    ):
        for attempt in range(max_retries):
            results = self.gd_client.predict(
                file(image), ", ".join(labels), threshold, threshold
            )
            formatted_results = []
            original_image = Image.open(image)
            image_name = os.path.splitext(os.path.basename(image))[0]
            Image.open(results[0])
            object_counts = {}
            os.makedirs(self.output_dir, exist_ok=True)

            for box, score, label in zip(
                results[1]["boxes"], results[1]["logits"], results[1]["phrases"]
            ):
                label = label.replace(" ", "_")
                w, h = original_image.size
                if w > 1000 and h > 1000:
                    if w * box[2] < 196:
                        box[2] = 196 / w
                    if h * box[3] < 196:
                        box[3] = 196 / h
                score = round(float(score), 2)

                object_counts[label] = object_counts.get(label, 0) + 1
                index = object_counts[label]
                index = self.get_next_filename(self.output_dir, image_name, label)
                save_path = self.save_detected_object(
                    original_image, box, image_name, label, index
                )

                formatted_results.append(
                    {
                        "label": label,
                        "confidence score": score,
                        "box": self.cxywh_to_xyxy(box),
                        "saved_image_path": save_path,
                    }
                )

            return formatted_results

        return []

    def get_metadata(self):
        metadata = super().get_metadata()
        return metadata
