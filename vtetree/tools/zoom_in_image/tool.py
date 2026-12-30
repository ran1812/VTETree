import os
import re
from io import BytesIO

from PIL import Image
from qwen_vl_utils import fetch_image

from vtetree.tools.base import BaseTool


class Zoom_in_image_Tool(BaseTool):
    require_llm_engine = False

    def __init__(self, model_string=""):
        super().__init__(
            tool_name="Zoom_in_image_Tool",
            tool_description="A tool that can crop and zoom in an image.",
            tool_version="1.0.0",
            input_types={
                "box": "list of float - The coordinate in the bounding box of the position to zoom in. It should be in the format of [x1, y1, x2, y2] where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner of the bounding box. The coordinates should be the absolute value relative to the image size.",
                "image": "str - The path to the image file.",
                "original_size": "list of int - The original (width, height) of the provided image.",
            },
            output_type="dict - A single value dictionary for image path as {'box': [...], 'saved_image_path': ...}.The save path of the zoomed in image with the original bounding box.",
            demo_commands=[
                {
                    "command": 'execution = zoom_in_image.execute(box=[100, 200, 500, 600],image="path/to/image.png",original_size=[1000,800])',
                    "description": "Zoom the image on the given box.",
                },
            ],
            user_metadata={
                # "limitation": "You need to input the correct bounding box with the objects you desired for better performance. Make sure that you generate the bounding box with high confidence.",
                "more practice": "You can call it in more than one times in the same step with different coordinates to zoom in different positions."
                "You can decide the bounding box by your internal knowledge, especially when the detection tool cannot output the bounding box.",
                "plan_instruction": "You can directly call the tool on the original image without other information at step 1, and use your internal knowledge to decide the bounding box for zooming. \n You can seperate the image into small crops as subtask for calculation or statistics.",
                #'param_instruction': 'The width and height of the bounding box MUST be larger than {value} in the absolute value.',
                "multiple": True,
            },
        )

    def get_next_filename(self, folder_path, suffix=".png"):
        pattern = re.compile(r"^(.*)_zoom_(\d+)\.png$")
        max_c = -1
        latest_prefix = None

        for filename in os.listdir(folder_path):
            match = pattern.fullmatch(filename)
            if match:
                prefix = match.group(1)
                number = int(match.group(2))
                if number > max_c:
                    max_c = number
                    latest_prefix = prefix

        if latest_prefix is None:
            latest_prefix = "file"
            next_c = 0
        else:
            next_c = max_c + 1

        return next_c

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
        return [x1, y1, x2, y2]

    def encode_image(self, image_path):
        # 打开图像并resize
        image = Image.open(image_path).convert("RGB")  # 确保是RGB格式
        image = fetch_image({"image": image})  # 确保图像可以被访问
        buffered = BytesIO()
        image.save(buffered, format="JPEG")  # 可以根据需要选择 PNG/JPEG

        return buffered.getvalue()

    def save_detected_object(self, image, box, image_name):
        x, y, width, height = box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]
        w, h = image.size

        # limit the range of x and y
        x = min(max(0, x), 1)
        y = min(max(0, y), 1)
        x2 = min(max(0, x + width), 1)
        y2 = min(max(0, y + height), 1)

        object_image = image.crop((x * w, y * h, x2 * w, y2 * h))

        label = "zoom"
        index = self.get_next_filename(self.output_dir)
        filename = f"{image_name}_{label}_{index}.png"

        save_path = os.path.join(self.output_dir, filename)
        object_image.save(save_path)
        return save_path

    def save_detected_object_new(self, image, box, image_name):
        x1, y1, x2, y2 = (
            box[0] - box[2] / 2,
            box[1] - box[3] / 2,
            box[0] + box[2] / 2,
            box[1] + box[3] / 2,
        )
        w, h = image.size

        object_image = image.crop((x1, y1, x2, y2))

        label = "zoom"
        index = self.get_next_filename(self.output_dir)
        filename = f"{image_name}_{label}_{index}.png"

        save_path = os.path.join(self.output_dir, filename)
        object_image.save(save_path)
        return save_path

    def save_new(self, image, image_name):
        label = "zoom"
        index = self.get_next_filename(self.output_dir)
        filename = f"{image_name}_{label}_{index}.png"

        save_path = os.path.join(self.output_dir, filename)
        image.save(save_path)
        return save_path

    def execute(self, image, box, original_size):
        original_image = Image.open(image)

        image_name = os.path.splitext(os.path.basename(image))[0]
        input_width, input_height = original_size
        width, height = original_image.size
        x1, y1, x2, y2 = box
        x1 = int(x1 * width / input_width)
        y1 = int(y1 * height / input_height)
        x2 = int(x2 * width / input_width)
        y2 = int(y2 * height / input_height)
        cropped_image = original_image.crop((x1, y1, x2, y2))

        save_path = self.save_new(cropped_image, image_name)
        formatted_results = {"box": [x1, y1, x2, y2], "saved_image_path": save_path}
        return formatted_results

    def get_metadata(self):
        metadata = super().get_metadata()
        return metadata
