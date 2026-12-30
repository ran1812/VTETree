import os
import time

import torch
from gradio_client import Client, file
from PIL import Image

from vtetree.tools.base import BaseTool

DEPTH_ANYTHING_ADDRESS = os.getenv("DEPTH_ANYTHING_ADDRESS", "http://localhost:8082/")


class Depth_Estimate_Tool(BaseTool):
    def __init__(self, model_string=""):
        self.da_client = Client(DEPTH_ANYTHING_ADDRESS)
        super().__init__(
            tool_name="Depth_Estimate_Tool",
            tool_description="A tool that estimate the relative depth in an image using the Depth Anything model. ",
            tool_version="1.0.0",
            input_types={
                "image": "str - The path to the image file.",
            },
            output_type="dict - A single value dictionary for image path as {'saved_image_path': ...}. The path to the output image file with pixel-level depth information. The lighter color (larger pixel value) in the circle means the point is closer to the camera.",
            demo_commands=[
                {
                    "command": 'execution = depth_estimate.execute(image="path/to/image.png")',
                    "description": "Estimate the relative depth in an image, save the detected pixel-level depth in the image and return their paths.  The lighter color in the circle means the point is closer to the camera.",
                },
            ],
            user_metadata={
                "plan_instruction": "The generated depth image is pure for depth and may mask the original visual details for target objects in the image. It's better to use the python function to analyze it, such as combining the original image and the depth image for better visualization, or extracting the pixel value in the depth image for comparison. This tool can only generate a coarse depth map within a single image, so you can compare which region is closer or farther from the camera. It cannot compare depth between different images, and cannot use to determine the spatial relationship.",
                "limitation": "The model cannot directly identify the pixel of the circle in the model, so you need to compare the original image and the depth image, to identify the depth comparison. ",
                "multiple": False,
            },
        )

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

    def save_depth_image(self, image_name, output_image, original_image):
        filename = f"{image_name}_depth.png"
        overlayed_image = self.overlay_images(output_image, original_image, alpha=0.0)
        os.makedirs(self.output_dir, exist_ok=True)
        save_path = os.path.join(self.output_dir, filename)

        overlayed_image = overlayed_image.convert("L")
        overlayed_image.save(save_path)
        return save_path

    def execute(self, image, max_retries=10, retry_delay=5, clear_cuda_cache=False):
        for attempt in range(max_retries):
            try:
                formatted_results = []
                original_image = Image.open(image)
                image_name = os.path.splitext(os.path.basename(image))[0]

                outputs = self.da_client.predict(file(image))
                output_image = Image.open(outputs)

                save_path = self.save_depth_image(
                    image_name, output_image, original_image
                )

                formatted_results = {"saved_image_path": save_path}

                return formatted_results

            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    if clear_cuda_cache:
                        torch.cuda.empty_cache()
                    else:
                        pass
                    time.sleep(retry_delay)
                    continue
                else:
                    break
            except Exception:
                break

        return []

    def get_metadata(self):
        metadata = super().get_metadata()
        return metadata
