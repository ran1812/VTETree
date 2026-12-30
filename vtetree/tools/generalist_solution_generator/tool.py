import base64
import io
import os
from io import BytesIO

from PIL import Image
from qwen_vl_utils import fetch_image, process_vision_info
from transformers import AutoProcessor

from vtetree.engine.factory import create_llm_engine
from vtetree.tools.base import BaseTool


def resize_image_by_factor(img, factor=1):
    w, h = img.size
    new_w, new_h = int(w * factor), int(h * factor)
    img = img.resize((new_w, new_h))
    return img


def encode_image_to_base64(img, target_size=-1, fmt="PNG"):
    # else, will set the max_size ot (target_size, target_size)
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    if target_size > 0:
        img.thumbnail((target_size, target_size))
    img_buffer = io.BytesIO()
    img.save(img_buffer, format=fmt)
    image_data = img_buffer.getvalue()
    ret = base64.b64encode(image_data).decode("utf-8")
    max_size = os.environ.get("VLMEVAL_MAX_IMAGE_SIZE", 1e6)
    min_edge = os.environ.get("VLMEVAL_MIN_IMAGE_EDGE", 1e2)
    max_size = int(max_size)
    min_edge = int(min_edge)

    if min(img.size) < min_edge:
        factor = min_edge / min(img.size)
        image_new = resize_image_by_factor(img, factor)
        img_buffer = io.BytesIO()
        image_new.save(img_buffer, format=fmt)
        image_data = img_buffer.getvalue()
        ret = base64.b64encode(image_data).decode("utf-8")

    factor = 1
    while len(ret) > max_size:
        factor *= 0.7  # Half Pixels Per Resize, approximately
        image_new = resize_image_by_factor(img, factor)
        img_buffer = io.BytesIO()
        image_new.save(img_buffer, format=fmt)
        image_data = img_buffer.getvalue()
        ret = base64.b64encode(image_data).decode("utf-8")

    if factor < 1:
        new_w, new_h = image_new.size

    return ret


def pil_image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    # 把 Pillow Image 写入内存
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    buffer.seek(0)

    # 转成 base64
    img_str = base64.b64encode(buffer.read()).decode("utf-8")
    return img_str


class Generalist_Solution_Generator_Tool(BaseTool):
    require_llm_engine = True

    def __init__(self, model_string="vllm-Qwen/Qwen2.5-VL-32B-Instruct"):
        super().__init__(
            tool_name="Generalist_Solution_Generator_Tool",
            tool_description="A generalized tool that takes query from the user as prompt, and answers the query in the prompt. It can also accept an image. ",
            tool_version="1.0.0",
            input_types={
                "prompt": "str - The prompt that includes query from the user to guide the agent to generate response (Examples: 'Describe this image in detail').",
                "images": "list of str - The path to the image files in list (default: None).",
            },
            output_type="str - The generated response to the original query prompt",
            demo_commands=[
                {
                    "command": 'execution = generalist_solution_generator.execute(prompt="Please answer the question: xxxxx.")',
                    "description": "Generate a short answer for the question.",
                },
                {
                    "command": 'execution = generalist_solution_generator.execute(prompt="Explain the scene in two different images.", images=["path/to/image1.png","path/to/image2.png"])',
                    "description": "Generate a caption focusing on two different images.",
                },
                {
                    "command": 'execution = generalist_solution_generator.execute(prompt="Is the number of tiny objects that are behind the small metal jet less than the number of tiny things left of the tiny sedan?", images=["path/to/image2.png"])',
                    "description": "Answer a question step by step given the image.",
                },
            ],
            user_metadata={
                "plan_instruction": "Call this tool to interpret or compare the visual artifacts already generated. It can only generate text, and cannot generate images for further analysis.",
                "param_instruction": "If you want to analyze images, you need to provide the image paths in a list format. The images provided to you will not be automatically provide to the tool unless you specify in the images. \nRemember, the question provided to you will not be automatically provide to the tool, so you must handwrite it in the prompt for sufficient information.",
                "limitation": "The Generalist_Solution_Generator_Tool may provide hallucinated or incorrect responses.",
                "best_practice": "Use the Generalist_Solution_Generator_Tool for general queries or tasks that don't require specialized knowledge or specific tools in the toolbox. For optimal results:\n\n"
                "1) Provide clear, specific prompts.\n"
                "2) Use it to answer the original query through step by step reasoning for tasks without complex or multi-step reasoning.\n"
                "3) For complex queries, break them down into subtasks and use the tool multiple times.\n"
                "4) Use it after all other relevant specialized tools are used and none od them return useful outputs .\n"
                "5) Verify important information from its responses.\n",
                "multiple": False,
            },
        )
        self.model_string = model_string
        self.max_pixels = 1280 * 28 * 28
        self.final_pixels = 4096 * 28 * 28
        self.high_processor = AutoProcessor.from_pretrained(
            os.getenv("VTETREE_PROCESSOR", "Qwen/Qwen2.5-VL-7B-Instruct"),
            min_pixels=self.max_pixels,
        )

    def encode_image(self, image_path):
        # 打开图像并resize
        image = Image.open(image_path).convert("RGB")  # 确保是RGB格式
        image = fetch_image({"image": image})  # 确保图像可以被访问
        buffered = BytesIO()
        image.save(buffered, format="JPEG")  # 可以根据需要选择 PNG/JPEG

        return buffered.getvalue()

    def get_image_info_final(self, image_path):
        tmp_message = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path,
                    }
                ],
            }
        ]
        image_inputs, video_inputs = process_vision_info(tmp_message)
        text = self.high_processor.apply_chat_template(
            tmp_message, tokenize=False, add_generation_prompt=True
        )
        inputs = self.high_processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        input_height = inputs["image_grid_thw"][0][1] * 14
        input_width = inputs["image_grid_thw"][0][2] * 14
        image_info = {
            "image_path": image_path,
            "width": input_width.item(),
            "height": input_height.item(),
        }

        return image_info

    def execute(self, prompt, images=None):
        multimodal = True if images else False
        llm_engine = create_llm_engine(
            model_string=self.model_string, is_multimodal=multimodal
        )

        try:
            input_data = []
            if multimodal:
                for image in images:
                    if not os.path.isfile(image):
                        return "Error: Invalid image file path."
                    try:
                        tmp = self.get_image_info_final(image)
                        img = Image.open(tmp["image_path"])

                        base64_image = encode_image_to_base64(img)  # base64 encoding.
                        input_data.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                },
                            }
                        )
                    except Exception as e:
                        return f"Error reading image file: {str(e)}"
                input_data.append({"type": "text", "text": prompt})
                response = llm_engine(input_data)
            else:
                input_data.append({"type": "text", "text": prompt})
                response = llm_engine(input_data)
            return response
        except Exception as e:
            return f"Error generating response: {str(e)}"

    def get_metadata(self):
        metadata = super().get_metadata()
        return metadata
