import ast
import base64
import copy
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from vtetree.engine.factory import create_llm_engine


def resize_image_by_factor(img, factor=1):
    w, h = img.size
    new_w, new_h = int(w * factor), int(h * factor)
    img = img.resize((new_w, new_h))
    return img


def encode_image_to_base64(img, target_size=-1, fmt="JPEG"):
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
        factor *= 0.5  # Half Pixels Per Resize, approximately
        image_new = resize_image_by_factor(img, factor)
        img_buffer = io.BytesIO()
        image_new.save(img_buffer, format=fmt)
        image_data = img_buffer.getvalue()
        ret = base64.b64encode(image_data).decode("utf-8")

    if factor < 1:
        new_w, new_h = image_new.size

    return ret


def safe_json_dumps(obj):
    """通用的JSON序列化函数，可安全处理numpy类型等"""

    def convert(o):
        if isinstance(o, np.generic):  # 处理 np.int64, np.float32 等
            return o.item()
        elif isinstance(o, np.ndarray):  # 处理 np.array
            return o.tolist()
        elif isinstance(o, bytes):  # 处理 bytes
            return o.decode("utf-8", errors="ignore")
        elif isinstance(o, (set, tuple)):  # 处理 set/tuple
            return list(o)
        elif isinstance(o, dict):
            return {k: convert(v) for k, v in o.items()}
        elif isinstance(o, list):
            return [convert(v) for v in o]
        else:
            return o

    return json.dumps(convert(obj), ensure_ascii=False, indent=2)


def iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1g, y1g, x2g, y2g = box2

    # 交集坐标
    xi1, yi1 = max(x1, x1g), max(y1, y1g)
    xi2, yi2 = min(x2, x2g), min(y2, y2g)
    inter_w, inter_h = max(0, xi2 - xi1), max(0, yi2 - yi1)
    inter = inter_w * inter_h

    # 并集面积
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2g - x1g) * (y2g - y1g)
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


# 基于 IoU 的聚类函数
def cluster_by_iou(results, iou_threshold=0.5):
    boxes = [r["result"]["box"] for r in results]
    n = len(boxes)
    clusters = []
    assigned = [False] * n

    for i in range(n):
        if assigned[i]:
            continue

        cluster = [i]
        assigned[i] = True

        for j in range(i + 1, n):
            if assigned[j]:
                continue
            if iou(boxes[i], boxes[j]) > iou_threshold:
                cluster.append(j)
                assigned[j] = True

        clusters.append(cluster)
    return clusters


def pil_image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    # 把 Pillow Image 写入内存
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    buffer.seek(0)

    # 转成 base64
    img_str = base64.b64encode(buffer.read()).decode("utf-8")
    return img_str


def get_label_color(label, color_map, palette):
    """返回某个label对应的颜色；如果不存在则分配新颜色"""
    if label not in color_map:
        color_map[label] = tuple(
            int(255 * c) for c in palette[len(color_map) % len(palette)][:3]
        )
    return color_map[label]


palette = plt.cm.tab10.colors
font = ImageFont.load_default()


def draw_conclusion(images, action, final_actions, root, label_colors={}):
    images_name = images
    images = [Image.open(image).convert("RGB") for image in images]

    length = len(action)
    action = action + final_actions
    for k, det in enumerate(action):
        image_path = None
        match = re.search(r'image\s*=\s*["\'](.*?)["\']', det["command"])
        if match:
            image_path = match.group(1)
        else:
            continue

        if image_path not in images_name:
            continue  # 或 raise warning

        if image_path in images_name:
            image = images[images_name.index(image_path)]
        w, h = image.size
        draw = ImageDraw.Draw(image)

        det = det["result"]
        if k < length:
            label = det["label"]
        if k >= length:
            label = det["group_label"] if "group_label" in det else det["label"]

        det["confidence score"]
        x1, y1, x2, y2 = det["box"]
        x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h

        color = get_label_color(label, label_colors, palette)

        # 绘制矩形框
        draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=color, width=3)

        # 绘制文字背景 + 标签
        text = f"{label}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([x1, y1 - text_h - 4, x1 + text_w + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - text_h - 2), text, fill=(255, 255, 255), font=font)

    for item_idx, image in enumerate(images):
        image.save(os.path.join(root, f"annotated_pillow_{item_idx}.jpg"))

    ret = []
    for item_idx in range(len(images)):
        ret.append(
            {
                "index": item_idx + k + 1,
                "result": {
                    "saved_image_path": os.path.join(
                        root, f"annotated_pillow_{item_idx}.jpg"
                    )
                },
                "analysis": f"This is the annotated image for all bounding boxes on the original image {item_idx}.",
            }
        )
    return ret


def draw_conclusion_new(images, action, root, label_colors={}):
    images_name = images
    images = [Image.open(image).convert("RGB") for image in images]

    tot = action[-1]["index"]
    for k, det in enumerate(action):
        image_path = None
        match = re.search(r'image\s*=\s*["\'](.*?)["\']', det["command"])
        if match:
            image_path = match.group(1)
        else:
            continue

        if image_path not in images_name:
            continue  # 或 raise warning

        if image_path in images_name:
            image = images[images_name.index(image_path)]
        w, h = image.size
        draw = ImageDraw.Draw(image)

        det = det["result"]
        label = det["group_label"] if "group_label" in det else det["label"]

        det["confidence score"]
        x1, y1, x2, y2 = det["box"]
        x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h

        color = get_label_color(label, label_colors, palette)

        # 绘制矩形框
        draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=color, width=3)

        # 绘制文字背景 + 标签
        text = f"{label}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([x1, y1 - text_h - 4, x1 + text_w + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - text_h - 2), text, fill=(255, 255, 255), font=font)

    for item_idx, image in enumerate(images):
        image.save(os.path.join(root, f"annotated_pillow_{item_idx}.jpg"))

    ret = []
    for item_idx in range(len(images)):
        ret.append(
            {
                "index": item_idx + tot + 1,
                "result": {
                    "saved_image_path": os.path.join(
                        root, f"annotated_pillow_{item_idx}.jpg"
                    )
                },
                "analysis": f"This is the annotated image for all bounding boxes on the original image {item_idx}.",
            }
        )
    return ret


class Planner:
    def __init__(
        self,
        llm_engine_name: str,
        toolbox_metadata: dict = None,
        available_tools: List = None,
        verbose: bool = False,
    ):
        self.llm_engine_name = llm_engine_name
        self.llm_engine_mm = create_llm_engine(
            model_string=llm_engine_name, is_multimodal=True
        )
        self.llm_engine = create_llm_engine(
            model_string=llm_engine_name, is_multimodal=False
        )
        self.toolbox_metadata = toolbox_metadata if toolbox_metadata is not None else {}
        self.available_tools = available_tools if available_tools is not None else []
        self.verbose = verbose
        self.min_pixels = 4 * 28 * 28
        self.max_pixels = 256 * 28 * 28
        self.large_pixels = 1280 * 28 * 28
        self.final_pixels = 4096 * 28 * 28
        self.processor = AutoProcessor.from_pretrained(
            os.getenv("VTETREE_PROCESSOR", "Qwen/Qwen2.5-VL-7B-Instruct"),
            min_pixels=self.min_pixels,
            max_pixels=self.final_pixels,
        )
        self.high_processor = AutoProcessor.from_pretrained(
            os.getenv("VTETREE_PROCESSOR", "Qwen/Qwen2.5-VL-7B-Instruct"),
            min_pixels=self.max_pixels,
            max_pixels=self.final_pixels,
        )
        self.ori_processor = AutoProcessor.from_pretrained(
            os.getenv("VTETREE_PROCESSOR", "Qwen/Qwen2.5-VL-7B-Instruct"),
            min_pixels=self.large_pixels,
        )
        self.image_info_dict = {}

    def get_image_info(self, image_path: str) -> Dict[str, Any]:
        image_info = {}
        if image_path and os.path.isfile(image_path):
            image_info["image_path"] = image_path
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                image_info.update({"width": width, "height": height})
            except Exception:
                pass
        return image_info

    def get_image_info_qwen(self, image_path: str) -> Dict[str, Any]:
        if (image_path, "ori") in self.image_info_dict:
            return copy.deepcopy(self.image_info_dict[(image_path, "ori")])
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
        text = self.processor.apply_chat_template(
            tmp_message, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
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
        self.image_info_dict[(image_path, "ori")] = image_info
        return copy.deepcopy(image_info)

    def get_image_info_final(self, image_path: str) -> Dict[str, Any]:
        if (image_path, "high") in self.image_info_dict:
            return self.image_info_dict[(image_path, "high")]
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
        self.image_info_dict[(image_path, "high")] = image_info
        return image_info

    def get_image_info_origin(self, image_path: str) -> Dict[str, Any]:
        if (image_path, "large") in self.image_info_dict:
            return self.image_info_dict[(image_path, "large")]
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
        text = self.ori_processor.apply_chat_template(
            tmp_message, tokenize=False, add_generation_prompt=True
        )
        inputs = self.ori_processor(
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
        self.image_info_dict[(image_path, "large")] = image_info
        return image_info

    def generate_base_response(
        self, question: str, image: str, max_tokens: str = 4000
    ) -> str:
        image_infos = [self.get_image_info_qwen(i) for i in image]

        content = []

        if image_infos:
            for image_info in image_infos:
                tmp = Image.open(image_info["image_path"])
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}",
                            "detail": "high",
                        },
                    }
                )
        content.append(
            {
                "type": "text",
                "text": question
                + "Please Analyze the image step by step, output your thought process and select the correct answer from the options above.",
            }
        )

        self.base_response = self.llm_engine_mm(content, max_tokens=max_tokens)

        return self.base_response

    def generate_plan_tree(self, question: str, image: list) -> str:
        image_infos = [self.get_image_info_qwen(i) for i in image]
        plan_instructions = {
            d: self.toolbox_metadata[d]["user_metadata"]["plan_instruction"]
            for d in self.toolbox_metadata
            if "plan_instruction" in self.toolbox_metadata[d]["user_metadata"]
        }

        keys_to_keep = ["tool_name", "tool_description", "input_types", "output_type"]
        filtered_toolbox_metadata = [
            {
                k: self.toolbox_metadata[d][k]
                for k in keys_to_keep
                if k in self.toolbox_metadata[d]
            }
            for d in self.toolbox_metadata
        ]

        query_prompt = f"""
Solve the following problem step by step. First, write 2–4 high-quality plans that obey every rule listed below.

Question: {question}
Image: {image_infos}

Available tools: {self.available_tools}
Metadata for the tools: {filtered_toolbox_metadata}

Specific instructions for tools:
{plan_instructions}

For each step in your plan, it should start with Step x: <sub_goal>, together with the Action: <Tool_Name> drawn from Available tools.
You need 3 distinct, high-quality plans. We will merge your plans into a single image‑centric execution tree rooted at the original image.
Duplicate-step prohibition across plans: once a particular (Action, Input image) pair is used in Step 1 of any plan, it may not reappear as Step 1 in any subsequent plan. Different initial tools or different input nodes are required for the remaining plans. If you don't have any tool to call, you can stop generate new plan.
If you need a specific tool, describe its one-line call in that step. For general image processing (annotation, cropping, blending, etc.), choose Python_Code_Generator_Tool and describe the intended code.

Why generate different plans:
Each step’s action creates or selects a concrete image artifact (e.g., original image, zoom crop, detection crop, depth map), and each node in the tree corresponds to such an image. Different plans provide alternative first‑step actions and complementary branches; during execution, branches may share nodes and exchange results. The executor will traverse this tree, reuse helpful nodes across paths, and combine branches to reach a final answer.


Format restrictions (strict):
- Prefix each path with `### PLAN n:` (n starts from 1).
- Separate steps with a line containing exactly `----`.
- Separate paths with a line containing exactly `====`.
- Each step must include exactly these three lines, other lines including the command/parameters/call of tools are strictly forbidden:
  Step k: <sub_goal description> 
  [Input image: <only use canonical node identifiers: `original images` for the all input images, or `generated images from Plan x Step y` for derived artifacts. If a node internally contains multiple pictures, still reference it by its single identifier; never invent names such as `image 2`, `candidate 3`, etc.'>]
  Action: <Tool_Name>
"""
        content = []

        if image_infos:
            for image_info in image_infos:
                tmp = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )
        content.append({"type": "text", "text": query_prompt})
        original_plan = self.llm_engine_mm(content)
        return original_plan

    def select_step(self, question, image, candidate_steps, k):
        image_infos = [self.get_image_info_qwen(i) for i in image]
        plan_instructions = {
            d: self.toolbox_metadata[d]["user_metadata"]["plan_instruction"]
            for d in self.toolbox_metadata
            if "plan_instruction" in self.toolbox_metadata[d]["user_metadata"]
        }

        keys_to_keep = ["tool_name", "tool_description", "input_types", "output_type"]
        filtered_toolbox_metadata = [
            {
                k: self.toolbox_metadata[d][k]
                for k in keys_to_keep
                if k in self.toolbox_metadata[d]
            }
            for d in self.toolbox_metadata
        ]
        new_prompt = f"""
Metadata for the tools: {filtered_toolbox_metadata}
Specific instructions for tools:
{plan_instructions}

Question: {question}
candidate steps: {candidate_steps}
Please sort the candidate steps by their relevance to the question and their probability to solve the problem.
For questions relevant to object attribution or counting, prefer steps involving object detection.
For questions relevant to reasoning or math problem solving, prefer steps involving generalist solution generator.
Answer format: 
Results: [...] (example,plan index only (1,2,3,...) in list)
        """
        content = []
        if image_infos:
            for image_info in image_infos:
                tmp = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        content.append({"type": "text", "text": new_prompt})

        final = self.llm_engine_mm(content)

        try:
            ans = ast.literal_eval(
                final.split("Results:")[-1].strip().split("\n")[0].strip()
            )
        except Exception:
            ans = [1]
        if not isinstance(ans, list):
            ans = [1]
        if not ans or not isinstance(ans[0], int) or not 1 <= ans[0] <= k:
            ans = [1]

        return ans

    def generate_candidate_command_more(
        self,
        question: str,
        image: str,
        sub_goal: str,
        tool_name: str,
        path_images: list,
        memory_text: str,
        step_count: int,
        max_step_count: int,
        root_cache_dir: str,
    ) -> str:
        image_infos = [self.get_image_info_qwen(i) for i in image]
        path_image_infos = [
            self.get_image_info_qwen(img_path) for img_path, k in path_images
        ]

        param_instruction = {
            d: self.toolbox_metadata[d]["user_metadata"]["param_instruction"]
            for d in self.toolbox_metadata
            if "param_instruction" in self.toolbox_metadata[d]["user_metadata"]
        }
        {
            d: self.toolbox_metadata[d]["user_metadata"]["multiple"]
            for d in self.toolbox_metadata
            if "multiple" in self.toolbox_metadata[d]["user_metadata"]
        }

        keys_to_keep = [
            "tool_name",
            "tool_description",
            "input_types",
            "output_type",
            "demo_commands",
        ]
        filtered_toolbox_metadata = {
            k: self.toolbox_metadata[tool_name][k]
            for k in keys_to_keep
            if k in self.toolbox_metadata[tool_name]
        }

        claim_of_difference = {
            "Zoom_in_image_Tool": "In this tool, you should create different crops focus on totally different areas (IoU < 0.1). If the sub_goal references multiple targets, each should get its own crop in different command.",
            "Object_Detector_Tool": "You must ensure that each of the five commands selects a different target to detect.",
            "Generalist_Solution_Generator_Tool": "In this tool, you should try to generate the answer use different prompts.",
        }

        diversity_prompt = (
            f"For diversity, you need to generate at least five different commands to help you solve the problem. You should sort it based on the probability to solve the problem from high to low. \n{claim_of_difference[tool_name]}"
            if tool_name in claim_of_difference
            else " "
        )
        if tool_name == "Generalist_Solution_Generator_Tool":
            diversity_prompt = f"For diversity, you need to generate at least three different commands to help you solve the problem. You should sort it based on the probability to solve the problem from high to low. \n{claim_of_difference[tool_name]}"

        input_param_instruction = (
            "Specific instructions for parameters in command:\n"
            + param_instruction[tool_name]
            if tool_name in param_instruction
            else None
        )
        (claim_of_difference[tool_name] if tool_name in claim_of_difference else None)
        response_format = (
            "Command 1:\n```python\n...\n```"
            if diversity_prompt == " "
            else "Command 1:\n```python\n...\n```\nCommand 2:\n```python\n...\n```\n..."
        )

        if memory_text != "":
            inner = f"\nHere are some useful textual memory to help you generate relevant parameters in the command:\n{memory_text}\n"
        else:
            inner = ""
        if tool_name == "Python_Code_Generator_Tool":
            input_codes = "# input codes\n"
            for k, i in enumerate(image_infos):
                i["variable_name"] = f"image_{k + 1}"
                if "Qwen" in self.llm_engine_name:
                    input_codes += f"image_{k + 1} = Image.open('{i['image_path']}').resize(({i['width']},{i['height']}), Image.LANCZOS)\n"
                else:
                    input_codes += f"image_{k + 1} = Image.open('{i['image_path']}')\n"

        elif tool_name == "Generalist_Solution_Generator_Tool":
            input_codes = "# input codes\n"
            input_codes += f"question = '''{question}'''\n"

        query_prompt = f"""
For the given step, please determine the some possible execution commands.
Context:
Query: {question}

Image: {image_infos}

Sub_goal: {sub_goal}
Tool name: {tool_name}
{f"Metadata for this tool: {filtered_toolbox_metadata}" if tool_name != "Python_Code_Generator_Tool" else "Remember, the code generated wiil be directly executed, so do not write any Example value, use the value directly for the images."}

{input_param_instruction if input_param_instruction is not None else ""}

Please generate the command for specific command by considering the sub_goal and tool_name for the current step.
Remember, all the tool can be used more than once in one step. You may use any valid Python code in combination with the tool execution command. This includes external libraries (e.g., Pillow, OpenCV) as well as standard Python constructs (e.g., if statements, for loops, built-in functions).
{diversity_prompt}
All the python codes should be wrapped by ``` as a target. All the command to call the specific tool should in the format of 'execution = ...' and follow the demo_commands in the metadata.
{f"Please end the generated python code as 'execution = ...', and put all the return information into the execution variable in dict, string or list of dicts format (list of list is not acceptable). The image has been input into the python context in the below input codes, so you don't need to write it again. If you want to return images, please first save it under the path {root_cache_dir} and return it in list format. The list is in the format of [{{'saved_image_path':...}},...] for all images." if tool_name == "Python_Code_Generator_Tool" else ""}
{inner}
Response Format:
{response_format}{input_codes if tool_name == "Python_Code_Generator_Tool" else ""}
"""

        content = []
        for image_info in image_infos:
            if image_info:
                tmp = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        if path_image_infos:
            for img_info in path_image_infos:
                tmp = Image.open(img_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (img_info["width"], img_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append(
                    {
                        "type": "text",
                        "text": f"generated image in previous step, at path {img_info['image_path']}",
                    }
                )
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        content.append({"type": "text", "text": query_prompt})
        commands = self.llm_engine_mm(content)

        # Python fences define executable candidates; headings are presentation only.
        # Supports "Command 1:", "Command 1 (description):", or no headings.
        snippets = re.findall(
            r"```(?:python|py)[ \t]*\r?\n(.*?)```", commands, re.DOTALL | re.IGNORECASE
        )
        subgoal_blocks = ["```python\n" + snippet + "\n```" for snippet in snippets]
        if not subgoal_blocks:
            print(
                "COMMAND_PARSE_WARNING: no Python code fences; no tool commands executed",
                flush=True,
            )
        result = []
        name_list = []
        for subgoal_idx, block in enumerate(subgoal_blocks):
            code_blocks = re.findall(r"```python\s*(.*?)\s*```", block, re.DOTALL)
            for cmd_idx, code in enumerate(code_blocks):
                code = code.strip()
                replacement = f"result_{subgoal_idx}_{cmd_idx}"
                name_list.append(replacement)
                code = re.sub(r"execution", replacement, code, flags=re.MULTILINE)
                code = code.replace(
                    tool_name + ".execute",
                    tool_name.split("_Tool")[0].lower() + ".execute",
                )
                code = code.replace(
                    tool_name.lower() + ".execute",
                    tool_name.split("_Tool")[0].lower() + ".execute",
                )
                alias = tool_name.split("_Tool")[0].lower()
                code = code.replace(alias + "_Tool.execute", alias + ".execute")

                if "generalist_generator_tool" in code:
                    code = code.replace(
                        "generalist_generator_tool", "generalist_solution_generator"
                    )
                if (
                    "images=" not in code
                    and tool_name == "Generalist_Solution_Generator_Tool"
                ):
                    # 判断是不是函数调用
                    if "(" in code and ")" in code:
                        insert_pos = code.find("(") + 1
                        lst = [image_info["image_path"] for image_info in image_infos]
                        code = (
                            code[:insert_pos]
                            + f"images={str(lst)}, "
                            + code[insert_pos:]
                        )

                if (
                    "images=" in code
                    and tool_name == "Generalist_Solution_Generator_Tool"
                ):
                    # 从 image_infos 提取路径列表
                    lst = [image_info["image_path"] for image_info in image_infos]

                    # 找出 images=[ 的起始和结束位置
                    start = code.find("images=[")
                    if start != -1:
                        # 找到对应的右方括号 ]
                        end = code.find("]", start)
                        if end != -1:
                            # 取出中间的已有内容
                            current_content = code[
                                start + len("images=[") : end
                            ].strip()
                            # 判断是否已包含全部路径
                            if not all(path in current_content for path in lst):
                                # 若未包含，则在末尾前插入缺失路径
                                insert_pos = end
                                add_str = ", " if current_content else ""
                                add_str += ", ".join(
                                    [repr(p) for p in lst if p not in current_content]
                                )
                                code = code[:insert_pos] + add_str + code[insert_pos:]

                if (
                    code.find(replacement) != -1
                    and code.find(f"{replacement} =") == -1
                    and code.find(f"{replacement}=") == -1
                ):
                    continue

                if tool_name == "Python_Code_Generator_Tool":
                    code = input_codes + code
                    result.append(code)
                if tool_name != "Python_Code_Generator_Tool":
                    # Parse Python syntax; avoid exponential backtracking on comments/parentheses.
                    try:
                        parsed = ast.parse(code)
                        for statement in parsed.body:
                            value = (
                                statement.value
                                if isinstance(
                                    statement, (ast.Assign, ast.Expr, ast.AnnAssign)
                                )
                                else None
                            )
                            if (
                                isinstance(value, ast.Call)
                                and isinstance(value.func, ast.Attribute)
                                and value.func.attr == "execute"
                            ):
                                code = ast.get_source_segment(code, statement) or code
                                break
                    except SyntaxError:
                        pass  # The executor reports invalid generated Python normally.

                    result.append(code)

        return result, name_list

    def verificate_context_single(
        self,
        question: str,
        image: str,
        name_list: list,
        globals: dict,
        sub_goal: str,
        tool_name,
        code_blocks,
        current_node,
        parallel_verification: bool = False,
        verification_max_workers: int = 8,
    ) -> Any:
        paths = []
        all_results = []
        for param_idx, i in enumerate(name_list):
            result = globals[i]
            code_blocks[param_idx]

            if isinstance(result, list):
                paths_unit = []
                results_unit = []
                for i in result:
                    if isinstance(i, dict) and "saved_image_path" in i:
                        paths_unit.append(i["saved_image_path"])
                        {k: i[k] for k in ["saved_image_path"] if k in i}
                        results_unit.append(
                            f"Tool calling step {param_idx}:\nTool name: {tool_name}\nSub_goal: {sub_goal}"
                        )
                paths.append(paths_unit)
                all_results.append(results_unit)
            elif isinstance(result, dict) and "saved_image_path" in result:
                paths.append(result["saved_image_path"])
                {k: i[k] for k in ["saved_image_path"] if k in i}
                all_results.append(
                    f"Tool calling step {param_idx}:\nTool name: {tool_name}\nSub_goal: {sub_goal}\nResult:{result}"
                )
            else:
                all_results.append(
                    f"Tool calling step {param_idx}:\nTool name: {tool_name}\nSub_goal: {sub_goal}\nResult:{result}"
                )

        if len(paths) > 0:
            if isinstance(paths[0], list):
                paths_image_info = [
                    [self.get_image_info_final(item) for item in sublist]
                    for sublist in paths
                ]
            else:
                paths_image_info = [self.get_image_info_final(tmp) for tmp in paths]
        else:
            paths_image_info = None

        prompt_memory_verification = """
Task: You are evaluating whether each provided result (usually an image or text) keeps useful evidence for solving the question. 

Context:
Question: {question}

{all_result}

Evaluation guide:
1. If the image (or result) clearly preserves the region, object, or annotation referenced in the current sub-goal, treat it as helpful — even if it does not contain all targets in the sub-goal and some of the other targets are not visible in the image.
2. The goal is to accumulate useful observations for later steps (e.g., detailed inspection, comparison, measurement). As long as the result keeps or enhances information needed for those steps, mark it helpful.
3. A result is unhelpful only if it is **completely irrelevant**, i.e., none of the mentioned targets, regions, or textual clues appear, and it offers no useful information for later reasoning. 
4. For existence-related sub-goals, If at least one of the target objects (or their relevant regions) is visibly, mark it helpful. If the result only confirms that they are absent or not visible, mark it unhelpful.  
5. If the sub_goal contains two or more objects, and the image only contain one of them, it still must be seen as helpful. Note that each time you will receive and judge only one result, but other results will in later sequence for conclusion.

Response Format:
### Analysis: <Provide a concise, factual analysis of what is visible or contained in the result, describing whether it includes relevant elements. Avoid speculation about correctness or self-criticism.>
### Conclusion: helpful/unhelpful
"""

        def _judge_content(content_for_call):
            try:
                result = self.llm_engine_mm(content_for_call)
                if not isinstance(result, str):
                    raise TypeError(
                        f"Verifier returned {type(result).__name__}, expected text"
                    )
                return result
            except Exception as exc:
                # An unavailable judgment is not accepted evidence. Continue other candidates.
                event = {
                    "question": question,
                    "tool": tool_name,
                    "sub_goal": sub_goal,
                    "error_type": type(exc).__name__,
                    "action": "skip_this_evidence",
                    "time": time.time(),
                }
                with open(
                    Path(self.root_cache_dir) / "verifier_errors.jsonl", "a"
                ) as event_file:
                    event_file.write(json.dumps(event, ensure_ascii=False) + "\n")
                print(
                    f"VERIFIER_EVIDENCE_SKIPPED type={type(exc).__name__}", flush=True
                )
                return None

        content = []
        stop_verifications = []

        if parallel_verification:
            max_workers = max(1, int(verification_max_workers or 1))
            if paths_image_info:
                if isinstance(paths_image_info[0], list):
                    stop_verifications = [
                        [None for _ in paths_list] for paths_list in paths_image_info
                    ]
                    future_to_key = {}
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for k, paths_list in enumerate(paths_image_info):
                            for item_idx, tmp in enumerate(paths_list):
                                local_content = []
                                img = Image.open(tmp["image_path"])
                                if "Qwen" in self.llm_engine_name:
                                    img = img.resize(
                                        (tmp["width"], tmp["height"]), Image.LANCZOS
                                    )
                                base64_image = encode_image_to_base64(img)
                                local_content.append(
                                    {
                                        "type": "text",
                                        "text": f"Generated image in path {tmp['image_path']}:",
                                    }
                                )
                                local_content.append(
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/png;base64,{base64_image}"
                                        },
                                    }
                                )
                                local_content.append(
                                    {
                                        "type": "text",
                                        "text": prompt_memory_verification.format(
                                            question=question,
                                            all_result=all_results[k][item_idx],
                                        ),
                                    }
                                )
                                future = pool.submit(_judge_content, local_content)
                                future_to_key[future] = (k, item_idx, tmp["image_path"])

                        for future in as_completed(future_to_key):
                            k, item_idx, img_path = future_to_key[future]
                            try:
                                stop_verifications[k][item_idx] = future.result()
                            except Exception as exc:
                                stop_verifications[k][item_idx] = (
                                    f"### Analysis: LLM judge failed with exception: {exc}\n### Conclusion: unhelpful"
                                )

                    tot = 0
                    for k, tmp in enumerate(stop_verifications):
                        for item_idx, i in enumerate(tmp):
                            if not isinstance(i, str):
                                continue
                            conclusion = i.split("### Conclusion:")[-1].lower().strip()
                            if "unhelpful" in conclusion:
                                continue
                            elif "helpful" in conclusion:
                                current_node.add_avaliable_result(
                                    tot,
                                    code_blocks[k],
                                    globals[name_list[k]][item_idx],
                                    i,
                                )
                                tot += 1

                else:
                    stop_verifications = [None for _ in paths_image_info]
                    future_to_key = {}
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for k, tmp in enumerate(paths_image_info):
                            local_content = []
                            img = Image.open(tmp["image_path"])
                            if "Qwen" in self.llm_engine_name:
                                img = img.resize(
                                    (tmp["width"], tmp["height"]), Image.LANCZOS
                                )
                            base64_image = encode_image_to_base64(img)
                            local_content.append(
                                {
                                    "type": "text",
                                    "text": f"Generated image in path {tmp['image_path']}:",
                                }
                            )
                            local_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{base64_image}"
                                    },
                                }
                            )
                            local_content.append(
                                {
                                    "type": "text",
                                    "text": prompt_memory_verification.format(
                                        question=question, all_result=all_results[k]
                                    ),
                                }
                            )
                            future = pool.submit(_judge_content, local_content)
                            future_to_key[future] = (k, tmp["image_path"])

                        for future in as_completed(future_to_key):
                            k, img_path = future_to_key[future]
                            try:
                                stop_verifications[k] = future.result()
                            except Exception as exc:
                                stop_verifications[k] = (
                                    f"### Analysis: LLM judge failed with exception: {exc}\n### Conclusion: unhelpful"
                                )

                    tot = 0
                    for k, i in enumerate(stop_verifications):
                        if not isinstance(i, str):
                            continue
                        conclusion = i.split("### Conclusion:")[-1].lower().strip()
                        if "unhelpful" in conclusion:
                            continue
                        elif "helpful" in conclusion:
                            if "depth" in tool_name.lower():
                                current_node.add_avaliable_result(
                                    tot,
                                    code_blocks[k],
                                    globals[name_list[k]],
                                    i
                                    + "\nThe larger pixel value in the pixel of the circle means the point is closer to the camera.",
                                )
                            else:
                                current_node.add_avaliable_result(
                                    tot, code_blocks[k], globals[name_list[k]], i
                                )
                            tot += 1
            else:
                stop_verifications = [None for _ in all_results]
                future_to_key = {}
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for i in range(len(all_results)):
                        local_content = [
                            {
                                "type": "text",
                                "text": prompt_memory_verification.format(
                                    question=question, all_result=all_results[i]
                                ),
                            }
                        ]
                        future = pool.submit(_judge_content, local_content)
                        future_to_key[future] = i

                    for future in as_completed(future_to_key):
                        i = future_to_key[future]
                        try:
                            stop_verifications[i] = future.result()
                        except Exception as exc:
                            stop_verifications[i] = (
                                f"### Analysis: LLM judge failed with exception: {exc}\n### Conclusion: unhelpful"
                            )

                for i, stop_verification in enumerate(stop_verifications):
                    if stop_verification is not None:
                        current_node.add_avaliable_result(
                            i, code_blocks[i], globals[name_list[i]], stop_verification
                        )
        else:
            content = []
            stop_verifications = []
            if paths_image_info:
                if isinstance(paths_image_info[0], list):
                    for k, paths_list in enumerate(paths_image_info):
                        stop_verifications_tmp = []
                        for item_idx, tmp in enumerate(paths_list):
                            content = []
                            img = Image.open(tmp["image_path"])
                            if "Qwen" in self.llm_engine_name:
                                img = img.resize(
                                    (tmp["width"], tmp["height"]), Image.LANCZOS
                                )
                            base64_image = encode_image_to_base64(
                                img
                            )  # base64 encoding.
                            content.append(
                                {
                                    "type": "text",
                                    "text": f"Generated image in path {tmp['image_path']}:",
                                }
                            )
                            content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{base64_image}"
                                    },
                                }
                            )
                            content.append(
                                {
                                    "type": "text",
                                    "text": prompt_memory_verification.format(
                                        question=question,
                                        all_result=all_results[k][item_idx],
                                    ),
                                }
                            )

                            stop_verification = _judge_content(content)
                            stop_verifications_tmp.append(stop_verification)

                        stop_verifications.append(stop_verifications_tmp)

                    tot = 0
                    for k, tmp in enumerate(stop_verifications):
                        for item_idx, i in enumerate(tmp):
                            if not isinstance(i, str):
                                continue
                            conclusion = i.split("### Conclusion:")[-1].lower().strip()
                            if "unhelpful" in conclusion:
                                continue
                            elif "helpful" in conclusion:
                                current_node.add_avaliable_result(
                                    tot,
                                    code_blocks[k],
                                    globals[name_list[k]][item_idx],
                                    i,
                                )
                                tot += 1

                else:
                    for k, tmp in enumerate(paths_image_info):
                        content = []
                        img = Image.open(tmp["image_path"])
                        if "Qwen" in self.llm_engine_name:
                            img = img.resize(
                                (tmp["width"], tmp["height"]), Image.LANCZOS
                            )
                        base64_image = encode_image_to_base64(img)  # base64 encoding.
                        content.append(
                            {
                                "type": "text",
                                "text": f"Generated image in path {tmp['image_path']}:",
                            }
                        )
                        content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                },
                            }
                        )

                        content.append(
                            {
                                "type": "text",
                                "text": prompt_memory_verification.format(
                                    question=question, all_result=all_results[k]
                                ),
                            }
                        )
                        stop_verification = _judge_content(content)
                        stop_verifications.append(stop_verification)

                    tot = 0
                    for k, i in enumerate(stop_verifications):
                        if not isinstance(i, str):
                            continue
                        conclusion = i.split("### Conclusion:")[-1].lower().strip()
                        if "unhelpful" in conclusion:
                            continue
                        elif "helpful" in conclusion:
                            if "depth" in tool_name.lower():
                                current_node.add_avaliable_result(
                                    tot,
                                    code_blocks[k],
                                    globals[name_list[k]],
                                    i
                                    + "\nThe larger pixel value in the pixel of the circle means the point is closer to the camera.",
                                )
                            else:
                                current_node.add_avaliable_result(
                                    tot, code_blocks[k], globals[name_list[k]], i
                                )
                            tot += 1
            else:
                for i in range(len(all_results)):
                    content.append(
                        {
                            "type": "text",
                            "text": prompt_memory_verification.format(
                                question=question, all_result=all_results[i]
                            ),
                        }
                    )
                    stop_verification = _judge_content(content)
                    if stop_verification is not None:
                        current_node.add_avaliable_result(
                            i, code_blocks[i], globals[name_list[i]], stop_verification
                        )

        if len(current_node.action) == 0:
            return current_node.action

        if tool_name.lower() == "generalist_solution_generator_tool":
            return current_node.action

        def simplify_results(full_results):
            simplified = []
            for item in copy.deepcopy(full_results):
                idx = item.get("index")
                result = item.get("result", {})
                image_path = (
                    result.get("saved_image_path") if isinstance(result, dict) else None
                )

                if image_path:
                    simplified.append({"index": idx, "image_path": image_path})
                else:
                    simplified.append({"index": idx, "result": result})
            return simplified

        if tool_name.lower() == "object_detector_tool":
            clusters = cluster_by_iou(current_node.action, iou_threshold=0.3)

            # clusters, kept, suppressed = cluster_keep_small_suppress_big(current_node.action, coverage_threshold=0.7)

        if len(current_node.action) <= 1 or tool_name == "Python_Code_Generator_Tool":
            final_actions = []
            final_actions.append(current_node.action[0])

        elif tool_name.lower() == "object_detector_tool" and len(clusters) < 1:
            final_actions = []
            final_actions.append(current_node.action[clusters[0][0]])

        elif tool_name.lower() == "object_detector_tool":
            content = []

            final_actions = []
            # 输出聚类结果
            for idx, group in enumerate(clusters):
                final_actions.append(current_node.action[group[0]])

            merge = f"""
Task:
You are given one result generated by tools.
Your task is to give the result a short and descriptive label that first accurately reflects the visual appearance of the major complete object in the image, including the object name and attributions (could including  **Color** (e.g., gold, brown, cyan) or **texture** if visible (e.g., shiny, matte, metallic) and relevant to question). And then, if possible, relates to the context or question. It should no more than three words.
   Examples: `"purple blocks"`, "chunk".  Do not add any position word or counting word into the label, such as "left box" or "two boxes" is not allowed.
You must answer the information start with '### Conclusion:'. Then Each label must appear on its own line, such as "Label: 'trash can'".
Context:
Question: {question}

Response Format:
### Conclusion:
Label: '...'
"""

            def _build_group_label_content(k, tmp):
                content = []
                if "result" in tmp and "saved_image_path" in tmp["result"]:
                    img = Image.open(tmp["result"]["saved_image_path"])
                    info = self.get_image_info_final(tmp["result"]["saved_image_path"])
                    if "Qwen" in self.llm_engine_name:
                        img = img.resize((info["width"], info["height"]), Image.LANCZOS)
                    base64_image = encode_image_to_base64(img)  # base64 encoding.
                    content.append(
                        {"type": "text", "text": f"Image index {tmp['index']}:"}
                    )
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            },
                        }
                    )

                content.append({"type": "text", "text": merge})
                return content

            def _run_group_label_verification(k, tmp):
                content = _build_group_label_content(k, tmp)
                merge_verification = self.llm_engine_mm(content)
                return k, merge_verification

            if parallel_verification and len(final_actions) > 1:
                group_label_outputs = [None] * len(final_actions)
                max_workers = max(1, min(verification_max_workers, len(final_actions)))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    future_to_key = {
                        pool.submit(_run_group_label_verification, k, tmp): k
                        for k, tmp in enumerate(final_actions)
                    }
                    for future in as_completed(future_to_key):
                        k = future_to_key[future]
                        try:
                            _, merge_verification = future.result()
                        except Exception:
                            merge_verification = "### Conclusion:\nLabel: ''"
                        group_label_outputs[k] = merge_verification
            else:
                group_label_outputs = []
                for k, tmp in enumerate(final_actions):
                    _, merge_verification = _run_group_label_verification(k, tmp)
                    group_label_outputs.append(merge_verification)

            for k, merge_verification in enumerate(group_label_outputs):
                tot += 1
                merge_verification = merge_verification.split("### Conclusion")[-1]
                pattern = r"Label:\s*'([^']*)'"
                matches = re.findall(pattern, merge_verification)
                label = matches[0] if len(matches) > 0 else ""

                final_actions[k]["result"]["group_label"] = label
                old_file = Path(final_actions[k]["result"]["saved_image_path"])
                new_name = label.replace(" ", "_") + f"_{k}.jpg"
                new_file = old_file.with_name(new_name)  # 保持目录不变，仅改名
                old_file.rename(new_file)
                final_actions[k]["result"]["saved_image_path"] = str(new_file)

            news = draw_conclusion_new(image, final_actions, self.root_cache_dir)
            for new in news:
                tmp = self.get_image_info_final(new["result"]["saved_image_path"])
                content = []
                img = Image.open(tmp["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize((tmp["width"], tmp["height"]), Image.LANCZOS)
                base64_image = encode_image_to_base64(img)  # base64 encoding.
                content.append(
                    {
                        "type": "text",
                        "text": f"{new['analysis']} Generated image in path {tmp['image_path']}:",
                    }
                )
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

                content.append(
                    {
                        "type": "text",
                        "text": prompt_memory_verification.format(
                            question=question, all_result=new
                        ),
                    }
                )
                stop_verification = self.llm_engine_mm(content)
                conclusion = (
                    stop_verification.split("### Conclusion:")[-1].lower().strip()
                )
                if "unhelpful" not in conclusion and "helpful" in conclusion:
                    current_node.add_avaliable_result(
                        new["index"],
                        "",
                        new["result"],
                        new["analysis"] + stop_verification,
                    )
                    final_actions.append(current_node.action[-1])
                    tot += 1
        final_actions = current_node.action
        current_node.action = final_actions

        return current_node.action

    def try_generate_output(
        self,
        question: str,
        image: str,
        sub_goal,
        tool_name,
        action: list,
        memory_text: str,
        path_images: list,
    ) -> Any:
        image_infos = [self.get_image_info_origin(i) for i in image]
        paths = []
        for i in action:
            result = i["result"]
            ori_im_num = len(paths)
            if isinstance(result, list):
                for i in result:
                    if isinstance(i, dict) and "saved_image_path" in i:
                        paths.append(i["saved_image_path"])
            elif isinstance(result, dict) and "saved_image_path" in result:
                paths.append(result["saved_image_path"])
            cur_im_num = len(paths)
            if tool_name == "Python_Code_Generator_Tool" and cur_im_num == ori_im_num:
                i.pop("analysis", None)

        summary_blocks = []
        for idx, item in enumerate(action):
            item.copy()

            result = copy.deepcopy(item.get("result"))
            if isinstance(result, dict) and result.get("saved_image_path"):
                try:
                    if "label" in result:
                        result.pop("label")
                    if "confidence score" in result:
                        result.pop("confidence score")

                    ans = {"result": result}  # for mathvista
                    summary_blocks.append(f"Result {item['index']}: {ans}")
                except Exception:
                    pass
            else:
                summary_blocks.append(f"Result {item['index']}: {result}")

        paths_image_info = [
            (self.get_image_info_final(tmp), tool_name) for tmp in paths
        ]
        path_image_infos_ori = [
            (self.get_image_info_qwen(img_path), k) for img_path, k in path_images
        ]
        paths_image_info = path_image_infos_ori + paths_image_info

        if memory_text != "":
            inner = f"\nPrevious textual memory provided in the previous nodes as reference:\n{memory_text}\n"
        else:
            inner = ""

        if tool_name == "Object_Detector_Tool":
            answer_prompt = "Tool results **do not** contain relative attributes (like size or position). You need to analyze the original image or annotated image for this information."

        else:
            answer_prompt = ""

        prompt_memory_verification = f"""
Task: We have call some tool and generate some results from the given tools. Now you need to answer the question based on the provided information.
Context:
Question: {question}
Image: {image_infos}

Tool execution name: {tool_name}
Tool execution goal: {sub_goal}
Tool execution results: {summary_blocks}
{inner}{answer_prompt}

Please analyze the provided tool execution results, the original and generated images step by step, and generate the final answer. 
"""
        # Please analyze the image in details and generate a precise and direct answer based on the query, image information, and actions taken. If you still cannot answer the question (e.g. make a choice in Multiple-choice questions), please guess a value or choice satisfied the requirement of the question.
        # Please Analyze the original and generated images step by step, output your thought process and select the correct answer from the options above.

        content = []

        if image_infos:
            for image_info in image_infos:
                img = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(img)  # base64 encoding.
                content.append(
                    {
                        "type": "text",
                        "text": "Here's the original image for the question.",
                    }
                )
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )
        if paths_image_info:
            for k, (tmp, tmp_name) in enumerate(paths_image_info):
                img = Image.open(tmp["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize((tmp["width"], tmp["height"]), Image.LANCZOS)
                base64_image = encode_image_to_base64(img)  # base64 encoding.
                (
                    "Remember,not all object in the image detected, so you should also take care of the unlabeled objects."
                    if "annotated" in tmp["image_path"]
                    else ""
                )
                content.append(
                    {
                        "type": "text",
                        "text": f"Here's the image generated by tool {tmp_name} in path {tmp['image_path']}. It provides additional visual information based on the original scene to help you understand it better.",
                    }
                )
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        content.append({"type": "text", "text": prompt_memory_verification})
        direct_output = self.llm_engine_mm(content)

        return direct_output

    def direct_generate_output(
        self, question: str, image: str, path_images: list, memory_text: str
    ) -> Any:
        image_infos = [self.get_image_info_origin(i) for i in image]

        if memory_text is not None and memory_text != "":
            inner = f"\nPrevious textual memory provided in the previous nodes as reference:\n{memory_text}\n"
        else:
            inner = ""

        if path_images is not None:
            path_image_info = [
                self.get_image_info_qwen(img_path) for img_path, k in path_images
            ]
        else:
            path_image_info = []

        prompt_memory_verification = f"""
Question: {question}
{inner}
Please think step by step to answer the question. If you still cannot answer the question, please guess a value or choice satisfied the requirement of the question.
"""
        content = []
        if image_infos:
            for image_info in image_infos:
                img = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(img)  # base64 encoding.
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        if path_image_info:
            for img_info in path_image_info:
                tmp = Image.open(img_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (img_info["width"], img_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append(
                    {
                        "type": "text",
                        "text": f"generated image in previous step, at path {img_info['image_path']}",
                    }
                )
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        content.append({"type": "text", "text": prompt_memory_verification})
        direct_output = self.llm_engine_mm(content)

        return direct_output

    def plan_next_step_or_answer(
        self,
        question: str,
        image: str,
        sub_goal: str,
        tool_name: str,
        actions: list,
        memory_text: str,
        path_images: list,
    ) -> Dict[str, Any]:
        """
        Decide whether to produce the final answer or queue another tool step.
        Returns a dict such as:
        {
            "decision": "answer" / "continue",
            "analysis": "...",
            "answer": "...",
            "next_tool": "Python_Code_Generator_Tool",
            "next_sub_goal": "...",
            "next_tool_inputs": {"query": "...", "depth_map": "..."},
        }
        """
        image_infos = [self.get_image_info_final(i) for i in image]
        summary_blocks = []
        image_payload = []

        if memory_text != "":
            inner = f"\nPrevious textual memory provided in the previous nodes as reference:\n{memory_text}\n"
        else:
            inner = ""

        if image_infos:
            for image_info in image_infos:
                img = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(img)
                image_payload.extend(
                    [
                        {"type": "text", "text": "Original image:"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            },
                        },
                    ]
                )

        path_image_infos = [
            self.get_image_info_qwen(img_path) for img_path, k in path_images
        ]

        if path_image_infos:
            for img_info in path_image_infos:
                tmp = Image.open(img_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (img_info["width"], img_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                image_payload.append(
                    {
                        "type": "text",
                        "text": f"generated image in previous step, at path {img_info['image_path']}",
                    }
                )
                image_payload.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )

        for idx, item in enumerate(actions):
            item.copy()

            result = copy.deepcopy(item.get("result"))
            if isinstance(result, dict) and result.get("saved_image_path"):
                try:
                    if "label" in result:
                        result.pop("label")
                    if "confidence score" in result:
                        result.pop("confidence score")
                    ans = {"result": result}
                    info = self.get_image_info_final(result["saved_image_path"])
                    img = Image.open(info["image_path"])
                    if "Qwen" in self.llm_engine_name:
                        img = img.resize((info["width"], info["height"]), Image.LANCZOS)
                    base64_image = encode_image_to_base64(img)
                    image_payload.extend(
                        [
                            {
                                "type": "text",
                                "text": f"Generated image saved at {info['image_path']}:",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                },
                            },
                        ]
                    )
                    summary_blocks.append(f"Result {item['index']}: {ans}")
                except Exception:
                    pass
            else:
                summary_blocks.append(f"Result {item['index']}: {result}")

        prompt = f"""
You are coordinating a multi-step tool-augmented reasoning pipeline for the following query:

Question:
{question}

Current sub-goal:
{sub_goal}

Tool just executed:
{tool_name}

Results available:
{os.linesep.join(summary_blocks)}
{inner}
Evaluate the current progress and decide the next action. Avoid premature answers. Prefer continuing with verifiable, tool-based analysis unless the evidence is quantitatively sufficient and unambiguous.

Decision instructions:
1. If the current evidence is enough to answer the question with high confidence, choose "answer".
2. If more processing is needed (e.g., run Python code on depth map, inspect another area), choose "continue".
3. An analysis on your decision is sufficient.
4. Absence of target objects or incomplete evidence should be treated as "insufficient information". In such cases, choose "continue".
5. For tasks involving choose which pixel value is higher, you must choose "continue" for code-level analysis.

Response JSON format (single line):
{{
    "decision": "answer" | "continue",
    "analysis": "...",
}}
""".strip()
        content = image_payload + [{"type": "text", "text": prompt}]

        raw = self.llm_engine_mm(content)
        if isinstance(raw, dict) and "error" in raw:
            raw = self.llm_engine_mm([{"type": "text", "text": prompt}])
        try:
            json_start = raw.find("{")
            json_end = raw.rfind("}")

            json_str = raw[json_start : json_end + 1]
            decision = ast.literal_eval(json_str)
        except Exception:
            decision = {
                "decision": "answer",
                "analysis": raw.strip(),
            }

        return decision

    def replan(
        self,
        question: str,
        image_path: str,
        memory_tree,
        plan_next_step_or_answer,
        max_images: int = 30,
    ) -> Dict[str, Any]:
        # Collect tree details
        history_lines = []
        executed_nodes_summary = []
        candidate_nodes = []
        image_payload: List[Dict[str, Any]] = []
        attached = 0

        def attach_image(path: str, prefix: str):
            nonlocal attached
            if not path or attached >= max_images:
                return
            try:
                info = self.get_image_info_qwen(path)
                img = Image.open(info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize((info["width"], info["height"]), Image.LANCZOS)
                b64 = encode_image_to_base64(img)
                image_payload.extend(
                    [
                        {"type": "text", "text": f"{prefix} {info['image_path']}:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ]
                )
                attached += 1
            except Exception:
                return

        try:
            nodes = memory_tree.traverse(order="bfs", include_base=True) or []
        except Exception:
            nodes = []

        is_qwen = "qwen" in self.llm_engine_name.lower()
        if is_qwen:
            for path in (
                image_path if isinstance(image_path, (list, tuple)) else [image_path]
            ):
                attach_image(path, "Original image at")
        node_index_to_artifacts = {}

        for node in nodes:
            idx = getattr(node, "index", None)
            tool_name = getattr(node, "tool_name", None)
            sub_goal = getattr(node, "sub_goal", None)
            input_image = getattr(node, "input_image", None)
            actions = getattr(node, "action", []) or []

            if idx == 0:
                if not is_qwen:
                    attach_image(image_path, "Original image at")
                continue

            parent_idx = getattr(getattr(node, "prev", None), "index", None)
            input_repr = (
                "original image"
                if input_image in (None, 0, "original image")
                else f"generated image from node {input_image}"
            )
            history_lines.append(
                f"Node {idx}: tool={tool_name}, input={input_repr}, parent={parent_idx}, sub_goal={sub_goal}, executed={node.explore}"
            )

            artifact_paths = []
            for aidx, action in enumerate(actions):
                result = action.get("result") if isinstance(action, dict) else None
                if isinstance(result, dict) and result.get("saved_image_path"):
                    artifact_paths.append(result["saved_image_path"])
                    attach_image(
                        result["saved_image_path"], f"Retained result from node {idx}"
                    )
                elif isinstance(result, list):
                    for ridx, item in enumerate(result):
                        if isinstance(item, dict) and item.get("saved_image_path"):
                            artifact_paths.append(item["saved_image_path"])
                            attach_image(
                                item["saved_image_path"],
                                f"Retained result from node {idx}",
                            )

            node_index_to_artifacts[idx] = artifact_paths

        # Build executed summaries and candidate nodes
        for node in nodes:
            idx = getattr(node, "index", None)
            if idx == 0:
                continue
            tool_name = getattr(node, "tool_name", None)
            sub_goal = getattr(node, "sub_goal", None)
            input_image = getattr(node, "input_image", None)
            parent = getattr(node, "prev", None)
            parent_idx = getattr(parent, "index", None)
            input_repr = (
                "original image"
                if input_image in (None, 0, "original image")
                else f"generated image from node {input_image}"
            )

            if node.explore:
                executed_nodes_summary.append(
                    {
                        "index": idx,
                        "tool": tool_name,
                        "input": input_repr,
                        "sub_goal": sub_goal,
                        "artifacts": node_index_to_artifacts.get(idx, []),
                    }
                )
            else:
                parent_ready = True
                if parent is not None:
                    parent_ready = getattr(parent, "explore", False) and bool(
                        getattr(parent, "action", []) or parent.index == 0
                    )
                if parent_ready:
                    candidate_nodes.append(
                        {
                            "index": idx,
                            "tool": tool_name,
                            "input": input_repr,
                            "parent": parent_idx,
                            "sub_goal": sub_goal,
                        }
                    )

        # Stage 2: next action selection among ready nodes
        candidate_text = json.dumps(candidate_nodes, ensure_ascii=False)
        executed_text = json.dumps(executed_nodes_summary, ensure_ascii=False)
        if (
            "flag" in plan_next_step_or_answer
            and plan_next_step_or_answer["flag"] == "no_answer"
            and "analysis" not in plan_next_step_or_answer
        ):
            plan_next_step_or_answer["analysis"] = (
                "This output doesn't output any information. Try use other tools for more exploration such as zoom in the image."
            )

        next_action_prompt = f"""
You will select the next tool action. 
Candidate nodes (ready and not yet executed; all dependencies satisfied):
{candidate_text}

Executed evidence (for reference only):
{executed_text}
{f"Continue instruction: {plan_next_step_or_answer['analysis']}" if "analysis" in plan_next_step_or_answer else ""}
Instructions:
- Choose EXACTLY ONE next action in the Candidate nodes.
- Already executed nodes in the executed evidence are NOT allowed to be selected again.
- Choose some executed nodes as reference information in next step. 
- When Object_Detector_Tool used but no object detected, try Zoom_in_image_Tool.

Output format:
Index: ...
Tool name: ...
Input: ...
Sub_goal: ...
relevant_index: [...] (list of executed nodes index)
""".strip()

        content_stage2 = list(image_payload) + [
            {"type": "text", "text": next_action_prompt}
        ]
        raw_next = self.llm_engine_mm(content_stage2)
        pattern = r"^(Index|Tool name|Input|Sub_goal|relevant_index):\s*(.*)"
        result = dict(re.findall(pattern, raw_next, re.MULTILINE))

        try:
            result["Index"] = int(result["Index"])
            result["Tool name"] = result["Tool name"].strip()
            result["Input"] = result["Input"].strip()
            result["Sub_goal"] = result["Sub_goal"].strip()
            result["relevant_index"] = result["relevant_index"].strip()
            if len(candidate_text) == 0:
                return {
                    "Index": 0,
                    "Input": "original image",
                    "Sub_goal": "Direct generate the final answer",
                    "Tool name": "Generalist_Solution_Generator_Tool",
                    "relevant_index": result["relevant_index"],
                }

            return result
        except Exception:
            return {
                "Index": 0,
                "Input": "original image",
                "Sub_goal": "Direct generate the final answer",
                "Tool name": "Generalist_Solution_Generator_Tool",
                "relevant_index": [],
            }

    def expand_node(self, question, image_path, memory, current_action, current_node):
        image_infos = [self.get_image_info_qwen(i) for i in image_path]
        plan_instructions = {
            d: self.toolbox_metadata[d]["user_metadata"]["plan_instruction"]
            for d in self.toolbox_metadata
            if "plan_instruction" in self.toolbox_metadata[d]["user_metadata"]
        }

        keys_to_keep = ["tool_name", "tool_description", "input_types", "output_type"]
        filtered_toolbox_metadata = [
            {
                k: self.toolbox_metadata[d][k]
                for k in keys_to_keep
                if k in self.toolbox_metadata[d]
            }
            for d in self.toolbox_metadata
        ]

        try:
            nodes = memory.traverse(order="bfs", include_base=True) or []
        except Exception:
            nodes = []

        executed_nodes_summary = []
        candidate_nodes = []
        node_index_to_artifacts = {}

        image_payload = []
        attached = 0
        max_images = 30

        def attach_image(path: str, prefix: str):
            nonlocal attached
            if not path or attached >= max_images:
                return
            try:
                info = self.get_image_info_qwen(path)
                img = Image.open(info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    img = img.resize((info["width"], info["height"]), Image.LANCZOS)
                b64 = encode_image_to_base64(img)
                image_payload.extend(
                    [
                        {"type": "text", "text": f"{prefix} {info['image_path']}:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ]
                )
                attached += 1
            except Exception:
                return

        for node in nodes:
            idx = getattr(node, "index", None)
            tool_name = getattr(node, "tool_name", None)
            sub_goal = getattr(node, "sub_goal", None)
            input_image = getattr(node, "input_image", None)
            actions = getattr(node, "action", []) or []

            if idx == 0:
                continue

            artifact_paths = []
            for aidx, action in enumerate(actions):
                result = action.get("result") if isinstance(action, dict) else None
                if isinstance(result, dict) and result.get("saved_image_path"):
                    artifact_paths.append(result["saved_image_path"])
                    attach_image(
                        result["saved_image_path"], f"Retained result from node {idx}"
                    )
                elif isinstance(result, list):
                    for ridx, item in enumerate(result):
                        if isinstance(item, dict) and item.get("saved_image_path"):
                            artifact_paths.append(item["saved_image_path"])
                            attach_image(
                                item["saved_image_path"],
                                f"Retained result from node {idx}",
                            )

            node_index_to_artifacts[idx] = artifact_paths

        for node in nodes:
            idx = getattr(node, "index", None)
            if idx == 0:
                continue
            tool_name = getattr(node, "tool_name", None)
            sub_goal = getattr(node, "sub_goal", None)
            input_image = getattr(node, "input_image", None)
            parent = getattr(node, "prev", None)
            parent_idx = getattr(parent, "index", None)
            input_repr = (
                "original image"
                if input_image in (None, 0, "original image")
                else f"generated image from node {input_image}"
            )

            if node.explore:
                executed_nodes_summary.append(
                    {
                        "index": idx,
                        "tool": tool_name,
                        "input": input_repr,
                        "sub_goal": sub_goal,
                        "artifacts": node_index_to_artifacts.get(idx, []),
                    }
                )

            else:
                parent_ready = True
                if parent is not None:
                    parent_ready = getattr(parent, "explore", False) and bool(
                        getattr(parent, "action", []) or parent.index == 0
                    )
                if parent_ready:
                    candidate_nodes.append(
                        {
                            "index": idx,
                            "tool": tool_name,
                            "input": input_repr,
                            "parent": parent_idx,
                            "sub_goal": sub_goal,
                        }
                    )

        query_prompt = f"""
You are expanding an ongoing tool-execution tree for a visual reasoning task. Please expand the current node for more tool calling steps to answer the question.

Question: {question}
Current node:
- Index: {current_node.index}
- Tool: {current_node.tool_name}
- Sub-goal: {current_node.sub_goal}
- Action: {current_node.action}

Available tools: {self.available_tools}
Metadata for the tools: {filtered_toolbox_metadata}

Specific instructions for tools:
{plan_instructions}

For each step in your plan, it should start with Step x: <sub_goal>, together with the Action: <Tool_Name> drawn from Available tools.
You can generate 2-3 distinct, high-quality plans. We will merge your plans into a single image‑centric execution tree.
Duplicate-step prohibition across plans: once a particular (Action, Input image) pair is used in Step 1 of any plan, it may not reappear as Step 1 in any subsequent plan. Different initial tools or different input nodes are required for the remaining plans. If you don't have any tool to call, you can stop generate new plan.
If you need a specific tool, describe its one-line call in that step. For general image processing (annotation, cropping, blending, etc.), choose Python_Code_Generator_Tool and describe the intended code.
Remember, all the plan generated in this step should be the subsequent steps of current node. It means the input image of Step 1 in generated plan should be "generated images from node {current_node.index}".


Format restrictions (strict):
- Prefix each path with `### PLAN n:` (n starts from 1).
- Separate paths with a line containing exactly `====`.
- Each plan must include exactly these three lines, other lines including the command/parameters/call of tools are strictly forbidden:
  Step 1: <sub_goal description> 
  [Input image: <only use canonical node identifiers: `generated images from node x` for derived artifacts. If a node internally contains multiple pictures, still reference it by its single identifier; never invent names such as `image 2`, `candidate 3`, etc.'>]
  Action: <Tool_Name>
"""
        content = []

        if image_infos:
            for image_info in image_infos:
                tmp = Image.open(image_info["image_path"])
                if "Qwen" in self.llm_engine_name:
                    tmp = tmp.resize(
                        (image_info["width"], image_info["height"]), Image.LANCZOS
                    )
                base64_image = encode_image_to_base64(tmp)  # base64 encoding.
                content.append({"type": "text", "text": "original image:"})
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{base64_image}"},
                    }
                )
        content += image_payload
        content.append({"type": "text", "text": query_prompt})

        original_plan = self.llm_engine_mm(content)
        return original_plan
