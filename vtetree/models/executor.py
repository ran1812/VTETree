import os
from datetime import datetime
from typing import List


class Executor:
    def __init__(self, llm_engine_name, root_cache_dir, available_tools):
        self.globals = {"__builtins__": __builtins__}
        self.locals = {}
        self.llm_engine_name = llm_engine_name
        self.root_cache_dir = root_cache_dir
        self.available_tools = available_tools

        from .initializer import tool_class

        self.tools = {
            name: tool_class(name)(model_string=llm_engine_name)
            for name in available_tools
        }
        self.globals.update(
            {
                name.lower().removesuffix("_tool"): tool
                for name, tool in self.tools.items()
            }
        )
        self.initial_code = """
from PIL import Image
import cv2
import os
import sys
import base64

def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

"""
        self.run(self.initial_code)
        self.base_globals = dict(self.globals)

    def run(self, code: str):
        exec(code, self.globals)

    def try_run(self, code: str):
        try:
            exec(code, self.globals)
        except Exception as e:
            return e

    def reset_variables(self, var_names: List[str]):
        for var in var_names:
            if var in self.globals:
                del self.globals[var]

    def reset(self):
        self.globals = dict(self.base_globals)
        self.locals = {}

    def set_query_cache_dir(self, query_cache_dir):
        if query_cache_dir:
            self.query_cache_dir = query_cache_dir
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.query_cache_dir = os.path.join(self.root_cache_dir, timestamp)
        os.makedirs(self.query_cache_dir, exist_ok=True)

        for tool in self.tools.values():
            tool.set_custom_output_dir(self.query_cache_dir)
