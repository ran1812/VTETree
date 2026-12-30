import contextlib

# vtetree/tools/python_code_generator/tool.py
import platform
import re
import signal
import sys
import threading
from contextlib import contextmanager
from io import StringIO

from vtetree.engine.factory import create_llm_engine
from vtetree.tools.base import BaseTool


def is_windows_os():
    system = platform.system()
    return system == "Windows"


# Custom exception for code execution timeout
class TimeoutException(Exception):
    pass


# Custom context manager for code execution timeout
@contextmanager
def timeout(seconds):
    if is_windows_os():
        # Windows timeout using threading.Timer
        def raise_timeout():
            raise TimeoutException("Code execution timed out")

        timer = threading.Timer(seconds, raise_timeout)
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    else:

        def timeout_handler(signum, frame):
            raise TimeoutException("Code execution timed out")

        # Set the timeout handler
        original_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(seconds)

        try:
            yield
        finally:
            # Restore the original handler and disable the alarm
            signal.alarm(0)
            signal.signal(signal.SIGALRM, original_handler)


class Python_Code_Generator_Tool(BaseTool):
    require_llm_engine = True

    def __init__(self, model_string="vllm-Qwen/Qwen2.5-VL-72B-Instruct"):
        super().__init__(
            tool_name="Python_Code_Generator_Tool",
            tool_description="A tool that generates and executes Python code snippets for basic arithmetical calculations and math-related problems. It can also use Opencv and Pillow packages for specific visual processing, including cropping, rotating and transforming.",
            tool_version="1.0.0",
            input_types={
                "query": "str - A clear, specific description of the required arithmetic calculation or image processing.",
                "variables": "dict - Input variables generated from previous step, useful for calculation or processing.",
            },
            output_type="dict - A dictionary containing the generated code, calculation result, and any error messages.",
            demo_commands=[
                {
                    "command": 'execution = python_code_generator.execute(query="Calculate the factorial of 5", variables={})',
                    "description": "Generate a Python code snippet to calculate the factorial of 5.",
                },
                {
                    "command": 'execution = python_code_generator.execute(query="Compare the pixel values of two areas in the images and return the number of differing pixels", variables={"image_path": "path/to/image1.png", "box_1": [10,20,20,30], "box_2": [140,20,150,30]})',
                    "description": "Generate a Python code to compare the pixel values of two areas in the image.",
                },
            ],
            user_metadata={
                # "Also you can use this tool for pixel-level comparison. After the depth estimate tool is used, you can use this tool to generate python function to analyze it, such as extracting the pixel value in the depth image for comparison."
                # It excels at stitching multiple inputs into a single composition, aligning or blending candidate patches, filling missing regions, and producing several visual variants within one step.
                "plan_instruction": "You can use this tool when you need concrete image synthesis or manipulation. When asking for missing-corner comparison, you can directly use this tool on original images to overlay the main image with candidate patches for better comparison in the first step."
            },
        )
        self.llm_engine = (
            create_llm_engine(model_string=model_string, is_multimodal=False)
            if model_string
            else None
        )

    @staticmethod
    def preprocess_code(code):
        """
        Preprocesses the generated code snippet by extracting it from the response.
        Returns only the first Python code block found.

        Parameters:
            code (str): The response containing the code snippet.

        Returns:
            str: The extracted code snippet from the first Python block.

        Raises:
            ValueError: If no Python code block is found.
        """
        # Look for the first occurrence of a Python code block
        match = re.search(r"```python\s*(.*?)\s*```", code, re.DOTALL)
        if not match:
            raise ValueError("No Python code block found in the response")
        return match.group(1).strip()

    @contextlib.contextmanager
    def capture_output(self):
        """
        Context manager to capture the standard output.

        Yields:
            StringIO: The captured output.
        """
        new_out = StringIO()
        old_out = sys.stdout
        sys.stdout = new_out
        try:
            yield sys.stdout
        finally:
            sys.stdout = old_out

    def execute_code_snippet(self, code):
        """
        Executes the given Python code snippet.

        Parameters:
            code (str): The Python code snippet to be executed.

        Returns:
            dict: A dictionary containing the printed output and local variables.
        """
        try:
            execution_code = self.preprocess_code(code)
            local_vars = {}
            with timeout(10), self.capture_output() as output:
                exec(execution_code, local_vars)
            printed_output = output.getvalue().strip()

            # Filter out built-in variables and modules
            used_vars = {
                k: v
                for k, v in local_vars.items()
                if not k.startswith("__") and not isinstance(v, type(sys))
            }

            return {"printed_output": printed_output, "variables": used_vars}

        except Exception as e:
            return {"error": str(e)}

    def execute(self, query, variables=None):
        """
        Generates and executes Python code based on the provided query.

        Parameters:
            query (str): A query describing the desired operation.

        Returns:
            dict: A dictionary containing the executed output, local variables, or any error message.
        """

        if not self.llm_engine:
            raise ValueError(
                "LLM engine not initialized. Please provide a valid model_string when initializing the tool."
            )

        task_description = """
        Given a query, generate a Python code snippet that performs the specified operation on the provided data. Please think step by step. Ensure to break down the process into clear, logical steps. Make sure to print the final result in the generated code snippet with a descriptive message explaining what the output represents. The final output should be presented in the following format:

        ```python
        <code snippet>
        ```
        """
        task_description = task_description.strip()
        full_prompt = f"Task:\n{task_description}\n\nQuery:\n{query}"
        if variables:
            full_prompt += f"\nInput variables: {variables!r}"
        response = self.llm_engine(full_prompt)

        result_or_error = self.execute_code_snippet(response)
        return result_or_error

    def get_metadata(self):
        """
        Returns the metadata for the Python_Code_Generator_Tool.

        Returns:
            dict: A dictionary containing the tool's metadata.
        """
        metadata = super().get_metadata()
        metadata["require_llm_engine"] = (
            self.require_llm_engine
        )  # NOTE: can be removed if not needed
        return metadata
