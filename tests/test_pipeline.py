"""Local integration test with scripted decisions and real image crops."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vtetree.__main__ import build_solver
from vtetree.data import load_examples


class OfflinePipeline(unittest.TestCase):
    @patch.dict(
        os.environ,
        OPENAI_API_KEY="offline",
        OPENAI_BASE_URL="http://127.0.0.1:1/v1",
        HF_HUB_OFFLINE="1",
    )
    def test_two_samples(self):
        from types import SimpleNamespace

        rows = load_examples("demo/examples")
        self.assertEqual(len(rows), 2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            solver = build_solver(
                "demo/examples", output, "gpt-4.1", ["Zoom_in_image_Tool"]
            )
            for i, row in enumerate(rows):
                responses = [
                    "Step 1: Inspect a crop\nInput image: original image\nAction: Zoom_in_image_Tool",
                    "Results: [1]",
                    f"```python\nexecution = zoom_in_image_Tool.execute(image={row['images'][0]!r}, box=[0,0,50,50], original_size=[100,100])\n```",
                    "### Conclusion: helpful",
                    '{"decision":"answer","analysis":"test"}',
                    "offline test answer",
                ]
                outputs = [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content=text),
                                finish_reason="stop",
                            )
                        ],
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
                    )
                    for text in responses
                ]
                with patch.object(
                    solver.planner.llm_engine_mm.client.chat.completions,
                    "create",
                    side_effect=outputs,
                ) as model:
                    solver.solve([i])
                    self.assertEqual(model.call_count, len(responses))
                result = json.loads(
                    (output / "results" / f"output_{i}.json").read_text()
                )
                self.assertEqual(result["final_output"], responses[-1])
                self.assertTrue(any((output / "cache" / str(i)).glob("*zoom*")))
                self.assertIn("saved_image_path", str(result["Action"]))

    @patch.dict(
        os.environ,
        OPENAI_API_KEY="offline",
        OPENAI_BASE_URL="http://127.0.0.1:1/v1",
        HF_HUB_OFFLINE="1",
    )
    def test_tools(self):
        from vtetree.models.initializer import TOOLS, metadata
        from vtetree.models.executor import Executor
        from vtetree.engine.openai import ChatOpenAI

        with (
            patch("gradio_client.Client") as client,
            tempfile.TemporaryDirectory() as cache,
        ):
            executor = Executor("vllm-Qwen/Qwen2.5-VL-7B-Instruct", cache, TOOLS)
            self.assertEqual(client.call_count, 3)
            self.assertEqual(list(metadata(executor.tools)), list(TOOLS))
            executor.set_query_cache_dir(cache)
            python_tool = executor.tools["Python_Code_Generator_Tool"]
            with patch.object(
                ChatOpenAI, "__call__", return_value="```python\nprint(3+4)\n```"
            ):
                self.assertEqual(python_tool.execute("sum")["printed_output"], "7")

    def test_score(self):
        from unittest.mock import MagicMock
        from evaluation.score_vstar import score

        client = MagicMock()
        client.chat.completions.create.return_value.choices[
            0
        ].message.content = "ANSWER:(B)"
        self.assertEqual(
            score(client, {"query": "choice", "final_output": "second"}, "mock"), "B"
        )
