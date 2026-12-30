"""Check Gradio API discovery without sending images or calling a VLM."""

import os
from pathlib import Path

from dotenv import load_dotenv
from gradio_client import Client

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
failed = []
for name, port in [
    ("GROUNDING_DINO_ADDRESS", 8081),
    ("DEPTH_ANYTHING_ADDRESS", 8082),
    ("SEGMENT_ADDRESS", 18080),
]:
    address = os.getenv(name, f"http://localhost:{port}/")
    try:
        client = Client(address, verbose=False, httpx_kwargs={"timeout": 10})
        endpoints = client.view_api(print_info=False, return_format="dict")
        if "/predict" not in endpoints["named_endpoints"]:
            raise ValueError("Missing /predict")
        print(f"OK  {name}  /predict")
    except Exception as error:
        failed.append(name)
        print(f"FAIL  {name}  {type(error).__name__}")
if failed:
    raise SystemExit("Check the service logs and .env for " + ", ".join(failed))
