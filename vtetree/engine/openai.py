# Reference: https://github.com/zou-group/textgrad/blob/main/textgrad/engine/openai.py

try:
    from openai import OpenAI
except ImportError:
    raise ImportError(
        "If you'd like to use OpenAI models, please install the openai package by running `pip install openai`, and add 'OPENAI_API_KEY' to your environment variables."
    )

import base64
import json
import os
from typing import List, Union

import platformdirs
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from vtetree.models.global_tokens import add_tokens

from .base import CachedEngine, EngineLM


def should_retry_unknown_model(e):
    # 只匹配 unknown_model 错误
    msg = str(e).lower()

    return "unknown_model" in msg or "unknown model" in msg


class DefaultFormat(BaseModel):
    response: str


def validate_structured_output_model(model_string: str):
    """
    TODO: add more models that support structured outputs as follows:
    o3-mini-2025-01-31
    o4-mini-2025-04-16
    o1-2024-12-17
    o3-2025-04-16
    o1-pro-2025-03-19
    """
    # Ref: https://platform.openai.com/docs/guides/structured-outputs
    Structure_Output_Models = [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
    ]
    return any(x in model_string for x in Structure_Output_Models)


def validate_chat_model(model_string: str):
    return any(x in model_string for x in ["gpt"])


def validate_reasoning_model(model_string: str):
    # Ref: https://platform.openai.com/docs/guides/reasoning
    return any(
        x in model_string for x in ["o1", "o3", "o4"]
    ) and not validate_pro_reasoning_model(model_string)


def validate_pro_reasoning_model(model_string: str):
    # Ref: https://platform.openai.com/docs/guides/reasoning
    return any(x in model_string for x in ["o1-pro", "o3-pro", "o4-pro"])


class ChatOpenAI(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gpt-4o-mini-2024-07-18",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,  # disable cache for now
        **kwargs,
    ):
        """
        :param model_string:
        :param system_prompt:
        :param is_multimodal:
        """
        if "vllm" in model_string:
            model_string = model_string.replace("vllm-", "")
            self.vllm = True
        else:
            self.vllm = False

        if "qwen" in model_string:
            self.vllm = True

        self.model_string = model_string
        self.use_cache = use_cache
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal

        self.support_structured_output = validate_structured_output_model(
            self.model_string
        )
        self.is_chat_model = validate_chat_model(self.model_string)
        self.is_reasoning_model = validate_reasoning_model(self.model_string)
        self.is_pro_reasoning_model = validate_pro_reasoning_model(self.model_string)

        if self.use_cache:
            root = platformdirs.user_cache_dir("vtetree")
            cache_path = os.path.join(root, f"cache_openai_{self.model_string}.db")
            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)
            super().__init__(cache_path=cache_path)

        self.client = OpenAI(timeout=float(os.getenv("VTETREE_TIMEOUT", "120")))
        if self.vllm:
            self.is_chat_model = False

    @retry(
        retry=retry_if_exception(should_retry_unknown_model),
        wait=wait_random_exponential(min=1, max=5),
        stop=stop_after_attempt(5),
        reraise=True,  # 关键！
    )
    def _retry_core(self, content, system_prompt=None, **kwargs):
        # 这个函数不能捕获 Exception，否则 retry 看不到
        if isinstance(content, str):
            return self._generate_text(content, system_prompt=system_prompt, **kwargs)

        elif isinstance(content, list):
            if not self.is_multimodal:
                raise NotImplementedError(...)
            return self._generate_multimodal(
                content, system_prompt=system_prompt, **kwargs
            )

    def generate(self, content, system_prompt=None, **kwargs):
        # Preserve API exceptions instead of passing error dictionaries as model text.
        return self._retry_core(content, system_prompt=system_prompt, **kwargs)

    def _generate_text(
        self,
        prompt,
        system_prompt=None,
        temperature=0,
        max_tokens=4000,
        top_p=0.99,
        response_format=None,
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        if self.use_cache:
            cache_key = sys_prompt_arg + prompt
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        # Chat models given structured output format
        if (
            self.is_chat_model
            and self.support_structured_output
            and response_format is not None
        ):
            response = self.client.beta.chat.completions.parse(
                model=self.model_string,
                messages=[
                    {"role": "system", "content": sys_prompt_arg},
                    {"role": "user", "content": prompt},
                ],
                frequency_penalty=0,
                presence_penalty=0,
                stop=None,
                temperature=0.0,
                max_tokens=max_tokens,
                top_p=top_p,
                response_format=response_format,
            )
            response_text = response.choices[0].message.parsed

        # Chat models without structured outputs
        elif self.is_chat_model and (
            not self.support_structured_output or response_format is None
        ):
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=[
                    {"role": "system", "content": sys_prompt_arg},
                    {"role": "user", "content": prompt},
                ],
                frequency_penalty=0,
                presence_penalty=0,
                stop=None,
                temperature=0.0,
                max_tokens=max_tokens,
                top_p=top_p,
                seed=42,
            )
            response_text = response.choices[0].message.content

        # Reasoning models: currently only supports base response
        elif self.is_reasoning_model:
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=max_tokens,
                reasoning_effort="medium",
                seed=42,
            )
            # Workaround for handling length finish reason
            if response.choices[0].finish_reason == "length":
                response_text = "Token limit exceeded"
            else:
                response_text = response.choices[0].message.content

        # Reasoning models: Pro models using v1/completions
        elif self.is_pro_reasoning_model:
            response = self.client.responses.create(
                model=self.model_string,
                input=prompt,
                reasoning={"effort": "medium"},
            )
            response_text = response.output[1].content[0].text

        elif self.vllm:
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=max_tokens,
                seed=42,
                temperature=0.0,
            )
            # Workaround for handling length finish reason
            if response.choices[0].finish_reason == "length":
                response_text = "Token limit exceeded"
            else:
                response_text = response.choices[0].message.content

        if self.use_cache:
            self._save_cache(cache_key, response)

        add_tokens(response.usage.prompt_tokens, response.usage.completion_tokens)
        return response_text

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)

    def _format_content(self, content: List[Union[str, bytes]]) -> List[dict]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                base64_image = base64.b64encode(item).decode("utf-8")
                formatted_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    }
                )
            elif isinstance(item, str):
                formatted_content.append({"type": "text", "text": item})
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_multimodal(
        self,
        content: List[Union[str, bytes]],
        system_prompt=None,
        temperature=0,
        max_tokens=4000,
        top_p=0.99,
        response_format=None,
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        formatted_content = []
        seen_images = set()
        omitted_images = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                image_key = json.dumps(part.get("image_url"), sort_keys=True)
                if image_key in seen_images:
                    continue
                if len(seen_images) >= 50:
                    omitted_images += 1
                    continue
                seen_images.add(image_key)
            formatted_content.append(part)
        if omitted_images:
            print(
                f"IMAGE_LIMIT retained={len(seen_images)} omitted={omitted_images}",
                flush=True,
            )

        if self.use_cache:
            cache_key = sys_prompt_arg + json.dumps(formatted_content)
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none
        # Chat models given structured output format
        if (
            self.is_chat_model
            and self.support_structured_output
            and response_format is not None
        ):
            response = self.client.beta.chat.completions.parse(
                model=self.model_string,
                messages=[
                    {"role": "system", "content": sys_prompt_arg},
                    {"role": "user", "content": formatted_content},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            response_text = response.choices[0].message.parsed

        # Chat models without structured outputs
        elif self.is_chat_model and (
            not self.support_structured_output or response_format is None
        ):
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=[
                    {"role": "system", "content": sys_prompt_arg},
                    {"role": "user", "content": formatted_content},
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
                seed=42,
            )
            response_text = response.choices[0].message.content

        # Reasoning models: currently only supports base response
        elif self.is_reasoning_model:
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=[
                    {"role": "user", "content": formatted_content},
                ],
                max_completion_tokens=max_tokens,
                reasoning_effort="medium",
                seed=42,
            )
            # Workaround for handling length finish reason
            if response.choices[0].finish_reason == "length":
                response_text = "Token limit exceeded"
            else:
                response_text = response.choices[0].message.content

        # Reasoning models: Pro models using v1/completions
        elif self.is_pro_reasoning_model:
            response = self.client.responses.create(
                model=self.model_string,
                input=str(formatted_content),  # NOTE: simple string conversion for now
                reasoning={"effort": "medium"},
            )
            response_text = response.output[1].content[0].text

        elif self.vllm:
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=[
                    {"role": "system", "content": sys_prompt_arg},
                    {"role": "user", "content": formatted_content},
                ],
                max_completion_tokens=max_tokens,
                seed=42,
                temperature=0.0,
            )
            # Workaround for handling length finish reason
            if response.choices[0].finish_reason == "length":
                response_text = "Token limit exceeded"
            else:
                response_text = response.choices[0].message.content

        if self.use_cache:
            self._save_cache(cache_key, response_text)
        add_tokens(response.usage.prompt_tokens, response.usage.completion_tokens)
        return response_text
