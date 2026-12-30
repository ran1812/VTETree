from .openai import ChatOpenAI


def create_llm_engine(model_string, use_cache=False, is_multimodal=True, **kwargs):
    if not model_string.startswith(("gpt-", "vllm-", "qwen")):
        raise ValueError("Use a gpt- model ID or prefix the served model ID with vllm-")
    return ChatOpenAI(
        model_string=model_string,
        use_cache=use_cache,
        is_multimodal=is_multimodal,
        **kwargs,
    )
