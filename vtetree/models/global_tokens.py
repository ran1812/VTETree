GLOBAL_INPUT_TOKENS = 0
GLOBAL_OUTPUT_TOKENS = 0


def reset_tokens():
    global GLOBAL_INPUT_TOKENS, GLOBAL_OUTPUT_TOKENS
    GLOBAL_INPUT_TOKENS = 0
    GLOBAL_OUTPUT_TOKENS = 0


def add_tokens(input_tokens, output_tokens):
    global GLOBAL_INPUT_TOKENS, GLOBAL_OUTPUT_TOKENS
    GLOBAL_INPUT_TOKENS += input_tokens
    GLOBAL_OUTPUT_TOKENS += output_tokens


def summary():
    return {
        "input": GLOBAL_INPUT_TOKENS,
        "output": GLOBAL_OUTPUT_TOKENS,
        "total": GLOBAL_INPUT_TOKENS + GLOBAL_OUTPUT_TOKENS,
    }
