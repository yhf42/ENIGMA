import os
import random


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def format_chat(tokenizer, user_text: str, enable_thinking: bool = False) -> str:
    if not hasattr(tokenizer, "apply_chat_template"):
        return user_text

    messages = []
    if enable_thinking:
        messages.append(
            {
                "role": "system",
                "content": "You are a helpful assistant. Think step by step.",
            }
        )
    messages.append({"role": "user", "content": user_text})

    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
