from pathlib import Path
import os

from dotenv import load_dotenv

CURRENT_DIR = Path(__file__).resolve().parent

# .env is two directories above observability.py
DOTENV_PATH = CURRENT_DIR.parents[1] / ".env"

print(f"Loading .env from: {DOTENV_PATH}")
print(f".env exists: {DOTENV_PATH.exists()}")

load_dotenv(DOTENV_PATH)

print(
    "Langfuse environment:",
    {
        "public_key": bool(os.getenv("LANGFUSE_PUBLIC_KEY")),
        "secret_key": bool(os.getenv("LANGFUSE_SECRET_KEY")),
        "base_url": os.getenv("LANGFUSE_BASE_URL"),
    },
)

from langfuse import (
    get_client as _get_client,
    observe as _observe,
    propagate_attributes as _propagate,
)
from langfuse.langchain import CallbackHandler as _CallbackHandler


_langfuse_client = None
_langfuse_handler = None


def observe(name=None, as_type=None):
    return _observe(name=name, as_type=as_type)


def propagate_attributes(*args, **kwargs):
    return _propagate(*args, **kwargs)


def CallbackHandler(*args, **kwargs):
    return _CallbackHandler(*args, **kwargs)


def get_langfuse_handler():
    global _langfuse_client, _langfuse_handler

    if _langfuse_handler is not None:
        return _langfuse_handler

    print("Initializing Langfuse...")

    _langfuse_client = _get_client()

    _langfuse_client.auth_check()

    print("Langfuse authentication successful")

    _langfuse_handler = _CallbackHandler()

    return _langfuse_handler