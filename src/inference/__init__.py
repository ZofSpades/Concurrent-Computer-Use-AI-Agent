"""Inference layer - INFER loop and model integration."""

from .engine import InferenceEngine
from .model_client import ClaudeClient, OllamaClient, build_model_client
from .command_parser import CommandParser
from .prompt_manager import PromptManager

__all__ = [
    "InferenceEngine",
    "ClaudeClient",
    "OllamaClient",
    "build_model_client",
    "CommandParser",
    "PromptManager",
]
