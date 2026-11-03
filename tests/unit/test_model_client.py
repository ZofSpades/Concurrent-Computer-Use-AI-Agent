"""Model client selection tests."""

from src.core.buffers import Command, Frame
from src.core.config import Config
from src.inference.model_client import (
    ClaudeClient,
    OllamaClient,
    build_model_client,
)


def test_auto_without_key_uses_local_model():
    cfg = Config(anthropic_api_key="")
    client = build_model_client(cfg)
    assert isinstance(client, OllamaClient)
    assert client.model_name == cfg.local_model
    assert client.base_url == cfg.ollama_url


def test_auto_with_key_uses_claude():
    cfg = Config(anthropic_api_key="test-key")
    client = build_model_client(cfg)
    assert isinstance(client, ClaudeClient)


def test_explicit_provider_wins():
    cfg = Config(anthropic_api_key="test-key", model_provider="ollama")
    assert isinstance(build_model_client(cfg), OllamaClient)
    cfg = Config(anthropic_api_key="", model_provider="anthropic")
    assert isinstance(build_model_client(cfg), ClaudeClient)


def test_qwen3_vl_coordinates_are_scaled_to_pixels():
    client = OllamaClient(Config().inference, model_name="qwen3-vl:2b-instruct")
    assert client.uses_relative_coordinates()
    frame = Frame(width=1024, height=640)
    cmd = Command(action="click", parameters={"coordinates": {"x": 500, "y": 828}})
    client.transform_command(cmd, frame)
    assert cmd.parameters["coordinates"] == {"x": 512, "y": 529}


def test_other_models_keep_pixel_coordinates():
    client = OllamaClient(Config().inference, model_name="gemma3:4b")
    assert not client.uses_relative_coordinates()
    frame = Frame(width=1024, height=640)
    cmd = Command(action="click", parameters={"coordinates": {"x": 500, "y": 300}})
    client.transform_command(cmd, frame)
    assert cmd.parameters["coordinates"] == {"x": 500, "y": 300}


def test_parser_accepts_flat_and_sloppy_coordinates():
    from src.inference.command_parser import CommandParser
    from src.execution.validators import get_coordinates

    parser = CommandParser()
    cmds = parser.extract_commands(
        '{"action":"click","x":500,"y":667,"confidence":0.9}\n'
        '{"action":"click","coordinates":{"x":[825,149],"confidence":0.95}}\n'
        "not json {" + '"action":"key","key":"enter",}'
    )
    assert len(cmds) == 3
    assert get_coordinates(cmds[0]) == (500, 667)
    assert get_coordinates(cmds[1]) == (825, 149)
    assert cmds[2].action == "key" and cmds[2].parameters["key"] == "enter"


def test_local_prompt_asks_for_all_steps_and_integer_grid():
    from src.inference.prompt_manager import local_system_prompt

    prompt = local_system_prompt(relative=True)
    assert "0 to 1000" in prompt
    assert "ONE integer" in prompt
    assert "ALL steps" in prompt
    assert "CENTRE" in prompt


def test_unknown_provider_raises():
    cfg = Config(model_provider="bogus")
    try:
        build_model_client(cfg)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
