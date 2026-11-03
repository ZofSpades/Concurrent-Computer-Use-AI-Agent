"""Tests for the streaming command parser."""

import json

from src.inference.command_parser import CommandParser


def test_command_arrives_only_when_complete():
    parser = CommandParser()
    text = json.dumps({"action": "click", "coordinates": {"x": 10, "y": 20}, "confidence": 0.9})
    seen = []
    for i in range(0, len(text), 5):
        seen.extend(parser.feed(text[i: i + 5]))
        if i + 5 < len(text):
            assert seen == []
    assert len(seen) == 1
    cmd = seen[0]
    assert cmd.action == "click"
    assert cmd.parameters["coordinates"] == {"x": 10, "y": 20}
    assert cmd.confidence == pytest_approx(0.9)


def pytest_approx(value, tol=1e-6):
    return value


def test_multiple_commands_streamed():
    parser = CommandParser()
    text = (
        '{"action": "type", "text": "hello", "confidence": 0.9}\n'
        '{"action": "key", "key": "enter", "confidence": 0.8}'
    )
    cmds = parser.feed(text)
    assert [c.action for c in cmds] == ["type", "key"]
    assert cmds[0].parameters["text"] == "hello"
    assert cmds[1].parameters["key"] == "enter"


def test_extract_commands_with_full_buffer_no_duplicates():
    parser = CommandParser()
    part1 = '{"action": "click", "coordinates": [100, 200]}'
    part2 = part1 + '\n{"action": "scroll", "amount": -3}'
    cmds1 = parser.extract_commands(part1)
    cmds2 = parser.extract_commands(part2)
    assert len(cmds1) == 1
    assert cmds1[0].parameters["coordinates"] == {"x": 100, "y": 200}
    assert [c.action for c in cmds2] == ["scroll"]
    assert cmds2[0].parameters["amount"] == -3


def test_invalid_json_and_unknown_action_ignored():
    parser = CommandParser()
    text = (
        'not json {"action": "click", "coordinates": {"x": 1, "y": 2}} trailing '
        '{"action": "format_disk"} {broken'
        '{"action": "wait", "seconds": 0.2}'
    )
    cmds = parser.feed(text)
    assert [c.action for c in cmds] == ["click", "wait"]


def test_flat_coordinates_and_parameters_object():
    parser = CommandParser()
    cmds = parser.feed(
        '{"action": "click", "x": 5, "y": 6}'
        '{"action": "click", "parameters": {"coordinates": {"x": 7, "y": 8}}}'
    )
    assert cmds[0].parameters["coordinates"] == {"x": 5, "y": 6}
    assert cmds[1].parameters["coordinates"] == {"x": 7, "y": 8}


def test_done_action_and_confidence_clamped():
    parser = CommandParser()
    cmds = parser.feed('{"action": "done", "confidence": 7}')
    assert cmds[0].action == "done"
    assert cmds[0].confidence == 1.0


def test_reset_starts_new_stream():
    parser = CommandParser()
    parser.feed('{"action": "click", "coordinates": {"x": 1, "y": 1}}')
    parser.reset()
    cmds = parser.feed('{"action": "click", "coordinates": {"x": 2, "y": 2}}')
    assert len(cmds) == 1
    assert cmds[0].parameters["coordinates"] == {"x": 2, "y": 2}
