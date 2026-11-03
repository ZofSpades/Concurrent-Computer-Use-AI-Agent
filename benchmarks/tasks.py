"""The 10 benchmark tasks."""

from dataclasses import dataclass, field
from typing import Callable, List

from .sim_env import Event, SimScene, make_scene


@dataclass
class BenchmarkTask:
    name: str
    description: str
    scene_name: str
    events: List[Event]  # voice transcript events with delays
    verify: Callable[[SimScene, int], bool]  # (scene, api_calls) -> success
    duration: float = 0.0  # > 0 for idle tasks: no command for this many seconds
    fail_first_click: bool = False
    timeout: float = 6.0
    latency_relevant: bool = True

    def make_scene(self) -> SimScene:
        return make_scene(self.scene_name)


def _clicked(scene: SimScene, name: str) -> bool:
    return name in scene.state["clicked"]


BENCHMARK_TASKS: List[BenchmarkTask] = [
    BenchmarkTask(
        name="simple_click",
        description="Click a large button",
        scene_name="buttons",
        events=[Event(0.15, "Click the submit button")],
        verify=lambda s, calls: _clicked(s, "submit"),
    ),
    BenchmarkTask(
        name="form_fill",
        description="Type text in an input field",
        scene_name="form",
        events=[Event(0.15, "Type 'hello world' in the name field")],
        verify=lambda s, calls: "hello world" in s.state["typed"],
    ),
    BenchmarkTask(
        name="multi_step",
        description="Focus a field, type, press enter",
        scene_name="browser",
        events=[Event(0.15, "Search for 'AI news'")],
        verify=lambda s, calls: "AI news" in s.state["typed"] and "enter" in s.state["keys"],
    ),
    BenchmarkTask(
        name="dynamic_ui",
        description="Click an element that just appeared",
        scene_name="notification",
        events=[Event(0.15, "Click the notification")],
        verify=lambda s, calls: _clicked(s, "notif"),
    ),
    BenchmarkTask(
        name="interruption",
        description="Change the command mid-sentence",
        scene_name="buttons",
        events=[
            Event(0.15, "Click the red button"),
            Event(0.10, "No, click the blue button"),
        ],
        # Must click blue and never click red.
        verify=lambda s, calls: _clicked(s, "blue") and not _clicked(s, "red"),
    ),
    BenchmarkTask(
        name="rapid_fire",
        description="Click increment three times",
        scene_name="counter",
        events=[Event(0.15, "Click increment three times")],
        verify=lambda s, calls: s.state["counter"] >= 3,
    ),
    BenchmarkTask(
        name="precision_click",
        description="Click a small 10x10 element",
        scene_name="tiny",
        events=[Event(0.15, "Click the tiny button")],
        verify=lambda s, calls: _clicked(s, "tiny"),
    ),
    BenchmarkTask(
        name="context_switch",
        description="Switch window and type",
        scene_name="windows",
        events=[Event(0.15, "Switch to Notepad and type 'test'")],
        verify=lambda s, calls: _clicked(s, "notepad") and "test" in s.state["typed"],
    ),
    BenchmarkTask(
        name="error_recovery",
        description="First click fails, user repeats the command",
        scene_name="dialog",
        events=[
            Event(0.15, "Click the OK button"),
            Event(1.20, "Click the OK button"),
        ],
        verify=lambda s, calls: _clicked(s, "ok"),
        fail_first_click=True,
        timeout=8.0,
    ),
    BenchmarkTask(
        name="idle_efficiency",
        description="No command for 3 seconds: count API calls",
        scene_name="static",
        events=[],
        verify=lambda s, calls: calls < 5,
        duration=3.0,
        latency_relevant=False,
    ),
]
