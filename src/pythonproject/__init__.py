from pathlib import Path

from manim import tempconfig

from pythonproject.scenes import HelloScene

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    config = {
        "quality": "medium_quality",
        "preview": True,  # open the video when rendering finishes
        "media_dir": str(PROJECT_ROOT / "media"),
    }
    with tempconfig(config):
        HelloScene().render()
