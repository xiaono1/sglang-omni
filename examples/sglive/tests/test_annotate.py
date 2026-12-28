"""Tests for opt-in on-screen annotation rendering, parsing, pixel conversion, and bar state."""

from __future__ import annotations

import json

import pytest
from gateway.bar.annotate import draw_annotations, layout_annotations, overlap_area
from gateway.bar.state import Bar
from gateway.executor import actions, model
from PIL import ImageFont


def test_draw_annotations_renders_box_circle_arrow_and_text_bubbles() -> None:
    font = ImageFont.load_default(14)
    badge_font = ImageFont.load_default(12)
    items = [
        {
            "type": "box",
            "bbox": [100, 120, 420, 220],
            "label": "边界条件多算了 1",
            "color": "red",
        },
        {
            "type": "circle",
            "bbox": [520, 260, 640, 360],
            "label": "这里可疑",
            "color": "amber",
        },
        {
            "type": "arrow",
            "from": [700, 500],
            "to": [600, 340],
            "label": "指向目标",
            "color": "blue",
        },
        {
            "type": "text",
            "at": [760, 660],
            "to": [400, 200],
            "text": "建议改为 i < input\n避免越界",
            "color": "green",
        },
    ]
    image = draw_annotations(items, (1280, 720), 1.0, font, badge_font)
    assert image.size == (1280, 720)
    assert image.mode == "RGBA"
    # Corners stay transparent while annotated areas have opaque pixels.
    assert image.getpixel((2, 2))[3] == 0
    assert image.getbbox() is not None


def test_parse_and_gate_annotate_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(actions, "ANNOTATE", False)
    assert not actions.is_command(
        'annotate {"items":[{"type":"box","bbox":[1,2,3,4]}]}'
    )
    assert not actions.is_command("clear_annotations")

    monkeypatch.setattr(actions, "ANNOTATE", True)
    line = 'annotate {"items":[{"type":"box","bbox":[100,200,300,400],"label":"Bug"}],"seconds":15}'
    assert actions.is_command(line)
    parsed = actions.parse_action(line)
    assert parsed == {
        "action": "annotate",
        "items": [{"type": "box", "bbox": [100, 200, 300, 400], "label": "Bug"}],
        "seconds": 15.0,
    }
    shorthand = 'annotate [{"type":"text","at":[500,500],"text":"看这里"}]'
    assert actions.is_command(shorthand)
    assert actions.parse_action(shorthand)["seconds"] == 10.0
    single = 'annotate {"type":"circle","bbox":[120,240,220,340],"label":"电源口","color":"red","seconds":15}'
    assert actions.is_command(single)
    assert actions.parse_action(single) == {
        "action": "annotate",
        "items": [
            {
                "type": "circle",
                "bbox": [120, 240, 220, 340],
                "label": "电源口",
                "color": "red",
            }
        ],
        "seconds": 15.0,
    }
    assert actions.is_command("clear_annotations")
    assert actions.parse_action("clear_annotations") == {"action": "clear_annotations"}


def test_from_pixels_scales_annotate_coordinates_for_pixel_models() -> None:
    client = model.ModelCalls.__new__(model.ModelCalls)
    client.model = "deepseek-flash"
    client.image_size = (1280, 720)
    action = {
        "action": "annotate",
        "items": [
            {"type": "box", "bbox": [128, 72, 640, 360], "label": "Box"},
            {"type": "arrow", "from": [640, 360], "to": [960, 540]},
            {"type": "text", "at": [640, 180], "to": [320, 180], "text": "Here"},
        ],
        "seconds": 10.0,
    }
    scaled = client.from_pixels(action)
    assert scaled["items"][0]["bbox"] == [100, 100, 500, 500]
    assert scaled["items"][1]["from"] == [500, 500]
    assert scaled["items"][1]["to"] == [750, 750]
    assert scaled["items"][2]["at"] == [500, 250]
    assert scaled["items"][2]["to"] == [250, 250]


def test_bar_state_tracks_and_clears_annotations() -> None:
    bar = Bar(chinese=True)
    bar.apply({"type": "session_state", "connected": True})
    items = [{"type": "box", "bbox": [100, 100, 300, 200], "label": "注意"}]
    view = bar.apply({"type": "annotate", "items": items, "seconds": 12})
    assert view.annotate_revision == 1
    assert view.annotate_seconds == 12.0
    assert json.loads(view.annotations_json) == items

    second = [
        {"type": "arrow", "from": [100, 100], "to": [200, 200], "label": "接这里"}
    ]
    appended = bar.apply(
        {"type": "annotate", "items": second, "seconds": 12, "append": True}
    )
    assert appended.annotate_revision == 2
    assert json.loads(appended.annotations_json) == items + second

    replaced = bar.apply(
        {"type": "annotate", "items": second, "seconds": 12, "append": False}
    )
    assert replaced.annotate_revision == 3
    assert json.loads(replaced.annotations_json) == second

    cleared = bar.apply({"type": "clear_annotations"})
    assert cleared.annotations_json == ""
    assert cleared.annotate_revision == 4

    view2 = bar.apply({"type": "annotate", "items": items, "seconds": 0})
    assert view2.annotate_seconds == 0.0
    stopped = bar.apply({"type": "stopped", "reason": "user"})
    assert stopped.annotations_json == ""
    assert stopped.annotate_revision == view2.annotate_revision + 1


def test_layout_annotations_separates_overlapping_bubbles() -> None:
    font = ImageFont.load_default(14)
    items = [
        {"type": "box", "bbox": [300, 300, 450, 360], "label": "第一个标注"},
        {"type": "text", "at": [360, 290], "to": [375, 330], "text": "第二个说明气泡"},
        {"type": "text", "at": [360, 290], "to": [410, 330], "text": "第三个说明气泡"},
    ]
    _, _, cards = layout_annotations(items, (1280, 720), 1.0, font)
    assert len(cards) == 3
    rects = [
        (c["left"], c["top"], c["left"] + c["w"], c["top"] + c["h"]) for c in cards
    ]
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            assert overlap_area(rects[i], rects[j]) == 0.0
