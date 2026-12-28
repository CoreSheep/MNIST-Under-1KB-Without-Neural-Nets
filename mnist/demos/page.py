"""Combine the shared player, model-specific scenes and recorded samples into one HTML file."""

import json

from mnist.paths import DEMOS, WEB


def write_page(name, data):
    template = (WEB / "player.html").read_text()
    player = (WEB / "player.js").read_text()
    scenes = (WEB / (name + ".js")).read_text()
    script = player.replace("/*SCENES*/", scenes)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    html = template.replace("/*TRACE*/", payload).replace("/*SCRIPT*/", script)
    DEMOS.mkdir(exist_ok=True)
    (DEMOS / (name + ".html")).write_text(html)
