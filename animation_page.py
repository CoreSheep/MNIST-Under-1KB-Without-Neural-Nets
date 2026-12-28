"""Combine the shared player, model-specific scenes and recorded samples into one HTML file."""

import json

from dataset import ROOT


def write_page(name, data):
    template = (ROOT / "web/inference.html").read_text()
    player = (ROOT / "web/player.js").read_text()
    scenes = (ROOT / "web" / (name + ".js")).read_text()
    script = player.replace("/*SCENES*/", scenes)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    html = template.replace("/*TRACE*/", payload).replace("/*SCRIPT*/", script)
    (ROOT / (name + ".html")).write_text(html)
