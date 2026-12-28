"""Generate an offline inspection page from the two fixed test prediction columns."""

import base64
import hashlib
import io
import json

import numpy as np
from PIL import Image

from mnist.dataset import mnist
from mnist.paths import DEMOS, MODELS, RESULTS, WEB


def build():
    images, labels = mnist("test")
    table = np.genfromtxt(RESULTS / "predictions980.csv", names=True, delimiter=",", dtype=int)
    stats = json.loads((RESULTS / "test980.json").read_text())["models"]
    np.testing.assert_array_equal(table["label"], labels)
    np.testing.assert_array_equal(table["index"], np.arange(len(labels)))
    for key, report in stats.items():
        program = (MODELS / f"{key}.py").read_bytes()
        if hashlib.sha256(program).hexdigest() != report["sha256"]:
            raise ValueError("Re-run python -m mnist.verify before creating the report.")
        np.testing.assert_equal((table[key] == labels).sum(), report["correct"])
    cnn = table["mnist980"]
    hog = table["mnist980_hog"]
    examples = []
    for i in np.flatnonzero((cnn != labels) | (hog != labels)).tolist():
        buf = io.BytesIO()
        Image.fromarray(images[i]).save(buf, format="PNG")
        examples.append(
            [i, int(labels[i]), int(cnn[i]), int(hog[i]), base64.b64encode(buf.getvalue()).decode()]
        )
    template = (WEB / "errors.html").read_text()
    html = template.replace("/*DATA*/", json.dumps(examples, separators=(",", ":")))
    for name, key in [("CNN", "mnist980"), ("HOG", "mnist980_hog")]:
        html = html.replace(name + "_SIZE", str(stats[key]["bytes"]))
        html = html.replace(name + "_SCORE", f"{stats[key]['accuracy']:.2%}")
    DEMOS.mkdir(exist_ok=True)
    (DEMOS / "errors.html").write_text(html)
    print(f"Saved {len(examples)} distinct test cases")


if __name__ == "__main__":
    build()
