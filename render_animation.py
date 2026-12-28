"""Render bilingual README GIFs and MP4s using the same offline HTML canvas."""

import argparse
import base64
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
FPS = 24
DRAW = """seconds => {
    frame(seconds);
    return document.getElementById('stage').toDataURL('image/png').split(',')[1];
}"""


def render(page, lang, name):
    page.goto((ROOT / (name + ".html")).as_uri() + f"?lang={lang}&render")
    length = page.evaluate("total")
    stem = name if lang == "en" else name + ".zh-CN"
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    # Downsample the original lossless frames for GIF, avoiding H.264 noise.
    filters = (
        "[0:v]fps=12,scale=960:520:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=192:stats_mode=full[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle[anim]"
    )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-vcodec",
        "png",
        "-i",
        "pipe:0",
        "-filter_complex",
        filters,
        "-map",
        "0:v",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / (stem + ".mp4")),
        "-map",
        "[anim]",
        "-loop",
        "0",
        str(out / (stem + ".gif")),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in range(length * FPS):
            encoder.stdin.write(base64.b64decode(page.evaluate(DRAW, i / FPS)))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"FFmpeg failed with exit status {encoder.returncode}")
    print("Rendered", stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--channel", default="chromium", help="Use chrome for an installed Google Chrome"
    )
    parser.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    parser.add_argument("--model", choices=("hog", "cnn"), default="hog")
    args = parser.parse_args()
    if args.model == "hog":
        from make_hog_animation import build

        name = "hog"
    else:
        from make_animation import build

        name = "inference"
    build()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page()
        for lang in ("en", "zh") if args.lang == "both" else (args.lang,):
            render(page, lang, name)
        browser.close()
