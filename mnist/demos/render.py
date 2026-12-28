"""Render bilingual overview PNGs, README GIFs and MP4s using the same offline HTML canvas."""

import argparse
import base64
import subprocess

from playwright.sync_api import sync_playwright

from mnist.paths import DEMOS, MEDIA

FPS = 24
DRAW = """seconds => {
    frame(seconds);
    return document.getElementById('stage').toDataURL('image/png').split(',')[1];
}"""


def render(page, lang, name):
    suffix = "" if lang == "en" else ".zh-CN"
    MEDIA.mkdir(exist_ok=True, parents=True)
    if name == "hog":
        page.goto((DEMOS / "training.html").as_uri() + f"?lang={lang}&render")
        page.screenshot(path=str(MEDIA / ("training" + suffix + ".png")))
    page.goto((DEMOS / (name + ".html")).as_uri() + f"?lang={lang}&render")
    length = page.evaluate("total")
    stem = name + suffix
    page.evaluate("poster()")
    poster = page.evaluate("document.getElementById('stage').toDataURL('image/png').split(',')[1]")
    (MEDIA / (stem + ".png")).write_bytes(base64.b64decode(poster))
    # Downsample the original lossless frames for GIF, avoiding H.264 noise.
    filters = (
        "[0:v]fps=12,scale=960:540:flags=lanczos,split[a][b];"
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
        str(MEDIA / (stem + ".mp4")),
        "-map",
        "[anim]",
        "-loop",
        "0",
        str(MEDIA / (stem + ".gif")),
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
        from mnist.demos.hog import build
    else:
        from mnist.demos.cnn import build

    build()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        for lang in ("en", "zh") if args.lang == "both" else (args.lang,):
            render(page, lang, args.model)
        browser.close()
