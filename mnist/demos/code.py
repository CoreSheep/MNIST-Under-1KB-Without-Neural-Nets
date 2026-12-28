"""Generate the README illustration directly from the runnable Python example."""

import html
import io
import keyword
import tokenize

from mnist.paths import MEDIA, ROOT


def function_lines(readme):
    block = readme.split("def f(X):", 1)[1].split("\npacked = ", 1)[0]
    return [
        line
        for line in ("def f(X):" + block).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def highlight(line):
    parts = []
    pos = 0
    for tok in tokenize.generate_tokens(io.StringIO(line).readline):
        color = None
        if tok.type == tokenize.STRING:
            color = "#c32f67"
        elif tok.type == tokenize.NUMBER or (
            tok.type == tokenize.OP and tok.string not in "()[],."
        ):
            color = "#5942a1"
        elif keyword.iskeyword(tok.string):
            color = "#7334a4"
        if color and tok.string:
            parts.append(html.escape(line[pos : tok.start[1]]))
            parts.append(f'<tspan fill="{color}">{html.escape(tok.string)}</tspan>')
            pos = tok.end[1]
    return "".join(parts) + html.escape(line[pos:])


def illustration():
    lines = function_lines((ROOT / "README.md").read_text())
    width = max(map(len, lines)) * 16 + 72
    height = len(lines) * 38 + 50
    rows = "\n".join(
        f'  <text x="{36 if i == 0 else 98}" y="{52 + i * 38}">{highlight(line.lstrip())}</text>'
        for i, line in enumerate(lines)
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <title>MNIST HOG classifier in Python</title>
  <rect width="100%" height="100%" rx="22" fill="#fff"/>
  <rect x="83" y="{height - 65}" width="{width - 100}" height="40" rx="8" fill="#f3efff"/>
  <g xml:space="preserve" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="26" fill="#19191d">
{rows}
  </g>
</svg>
'''


if __name__ == "__main__":
    MEDIA.mkdir(exist_ok=True, parents=True)
    (MEDIA / "classifier.svg").write_text(illustration())
