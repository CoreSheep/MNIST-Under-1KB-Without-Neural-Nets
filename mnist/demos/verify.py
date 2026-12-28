"""Optional regression check of JS inference with Node 18 or newer."""

import subprocess

from mnist.dataset import mnist
from mnist.paths import DEMOS, RESULTS

if __name__ == "__main__":
    js = (DEMOS / "handwriting.html").read_text().split("<script>")[1].split("const $ = id =>")[0]
    js += r"""
    const fs = require('node:fs');
    const run = buildClassifier(data), x = fs.readFileSync(0);
    const rows = fs.readFileSync(process.argv[2], 'utf8').trim().split(/\r?\n/);
    const keys = rows.shift().split(',').slice(2);
    if (x.length !== rows.length*784) throw Error('Image count mismatch');
    const mismatch = Object.fromEntries(keys.map(k => [k, 0]));
    for (let i=0; i<rows.length; i++) {
      const result = run(x.subarray(i*784, (i+1)*784));
      const reference = rows[i].split(',').slice(2).map(Number);
      keys.forEach((key, j) => {
        const a = result[key];
        if (a.indexOf(Math.max(...a)) !== reference[j]) mismatch[key]++;
      });
    }
    console.log(rows.length, 'images. Differences from Python', mismatch);
    if (Object.values(mismatch).some(Boolean)) process.exitCode = 1;
    """
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "verify.cjs"
        path.write_text(js)
        subprocess.run(
            ["node", path, RESULTS / "predictions.csv"],
            input=mnist("test")[0].tobytes(),
            check=True,
        )
