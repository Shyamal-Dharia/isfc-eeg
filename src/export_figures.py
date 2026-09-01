"""Copy generated figures into a tracked, web-sized `figures/` directory.

`derivatives/` is gitignored because it holds large regenerable data, so the
full-resolution figures there are invisible to git. This mirrors them into
`figures/` at a size suitable for browsing and for committing.
"""

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ROOT / "derivatives/connectivity/ICLABEL_COMPARISON/figures",
    ROOT / "derivatives/connectivity/CROSS_DATASET_SEED_IV_V_VII",
    ROOT / "derivatives/connectivity/V4_ICA_SWEEP",
]
DEST = ROOT / "figures"
MAX_WIDTH = 1400
QUALITY = 82


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--quality", type=int, default=QUALITY)
    args = parser.parse_args()

    DEST.mkdir(exist_ok=True)
    total = 0
    written = 0
    for source in SOURCES:
        if not source.exists():
            continue
        for path in sorted(source.glob("*.png")):
            image = Image.open(path).convert("RGB")
            width, height = image.size
            if width > args.max_width:
                image = image.resize(
                    (args.max_width, int(height * args.max_width / width)),
                    Image.LANCZOS,
                )
            out = DEST / f"{path.stem}.jpg"
            image.save(out, "JPEG", quality=args.quality, optimize=True)
            total += out.stat().st_size
            written += 1
    print(f"wrote {written} figures to {DEST} ({total / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
