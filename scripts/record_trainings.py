"""Record outputs/animations/trainings.html as an animated picture for the README. It needs Chrome or Edge.

The page draws a single moment when its address contains ?t=, so every frame is a picture of one moment. Pictures are
taken several at a time, side by side in one window, because opening the browser is the slowest part, and at twice the
final size, so that thin lines stay smooth. The format is WebP because the 256 colors of a GIF are too few.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from volatility_forecasting import config

BROWSERS = ("chrome", "google-chrome", "chromium", "msedge", "C:/Program Files/Google/Chrome/Application/chrome.exe",
            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
WIDTH, HEIGHT = 960, 540
SCALE = 2  # size of the pictures relative to the final one
SIDE = 3  # pictures per side of the window
MOMENTS = np.linspace(0.6, 29.0, 288)  # seconds of the page, which lasts 30
MILLISECONDS = 70
QUALITY = 65
TEXT_SIZE = 1.35  # larger than on the page, because the picture is small


def find_browser() -> str:
    found = next((path for path in map(shutil.which, BROWSERS) if path), None)
    if found is None:
        raise SystemExit("Chrome or Edge is needed to record the page")
    return found


def pictures(browser: str, moments: np.ndarray, directory: Path) -> list[Image.Image]:
    """The page at each of the given moments."""
    page = (config.ANIMATIONS_DIR / "trainings.html").as_uri()
    frames = "".join(f'<iframe src="{page}?t={moment:.3f}&text={TEXT_SIZE}"></iframe>' for moment in moments)
    window, picture = directory / "window.html", directory / "window.png"
    window.write_text(f"<style>body{{margin:0;width:{SIDE * WIDTH}px;font-size:0;background:#05060b}}"
                      f"iframe{{border:0;width:{WIDTH}px;height:{HEIGHT}px}}</style>{frames}", encoding="utf-8")
    picture.unlink(missing_ok=True)
    subprocess.run([browser, "--headless=new", "--hide-scrollbars", f"--force-device-scale-factor={SCALE}",
                    "--enable-unsafe-swiftshader", f"--user-data-dir={directory / 'profile'}",
                    f"--window-size={SIDE * WIDTH},{SIDE * HEIGHT}", "--virtual-time-budget=5000",
                    f"--screenshot={picture}", window.as_uri()], check=True, capture_output=True, timeout=300)
    with Image.open(picture) as image:
        whole = image.convert("RGB")
    corners = [(column * WIDTH, row * HEIGHT) for row in range(SIDE) for column in range(SIDE)][:len(moments)]
    return [whole.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS,
                         box=(SCALE * x, SCALE * y, SCALE * (x + WIDTH), SCALE * (y + HEIGHT))) for x, y in corners]


def main() -> None:
    browser = find_browser()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        groups = [MOMENTS[start:start + SIDE ** 2] for start in range(0, len(MOMENTS), SIDE ** 2)]
        frames = [frame for group in groups for frame in pictures(browser, group, Path(directory))]
    frames[0].save(config.ANIMATIONS_DIR / "trainings.webp", save_all=True, append_images=frames[1:],
                   duration=MILLISECONDS, loop=0, quality=QUALITY, method=4)


if __name__ == "__main__":
    main()
