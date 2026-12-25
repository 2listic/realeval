"""Render the PNGs and the video from visuals.html. Needs ffmpeg.

    uvx playwright install chromium-headless-shell   # once
    uv run --no-project --with playwright python docs/visuals/render.py [flow|traps|verdict|video ...]
"""

import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
FPS, WORKERS = 30, 5


def shoot(jobs):
    """Each job: (picture, time, file, scale)."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=jobs[0][3])
        page.goto((HERE / "visuals.html").as_uri() + "#flow")
        for name, t, out, _ in jobs:
            page.evaluate("([n, t]) => show(n, t)", [name, t])
            page.screenshot(path=out)
        browser.close()


if __name__ == "__main__":
    want = sys.argv[1:] or ["flow", "traps", "verdict", "video"]
    if stills := [(n, 0, str(HERE / f"{n}.png"), 2) for n in want if n != "video"]:
        shoot(stills)
    if "video" in want:
        with tempfile.TemporaryDirectory() as d:
            frames = [("video", i / FPS, f"{d}/{i:05}.png", 1.5) for i in range(33 * FPS)]
            with ProcessPoolExecutor(WORKERS) as pool:
                list(pool.map(shoot, [frames[i::WORKERS] for i in range(WORKERS)]))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{d}/%05d.png", "-c:v", "libx264",
                            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(HERE / "flow.mp4")], check=True)
