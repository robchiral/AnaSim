"""Record the guided TIVA induction in the browser interface as the README GIF.

    pip install playwright pillow
    playwright install chromium
    python scripts/capture_demo.py
"""

import argparse
import io
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anasim.local import LocalServer  # noqa: E402

VIEWPORT = {"width": 1440, "height": 810}
SPEED = 10
# Pauses, in real seconds, so each click is visible before the next.
SETTLE_S = 0.4
NAVIGATE_S = 0.5
CONTINUE_S = 0.5
END_HOLD_S = 2.0

# A fading ring at each click, since screenshots do not show the pointer.
CLICK_MARKER = """
addEventListener("pointerdown", (event) => {
  for (const prev of document.querySelectorAll(".click-ring")) prev.remove();
  const ring = document.createElement("div");
  ring.className = "click-ring";
  Object.assign(ring.style, {
    position: "fixed", left: `${event.clientX - 18}px`, top: `${event.clientY - 18}px`,
    width: "36px", height: "36px", borderRadius: "50%", border: "3px solid #FFD54A",
    pointerEvents: "none", zIndex: 1000, transition: "opacity 0.6s", opacity: "1",
  });
  document.body.append(ring);
  setTimeout(() => { ring.style.opacity = "0"; }, 300);
  setTimeout(() => ring.remove(), 1000);
}, true);
"""


def enter(field, value):
    field.click()
    field.fill(str(value))
    field.blur()


def drug_card(page, name):
    label = page.locator(".drug-name", has_text=re.compile(rf"^{re.escape(name)}$"))
    card = page.locator(".drug-card").filter(has=label)
    if card.get_attribute("open") is None:
        card.locator("summary").click()
    return card


def start_infusion(page, name, rate):
    card = drug_card(page, name)
    enter(card.locator(".rate"), rate)
    card.get_by_role("button", name="Apply", exact=True).click()


def give_bolus(page, name, amount):
    card = drug_card(page, name)
    enter(card.locator(".bolus-amount"), amount)
    card.locator(".bolus .btn").click()


def induce(page):
    give_bolus(page, "Propofol", 150)
    start_infusion(page, "Propofol", 120)


def begin_maintenance(page):
    # The objective opens Medications to check the infusions; the flow is on Machine.
    page.click('.tabs [data-tab="Machine"]')
    enter(page.locator("#c-o2"), 1)
    enter(page.locator("#c-air"), 1)
    page.locator(".fresh-gas-settings").get_by_role("button", name="Apply", exact=True).click()
    page.click('.tabs [data-tab="Medications"]')
    if int(page.text_content("#v-bis")) < 40:
        start_infusion(page, "Propofol", 90)
        start_infusion(page, "Remifentanil", 0.1)
    if int(page.text_content("#v-art-map")) < 65:
        give_bolus(page, "Phenylephrine", 100)


def preoxygenate(page):
    enter(page.locator("#c-o2"), 10)
    page.locator(".fresh-gas-settings").get_by_role("button", name="Apply", exact=True).click()


def mask_ventilate(page):
    drawer = page.locator("#manual-vent-module")
    if drawer.get_attribute("open") is None:
        drawer.locator("summary").click()
    enter(page.locator("#c-apl"), 20)
    page.locator(".manual-ventilation").get_by_role("button", name="Apply", exact=True).click()
    page.click("#c-bag")


# Objectives not listed here complete by waiting.
ACTIONS = {
    "APPLY_MASK": lambda page: page.click('#c-airway [data-value="Mask"]'),
    "SET_FGF_PREOX": preoxygenate,
    "START_ANALGESIA": lambda page: start_infusion(page, "Remifentanil", 0.15),
    "INDUCE": induce,
    "GIVE_NMB": lambda page: give_bolus(page, "Rocuronium", 50),
    "MASK_VENTILATE": mask_ventilate,
    "INTUBATE": lambda page: page.click('#c-airway [data-value="ETT"]'),
    "CONFIRM_ETT": lambda page: page.click("#c-vent-power"),
    "MAINTENANCE": begin_maintenance,
}


def current_step(server):
    with server.lock:
        session = server.session
        if session.step_index >= len(session.scenario):
            return None
        return session.scenario[session.step_index]


def start_session(page, url):
    page.goto(url)
    page.check('input[name="session"][value="case"]')
    page.check('input[name="guidance"][value="guided"]')
    page.check('input[name="scenario_id"][value="induction_tiva"]')
    page.click("#setup-start")
    page.wait_for_selector("#app", state="visible")
    page.click(f'.speed-preset[data-speed="{SPEED}"]')
    page.click("#run")
    # Fill the 20-second waveform sweeps so the first frame, shown while the GIF loads, is complete.
    page.wait_for_timeout(2000)


def record(server, page, fps, max_duration):
    """Complete each objective through the page, capturing frames on a fixed clock."""
    frames = []
    interval = 1.0 / fps
    started = next_frame = time.monotonic()
    step_id, phase, phase_start = None, "settle", started
    done_at = None
    last_support_at = started
    while True:
        now = time.monotonic()
        if now >= next_frame:
            frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            next_frame = max(next_frame + interval, now)
        if now - started > max_duration:
            step = current_step(server)
            status = page.text_content("#step-status")
            raise RuntimeError(f"Capture timed out at {step.id if step else 'the end'}: {status}")

        step = current_step(server)
        if step is None:
            if done_at is None:
                done_at = now  # The completed case opens its debrief.
            if now - done_at >= END_HOLD_S:
                return frames
        elif step.id != step_id:
            step_id, phase, phase_start = step.id, "settle", now
        elif phase == "settle" and now - phase_start >= SETTLE_S:
            if step.target_tab and page.is_visible("#step-target"):
                page.click("#step-target")
            phase, phase_start = "navigate", now
        elif phase == "navigate" and now - phase_start >= NAVIGATE_S:
            if step.id in ACTIONS:
                ACTIONS[step.id](page)
                if step.id == "MAINTENANCE":
                    last_support_at = time.monotonic()
            phase, phase_start = "wait", now
        elif phase == "wait":
            if page.is_enabled("#step-next"):
                if step.id == "CONFIRM_LOC":
                    page.click("#c-exam-neuro")
                phase, phase_start = "continue", now
            elif (
                step.id == "MAINTENANCE"
                and now - last_support_at >= 2.5
                and int(page.text_content("#v-art-map")) < 65
            ):
                give_bolus(page, "Phenylephrine", 100)
                last_support_at = time.monotonic()
        elif phase == "continue" and now - phase_start >= CONTINUE_S:
            page.click("#step-next")
            phase = "advanced"
        time.sleep(0.01)


def save_gif(frames, path, fps):
    width, height = frames[0].size
    # One palette for every frame avoids color flicker between frames.
    samples = frames[:: max(1, len(frames) // 12)][:12]
    sheet = Image.new("RGB", (width, height * len(samples)))
    for index, frame in enumerate(samples):
        sheet.paste(frame, (0, height * index))
    palette = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(
        path, save_all=True, append_images=indexed[1:], duration=round(1000 / fps), loop=0, optimize=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "images" / "anasim_demo.gif")
    parser.add_argument("--width", type=int, default=1200, help="GIF width in pixels")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--max-duration", type=float, default=90.0, help="Capture time limit in seconds")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as recordings, LocalServer(recordings_dir=recordings) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            # Render at the GIF size rather than resampling screenshots.
            page = browser.new_page(viewport=VIEWPORT, device_scale_factor=args.width / VIEWPORT["width"])
            page.add_init_script(CLICK_MARKER)
            start_session(page, server.url)
            frames = record(server, page, args.fps, args.max_duration)
            browser.close()
        server.shutdown()

    save_gif(frames, args.output, args.fps)
    size_mb = args.output.stat().st_size / 1e6
    print(f"Saved {args.output} ({len(frames)} frames, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
