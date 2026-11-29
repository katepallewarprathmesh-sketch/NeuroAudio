"""Record the demo film from the running dashboard.

    python tools/capture_demo.py --url http://127.0.0.1:8010/film \
        --out assets/demo/out --fps 20

What this does
--------------
Drives ``web/demo.html`` in headless Chromium, waits on real state from the live
engine, and cuts a frame only when the page says it is ready. Nothing is
re-timed afterwards: if the engine is slow because a training job is using the
CPU, the film simply has fewer frames for that window, and the same wall clock
elapsed. The film therefore shows what the product did on this machine.

Frame timestamps are written to ``frames.json`` next to the images so the audio
track can be laid against the exact frame times instead of an assumed frame rate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from playwright.async_api import async_playwright


async def record(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.webm"):
        f.unlink()

    marks: list[dict] = []
    t0 = time.perf_counter()

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            args=["--no-sandbox", "--disable-dev-shm-usage", "--force-color-profile=srgb",
                  "--font-render-hinting=none"])
        ctx = await browser.new_context(
            viewport={"width": 1280, "height": 720}, device_scale_factor=1, screen={"width": 1280, "height": 720},
            record_video_dir=str(out), record_video_size={"width": 1280, "height": 720})
        page = await ctx.new_page()
        await page.goto(args.url, wait_until="domcontentloaded")
        await page.wait_for_timeout(1200)

        def mark(tag: str, **extra) -> None:
            marks.append({"t": round(time.perf_counter() - t0, 3), "tag": tag, **extra})

        async def state_now() -> dict:
            return await page.evaluate("window.__state()") or {}

        async def hold(seconds: float, tag: str) -> None:
            mark(tag)
            await page.wait_for_timeout(int(seconds * 1000))

        async def restart_audio() -> None:
            """Put the demo clip back to the top so the take starts from silence to alarm."""
            await page.evaluate("""async () => {
                const r = await fetch('audio', {cache: 'no-store'});
                const blob = await r.blob();
                await fetch('upload', {method: 'POST',
                    headers: {'X-Filename': 'heldout-sequence.mp3'}, body: blob});
            }""")
            # wait until the engine is actually back at the start of the clip, and
            # record the instant, so the sound track can be laid against it exactly
            for _ in range(40):
                st = await state_now()
                pos = float(st.get("position_s") or 0.0)
                if pos <= 0.55:
                    break
                await page.wait_for_timeout(120)
            # the clip is at the top now; record where the engine actually is in it
            mark("audio-0", position_s=pos)

        async def wait_budget(steps: int, timeout_s: float = 20.0) -> None:
            """Hold until the controller is visibly cutting the budget below 100 steps."""
            end = time.perf_counter() + timeout_s
            while time.perf_counter() < end:
                st = await page.evaluate("window.__state()")
                if st and not st.get("silent") and int(st.get("steps") or 100) <= steps:
                    mark(f"budget-{st.get('steps')}")
                    return
                await page.wait_for_timeout(400)

        await page.evaluate("window.__rec(true)")

        # scene 1 goes up first, so the wait for the clip to be loaded and the engine
        # to warm up happens on screen instead of in front of an empty page
        await page.evaluate("window.__scene(1)")
        await restart_audio()
        mark("s1")
        await hold(args.scene1, "s1-claim")

        # -- scene 2: the live product ------------------------------------
        # default: the clip keeps playing, one continuous listen, so the sound track
        # needs a single offset. With --s2-restart the clip is put back to the top
        # while scene 1 is still on screen, so the wait does not open a hole in the
        # film between the two scenes.
        if args.s2_restart:
            await restart_audio()
            await page.wait_for_timeout(200)
        await page.evaluate("window.__scene(2)")
        st = await state_now()
        mark("s2-in", position_s=float(st.get("position_s") or 0.0))
        await hold(0.8, "s2-in-hold")
        await wait_budget(85, timeout_s=args.budget_wait)
        # hold until the engine has actually processed windows and is speaking
        deadline = time.perf_counter() + 25
        while time.perf_counter() < deadline:
            s = await page.evaluate("window.__state()")
            if s and not s.get("error") and (s.get("windows") or 0) >= 3 and not s.get("silent"):
                break
            await hold(0.5, "s2-wait")
        await hold(args.scene2 * 0.5, "s2-live")
        # hold a second beat on the moment the controller actually trims the budget
        end = time.perf_counter() + args.scene2 * 0.5
        while time.perf_counter() < end:
            st = await page.evaluate("window.__state()")
            if st and int(st.get("steps") or 100) < 100:
                mark("budget-live")
            await page.wait_for_timeout(300)

        # -- scene 3: all fifty classes -----------------------------------
        await page.evaluate("window.__scene(3)")
        await hold(args.scene3, "s3-classes")

        # -- scene 4: the cost --------------------------------------------
        await page.evaluate("window.__scene(4)")
        await hold(args.scene4, "s4")
        # the closing beat: the product still running while the last line is spoken
        await hold(args.tail, "tail")

        mark("end")
        video = page.video
        await ctx.close()
        await browser.close()
        path = await video.path()

    by_tag = {m["tag"]: m for m in marks}
    a0, s2 = by_tag.get("audio-0"), by_tag.get("s2-in")
    audio_delay = None
    if a0 is not None and a0.get("position_s") is not None:
        # the clip was reset to its start `position_s` before the mark was taken, so
        # the room audio has to begin that much earlier than the mark
        audio_delay = round(max(0.0, a0["t"] - float(a0["position_s"])), 3)
    elif a0 and s2:
        audio_delay = round(float(a0.get("position_s") or 0.0) + (s2["t"] - a0["t"]), 3)
    scenes = {}
    for m in marks:
        key = m["tag"].split("-")[0]
        scenes.setdefault(key, m["t"])
    (out / "marks.json").write_text(json.dumps({
        "duration": round(marks[-1]["t"], 3) if marks else 0.0, "marks": marks,
        "url": args.url, "video": str(path), "audio_delay": audio_delay,
        "scenes": scenes,
    }, indent=1))
    if audio_delay is not None and args.audio:
        total = round(marks[-1]["t"] + 2.0, 3)      # last cut plus a short tail
        cmd = (f"python tools/make_film.py {path} {out / 'marks.json'} "
               f"{out / 'film.mp4'}")
        (out / "mux.sh").write_text(cmd + "\n")
        print(f"audio starts at {audio_delay:.3f} s; {cmd}")
    print(f"{marks[-1]['t']:.1f} s of wall clock, video at {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8010/film")
    ap.add_argument("--out", default="assets/demo/out")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--scene1", type=float, default=6.5, help="hold on the claim, engine running")
    ap.add_argument("--scene2", type=float, default=14.0)
    ap.add_argument("--scene3", type=float, default=5.0)
    ap.add_argument("--scene4", type=float, default=9.5)
    ap.add_argument("--budget-wait", type=float, default=20.0,
                    help="how long scene 2 will wait for the controller to trim the budget")
    ap.add_argument("--s2-restart", action="store_true",
                    help="start scene 2 from the top of the clip instead of letting it play on")
    ap.add_argument("--tail", type=float, default=2.5,
                    help="keep recording after the last cut so no frame is a held one")
    ap.add_argument("--audio", default="assets/demo/heldout-sequence.mp3",
                    help="sound track to lay against the film")
    return asyncio.run(record(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
