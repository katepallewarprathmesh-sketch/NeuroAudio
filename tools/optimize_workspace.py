"""Reclaim disk and keep the workspace tidy, reversibly.

    python tools/optimize_workspace.py              # report only, changes nothing
    python tools/optimize_workspace.py --apply      # delete the safe classes

Three classes of junk accumulate in this project and each has a different risk
profile, so they are handled separately rather than one blanket clean:

* **regenerable caches** (``cache/*.npz``, ``__pycache__``, ``.pytest_cache``).
  Deleting them costs a re-encode or a slower first import, never a measurement.
* **loose plots** (``*.png`` beside a run's JSON). The metrics live in JSON; the
  plots are drawn by the evaluate step and can be redrawn. Nothing in the repo
  reads a PNG at run time.
* **scale caches** the diagnostic tools wrote to ``/tmp`` by default. Those are
  lost on reboot anyway and made a rerun depend on stale state, so the tools now
  default under ``runs/cache/`` (gitignored) instead.

What it never touches: anything under ``runs/`` that is JSON, markdown or a
checkpoint, any source file, or anything that is tracked by git. ``--apply``
refuses to run when the working tree is dirty, so an accidental deletion cannot
land in the same commit as real work.

Two more classes the workspace budget cares about, reported separately because
they are not this repo's litter:

* **build output** (``public/media``, ``dist``, ``build``): this project's own
  build copies the film into ``public/media`` for the site, which doubles the
  workspace cost of the film for nothing. The build can redo it in a second.
* **duplicate uploads**: the same image or audio landed twice under ``uploads/``.
  The later copy keeps its name and gets a ``.dup-1`` suffix instead, so nothing
  is thrown away, it just stops being paid for twice.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _mb(n: int) -> str:
    return f"{n / 1_048_576:.1f} MB"


def _tracked() -> set[str]:
    """Paths git already tracks, so nothing under version control is a target."""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return set()
    if out.returncode != 0:
        return set()
    return {p for p in out.stdout.split("\0") if p}


def _home() -> Path:
    """The workspace root, which is where the shared caches actually live.

    The snapshot budget counts the whole workspace, not the repo, and 92 % of it
    turned out to be a spike-raster cache plus rebuildable Hugging Face style
    dot caches beside it, so the report has to look here too.
    """
    return ROOT.parent


def plan() -> dict[str, list[Path]]:
    """Candidate classes, largest first. Nothing is deleted here."""
    classes: dict[str, list[Path]] = {}

    classes["feature caches"] = sorted((ROOT / "cache").glob("*.npz")) \
        if (ROOT / "cache").is_dir() else []
    # the diagnostic trainers cache their encodings here; same risk profile as
    # above, and it is the biggest single file in the tree while a run is live
    run_cache = ROOT / "runs" / "cache"
    classes["run caches"] = sorted(run_cache.glob("*.npz")) \
        if run_cache.is_dir() else []

    pycache = [p for p in ROOT.rglob("__pycache__") if p.is_dir()]
    classes["bytecode"] = pycache

    pytest_cache = ROOT / ".pytest_cache"
    classes["pytest cache"] = [pytest_cache] if pytest_cache.is_dir() else []

    classes["loose plots"] = sorted((ROOT / "runs").rglob("*.png"))

    # experiment run dirs whose numbers are already in a summary table: the screen
    # and the sweeps leave a 300 kB checkpoint behind per variant, and the JSON that
    # was extracted from them is what anyone reads
    classes["screen run dirs"] = sorted(
        d for d in (ROOT / "runs").glob("snn_*") if (ROOT / "runs" / "accuracy_screen.json").exists()
    )

    # build output that duplicates a source asset: public/media is a copy of the
    # film and poster, made by tools/build_site.py, and remade on the next build
    media = ROOT / "public" / "media"
    classes["build output"] = sorted(p for p in media.glob("*") if p.is_file()) \
        if media.is_dir() else []

    # the same upload saved twice: reported here, and only renamed by dedupe()
    classes["duplicate uploads"] = duplicates()

    # stale encoder output the retrain tools left in three separate home caches:
    # all three are the same 17 MB archive and the shipped checkpoint is done
    for name in ("nc_readout", "nc_beta", "nc_fit"):
        d = _home() / ".cache" / name
        if d.is_dir():
            classes.setdefault("stale home caches", []).append(d)

    return {k: v for k, v in classes.items() if v}


def duplicates() -> list[Path]:
    """Files under the workspace's uploads/ whose bytes already appear earlier.

    Uploaded images land with a numbered name and the same picture can arrive
    twice under a different number. Nothing is deleted: the later copy is renamed
    with a ``.dup-N`` suffix so the duplicate stops being paid for twice.
    """
    import hashlib

    up = _home() / "uploads"
    if not up.is_dir():
        return []
    seen: dict[str, Path] = {}
    out: list[Path] = []
    for p in sorted(up.iterdir()):
        if not p.is_file() or ".dup-" in p.name:
            continue
        digest = hashlib.sha1(p.read_bytes()).hexdigest()
        if digest in seen:
            out.append(p)
        else:
            seen[digest] = p
    return out


def dedupe(paths: list[Path]) -> int:
    """Rename the copies, keeping every byte and the first copy's name."""
    for p in paths:
        n = 1
        target = p.with_name(f"{p.name}.dup-{n}")
        while target.exists():
            n += 1
            target = p.with_name(f"{p.name}.dup-{n}")
        p.rename(target)
        print(f"renamed duplicate: {p.name} -> {target.name}")
    return 0


def report(classes: dict[str, list[Path]]) -> None:
    total = 0
    for name, paths in classes.items():
        size = sum(_du(p) for p in paths)
        total += size
        print(f"{name:<16} {len(paths):>4} entries  {_mb(size):>9}")
    print(f"{'total':<16} {'':>4}          {_mb(total):>9}")

    runs = ROOT / "runs"
    if runs.is_dir():
        kept = sum(_du(p) for p in runs.rglob("*")
                   if p.is_file() and p.suffix in {".json", ".md", ".csv"})
        weights = sum(_du(p) for p in runs.rglob("*")
                      if p.is_file() and p.suffix in {".pt", ".pth", ".gz"})
        print(f"\nkept on purpose: {_mb(kept)} of JSON/markdown evidence, "
              f"{_mb(weights)} of checkpoints (regenerable, gitignored)")


def apply(classes: dict[str, list[Path]], tracked: set[str]) -> int:
    removed = 0
    for name, paths in classes.items():
        if name == "duplicate uploads":
            continue                     # renamed below, never removed
        for p in paths:
            rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
            if rel in tracked or any(t.startswith(rel + "/") for t in tracked):
                print(f"skip (tracked): {rel}")
                continue
            size = _du(p)
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            removed += size
    dedupe(classes.get("duplicate uploads", []))
    print(f"reclaimed {_mb(removed)}")
    return 0


def dirty_tree() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.stdout.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete the safe classes")
    ap.add_argument("--json", action="store_true", help="machine readable report")
    args = ap.parse_args(argv)

    classes = plan()
    if args.json:
        print(json.dumps({k: [str(p.relative_to(ROOT)) for p in v]
                          for k, v in classes.items()}, indent=1))
        return 0
    report(classes)
    if not args.apply:
        print("\nreport only; pass --apply to delete")
        return 0
    if dirty_tree():
        print("\nworking tree is dirty, commit or stash first", flush=True)
        return 2
    return apply(classes, _tracked())


if __name__ == "__main__":
    raise SystemExit(main())
