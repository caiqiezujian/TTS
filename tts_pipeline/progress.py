"""Read an active TTS run without starting workers or changing the job ledger."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
import time


def duration(seconds):
    if seconds is None:
        return "--:--:--"
    minutes, seconds = divmod(math.ceil(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Rate:
    """Rolling throughput from observed changes, excluding pre-existing results."""

    def __init__(self):
        self.samples = deque()

    def update(self, now, done, total):
        if self.samples and done < self.samples[-1][1]:
            self.samples.clear()  # A restart can requeue previously failed jobs.
        self.samples.append((now, done))
        while len(self.samples) > 2 and self.samples[1][0] <= now - 180:
            self.samples.popleft()
        start, baseline = self.samples[0]
        speed = (done - baseline) / (now - start) if now > start else 0
        eta = 0 if total and done == total else (total - done) / speed if speed else None
        return speed, eta


def snapshot(output):
    database = output / "state.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"Missing {database}. Check the running task's output.dir or --output-dir.")
    # Do not construct Ledger: opening the writable coordinator would requeue
    # running jobs. mode=ro still observes changes committed in the WAL.
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        counts = dict(db.execute("SELECT status, count(*) FROM jobs GROUP BY status"))
    return counts


def monitor(output, interval):
    rate = Rate()
    resolved = output / "config.resolved.json"
    settings = json.loads(resolved.read_text(encoding="utf-8")) if resolved.is_file() else {}
    audio = output / settings.get("output", {}).get("audio_subdir", "audio")
    print(f"Monitoring {output} (read-only). ETA covers segment generation only.", flush=True)
    previous = None
    while True:
        counts = snapshot(output)
        total = sum(counts.values())
        success = counts.get("success", 0)
        failed = counts.get("failed", 0)
        done = success + failed
        now = time.monotonic()
        if done != previous:
            changed_at = now
            previous = done
        speed, eta = rate.update(now, done, total)
        wavs = 0
        if audio.is_dir():
            with os.scandir(audio) as entries:
                wavs = sum(entry.name.lower().endswith(".wav") and entry.is_file() for entry in entries)
        print(f"[{time.strftime('%H:%M:%S')}] segments={done}/{total} ({done/max(1,total):.1%}) "
              f"success={success} failed={failed} running={counts.get('running', 0)} "
              f"pending={counts.get('pending', 0)} audio_wavs={wavs} "
              f"unchanged={duration(now - changed_at)} "
              f"speed={speed:.2f} seg/s generation_eta={duration(eta)}", flush=True)
        if not interval:
            return
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/terms.yaml")
    parser.add_argument("--output-dir", type=Path, help="Actual output folder, overriding the YAML setting")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="Repeat until Ctrl+C; ETA needs at least two readings")
    args = parser.parse_args()
    if args.watch is not None and (not math.isfinite(args.watch) or args.watch < 1):
        parser.error("--watch must be at least 1 second")
    try:
        output = args.output_dir
        if output is None:
            import yaml
            config = args.config.expanduser().resolve()
            settings = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
            output = config.parent / Path(settings["output"]["dir"]).expanduser()
        monitor(output.expanduser().resolve(), args.watch)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, sqlite3.Error, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
