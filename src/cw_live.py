"""Optional, one-way observation stream from local inference to the SDK process."""
from contextlib import contextmanager
import json
import os
import queue
import subprocess
import threading

from cw_source import packet, PREFIX, SHA


@contextmanager
def observe(road, show):
    cmd = [".venv-cyberwave/bin/python", "-u", "src/cw_monitor.py", "--live"]
    env = os.environ.copy()
    if show:
        cmd.append("--show")
        env["DRIVEARM_GUI_PYTHON"] = ".venv-human/bin/python"
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, env=env)
    pending = queue.Queue(maxsize=128)

    def send():
        try:
            with proc.stdin as pipe:
                while True:
                    item = pending.get()
                    pipe.write(PREFIX + json.dumps(item, allow_nan=False) + "\n")
                    pipe.flush()
                    if item.get("done"):
                        return
        except BrokenPipeError:
            pass  # The SDK process reports the reason and returns a failure status.

    writer = threading.Thread(target=send, daemon=True)
    writer.start()
    count = 0
    stopped = False

    def publish(rgb, data):
        nonlocal count, stopped
        if stopped:
            return
        if count >= 1200 or not writer.is_alive():
            stopped = True
            print("Cyberwave stream ended. Local inference continues.", flush=True)
            return
        try:
            pending.put_nowait(packet(rgb, data, "V2-7500"))
            count += 1
        except queue.Full:
            stopped = True
            print("Cyberwave is falling behind. Monitoring truncated. Local inference continues.", flush=True)

    try:
        yield publish
    finally:
        try:
            if writer.is_alive():
                pending.put(dict(done=True, sha=SHA, frames=count, case=road,
                                 truncated=stopped), timeout=5)
            if proc.wait(timeout=60):
                print("Cyberwave monitoring failed. Check the messages above and .env.drivearm.")
        except (queue.Full, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
            print("Cyberwave monitoring timed out. Return data is incomplete.")
