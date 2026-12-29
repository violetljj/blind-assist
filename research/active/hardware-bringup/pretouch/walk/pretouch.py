"""Persistent standard-library Python client. No browser, downloads or daemon."""
import json
import subprocess
from pathlib import Path

CLI = Path(__file__).with_name("cli.mjs").resolve()


class Simulator:
    """One long-lived process. One JSON line per input. Use as a context manager."""

    def __init__(self, node="node"):
        self.node = node
        self.proc = None

    def __enter__(self):
        if self.proc is not None:
            raise RuntimeError("Simulator is already open")
        self.proc = subprocess.Popen(
            [self.node, str(CLI), "stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        return self

    def run(self, spec):
        p = self.proc
        if p is None:
            raise RuntimeError("Use 'with Simulator() as sim:'")
        p.stdin.write(json.dumps(spec, allow_nan=False) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"Simulation process stopped: {p.poll()}")
        response = json.loads(line)
        if not response["ok"]:
            raise ValueError(response["error"])
        return response["result"]

    def __exit__(self, *exc):
        p, self.proc = self.proc, None
        try:
            p.stdin.close()
            p.wait(timeout=5)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
            p.stdout.close()


def sweep(plan, directory, *, jobs=None, resume=False, node="node"):
    """Execute the same indexed plan as the Node CLI; return its compact report."""
    args = [node, str(CLI), "sweep", "-", str(directory)]
    if jobs is not None:
        args += ["--jobs", str(jobs)]
    if resume:
        args.append("--resume")
    done = subprocess.run(args, input=json.dumps(plan, allow_nan=False),
                          capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return json.loads(done.stdout)
