"""Generate an opt-in macOS launchd plist to run SurvilAI 24x7 and auto-restart on exit."""

from __future__ import annotations

import argparse
import plistlib
from pathlib import Path
import sys


def build_launchd_plist(
    python_bin: Path,
    workdir: Path,
    label: str = "com.survilai.dashboard",
) -> bytes:
    """Build launchd XML plist bytes for running run_dashboard.py continuously."""
    log_dir = workdir / "logs"
    payload = {
        "Label": label,
        "ProgramArguments": [str(python_bin), str(workdir / "run_dashboard.py")],
        "WorkingDirectory": str(workdir),
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(log_dir / "survilai.out.log"),
        "StandardErrorPath": str(log_dir / "survilai.err.log"),
        "EnvironmentVariables": {
            "PYTHONUNBUFFERED": "1",
            "OPENCV_FFMPEG_CAPTURE_OPTIONS": "rtsp_transport;tcp",
        },
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and output or install the launchd plist."""
    default_workdir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate a macOS launchd plist for SurvilAI 24x7 mode.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Python interpreter path")
    parser.add_argument("--workdir", type=Path, default=default_workdir, help="SurvilAI repository root")
    parser.add_argument("--label", default="com.survilai.dashboard", help="launchd service label")
    parser.add_argument("--out", type=Path, default=None, help="Write generated plist to this file")
    parser.add_argument(
        "--install",
        action="store_true",
        help="Write plist into ~/Library/LaunchAgents/<label>.plist",
    )
    args = parser.parse_args(argv)

    workdir = args.workdir.resolve()
    plist_bytes = build_launchd_plist(args.python.resolve(), workdir, label=args.label)

    dest: Path | None = args.out
    if args.install:
        dest = Path.home() / "Library" / "LaunchAgents" / f"{args.label}.plist"

    if dest is None:
        sys.stdout.buffer.write(plist_bytes)
        return 0

    (workdir / "logs").mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(plist_bytes)
    print(f"Wrote launchd plist to {dest}")
    if args.install:
        print(f"Load with: launchctl load -w {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
