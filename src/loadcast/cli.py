"""Command-line interface: ``loadcast fetch | run | report``."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from loadcast import __version__, data, evaluate, report


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _progress(i: int, uid: str) -> None:
    print(f"[{i}] {uid}", file=sys.stderr, flush=True)


def _buildings(args: argparse.Namespace) -> Iterable[data.Building]:
    if args.source == "synthetic":
        return [data.synthetic_building(seed=s, days=300) for s in range(args.n_synthetic)]
    data.fetch(Path(args.cache))
    return data.iter_buildings(
        Path(args.cache),
        usages=args.usages or None,
        max_buildings=args.max_buildings,
        seed=args.seed,
    )


def _cmd_fetch(args: argparse.Namespace) -> int:
    paths = data.fetch(Path(args.cache))
    print(f"{len(paths)} files verified against pinned SHA-256 digests in {args.cache}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = evaluate.EvalConfig(seed=args.seed)
    meta = {
        "dataset": (
            "synthetic buildings (tests/demo only)"
            if args.source == "synthetic"
            else f"BDG1 @ {data.manifest()['commit'][:7]}"
        ),
        "usages": ", ".join(args.usages) if args.usages else "all",
        "command": "loadcast " + " ".join(sys.argv[1:]),
        "git_commit": _git_commit(),
    }
    try:
        doc = evaluate.run_evaluation(
            _buildings(args),
            cfg,
            progress=_progress,
            meta=meta,
            row_cache=Path(args.resume_dir) if args.resume_dir else None,
            max_new=args.max_new,
        )
    except evaluate.IncompleteRunError as stop:
        print(f"incomplete: {stop}", file=sys.stderr)
        return 3
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out} ({doc['summary']['n_buildings']} buildings, {len(doc['failures'])} failed)")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    doc = json.loads(Path(args.results).read_text(encoding="utf-8"))
    figures = report.make_figures(doc, Path(args.figures))
    markdown = report.render_markdown(doc)
    Path(args.out).write_text(markdown, encoding="utf-8")
    print(f"wrote {args.out} and {len(figures)} figures in {args.figures}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="loadcast", description=__doc__)
    parser.add_argument("--version", action="version", version=f"loadcast {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download and verify the pinned BDG1 data")
    fetch.add_argument("--cache", default="data")
    fetch.set_defaults(func=_cmd_fetch)

    run = sub.add_parser("run", help="evaluate every model on many buildings")
    run.add_argument("--source", choices=["bdg1", "synthetic"], default="bdg1")
    run.add_argument("--cache", default="data")
    run.add_argument("--out", default="results/results.json")
    run.add_argument("--max-buildings", type=int, default=150)
    run.add_argument("--usages", nargs="*", default=None)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--n-synthetic", type=int, default=5)
    run.add_argument("--resume-dir", default=None, help="cache per-building results here")
    run.add_argument("--max-new", type=int, default=None, help="evaluate at most N new buildings")
    run.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="render Markdown and figures from a results file")
    rep.add_argument("--results", default="results/results.json")
    rep.add_argument("--out", default="docs/RESULTS.md")
    rep.add_argument("--figures", default="results/figures")
    rep.set_defaults(func=_cmd_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
