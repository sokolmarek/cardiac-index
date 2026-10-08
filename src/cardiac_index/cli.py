"""Command-line analysis of waveforms, beat times and RR intervals."""
from __future__ import annotations

import argparse
from .api import analyze
from .report import write_numbers, make_plots, make_report


def _rest(text: str) -> tuple[float, float]:
    try:
        a, b = map(float, text.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Rest must have the form START:END in seconds") from exc
    return a, b


def main(argv: list[str] | None = None) -> int:
    """Run cardiac-index analyze, returning zero on success."""
    parser = argparse.ArgumentParser(prog="cardiac-index")
    commands = parser.add_subparsers(dest="command", required=True)
    ap = commands.add_parser("analyze", help="Analyze a waveform, beat or RR file")
    ap.add_argument("input")
    ap.add_argument("--fs", type=float)
    ap.add_argument("--modality", choices=["ecg", "ppg"], default="ecg")
    ap.add_argument("--input-kind", choices=["signal", "beats", "rr"], default="signal")
    ap.add_argument("--units", choices=["s", "ms"], default="s")
    ap.add_argument("--column")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--rest", type=_rest)
    ap.add_argument("--window", type=float, default=30)
    ap.add_argument("--step", type=float)
    ap.add_argument("--tau", type=float, default=30)
    ap.add_argument("--smooth", type=float, default=20)
    ap.add_argument("--scale", choices=["surprise", "percentile"], default="surprise")
    ap.add_argument("--output", choices=["numbers", "plots", "report"], default="report")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--annotations")
    args = parser.parse_args(argv)
    try:
        result = analyze(args.input, fs=args.fs, modality=args.modality, rest=args.rest,
                         window=args.window, step=args.step, tau=args.tau, smooth=args.smooth,
                         scale=args.scale, input_kind=args.input_kind, units=args.units,
                         column=args.column, channel=args.channel, annotations=args.annotations)
        if args.output == "report":
            make_report(result, args.outdir)
        elif args.output == "plots":
            make_plots(result, args.outdir)
        else:
            write_numbers(result, args.outdir)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"cardiac-index: {exc}\n")
    print(f"Wrote {args.output} to {args.outdir}. Population constants: {result.summary['population_status']}.")
    return 0
