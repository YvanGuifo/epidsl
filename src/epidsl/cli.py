"""Command-line interface: ``epidsl check``, ``epidsl run`` and ``epidsl calibrate``."""

from __future__ import annotations

import argparse
import csv
import sys
import webbrowser
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TextIO

from epidsl.backends import Backend, BackendResult
from epidsl.backends.gillespie import GillespieBackend
from epidsl.backends.network import NetworkBackend
from epidsl.backends.ode import ODEBackend
from epidsl.backends.tau_leap import TauLeapBackend
from epidsl.calibration import CalibrationResult, calibrate, read_observations
from epidsl.checks import Severity, check, check_semantics
from epidsl.ensemble import EnsembleResult, run_ensemble
from epidsl.errors import EpiError
from epidsl.ir import EpiModel, Semantics, SimulationConfig
from epidsl.parser import parse
from epidsl.studio.server import make_server

_METHODS = ("ode", "gillespie", "tau-leap", "network")

_METHOD_SEMANTICS: dict[str, Semantics] = {
    "ode": Semantics.ODE,
    "gillespie": Semantics.GILLESPIE,
    "tau-leap": Semantics.TAU_LEAP,
    "network": Semantics.NETWORK,
}


def _backend(method: str, epsilon: float | None) -> Backend:
    if epsilon is not None and method != "tau-leap":
        raise ValueError("--epsilon applies only to --method tau-leap")
    if method == "gillespie":
        return GillespieBackend()
    if method == "tau-leap":
        return TauLeapBackend() if epsilon is None else TauLeapBackend(epsilon=epsilon)
    if method == "network":
        return NetworkBackend()
    return ODEBackend()


def _load(path: Path) -> tuple[EpiModel, ...] | None:
    try:
        return parse(path.read_text(encoding="utf-8"))
    except OSError as error:
        print(f"{path}: {error.strerror}", file=sys.stderr)
    except EpiError as error:
        print(f"{path}:{error}", file=sys.stderr)
    return None


def _report(path: Path, model: EpiModel, strict: bool) -> bool:
    """Print the model's diagnostics; return True if it is usable."""
    diagnostics = check(model)
    for diagnostic in diagnostics:
        print(f"{path}:{diagnostic}", file=sys.stderr)
    return not any(strict or d.severity is Severity.ERROR for d in diagnostics)


def _check(args: argparse.Namespace) -> int:
    models = _load(args.file)
    if models is None:
        return 1
    ok = True
    for model in models:
        if _report(args.file, model, args.strict):
            print(f"{model.name}: ok")
        else:
            ok = False
    return 0 if ok else 1


def _write_csv(result: BackendResult, stream: TextIO) -> None:
    writer = csv.writer(stream, lineterminator="\n")
    columns = {**result.y, **result.observed}
    writer.writerow(["t", *columns])
    for i, t in enumerate(result.t):
        writer.writerow([repr(float(t)), *(repr(float(series[i])) for series in columns.values())])


def _write_summary(ensemble: EnsembleResult, quantiles: Sequence[float], stream: TextIO) -> None:
    """One row per time; per compartment, the mean then each quantile over the runs."""
    columns: list[tuple[str, list[float]]] = []
    mean = ensemble.mean()
    bands = [(q, ensemble.quantile(q)) for q in quantiles]
    for name in ensemble.names:
        columns.append((f"{name}_mean", mean[name].tolist()))
        columns.extend((f"{name}_q{q:g}", band[name].tolist()) for q, band in bands)

    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["t", *(header for header, _ in columns)])
    for i, t in enumerate(ensemble.t):
        writer.writerow([repr(float(t)), *(repr(values[i]) for _, values in columns)])


def _select(args: argparse.Namespace) -> EpiModel | None:
    """Load the file and pick the model to work on, reporting any problem."""
    models = _load(args.file)
    if models is None:
        return None
    if args.model is not None:
        selected = [m for m in models if m.name == args.model]
        if not selected:
            print(f"{args.file}: no model named '{args.model}'", file=sys.stderr)
            return None
        model = selected[0]
    elif len(models) == 1:
        model = models[0]
    else:
        names = ", ".join(m.name for m in models)
        print(f"{args.file}: several models ({names}); choose one with --model", file=sys.stderr)
        return None
    return model if _report(args.file, model, args.strict) else None


def _write_posterior(result: CalibrationResult, stream: TextIO) -> None:
    """One row per parameter: posterior mean, 2.5%, 50% and 97.5% quantiles."""
    mean = result.mean()
    low, median, high = (result.quantile(q) for q in (0.025, 0.5, 0.975))
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["parameter", "mean", "q0.025", "q0.5", "q0.975"])
    for name in result.names:
        writer.writerow([name, *(repr(table[name]) for table in (mean, low, median, high))])


def _calibrate(args: argparse.Namespace) -> int:
    model = _select(args)
    if model is None:
        return 1
    diag = check_semantics(model, _METHOD_SEMANTICS[args.method])
    if diag is not None:
        print(f"{args.file}:{diag}", file=sys.stderr)
        return 1
    try:
        observations = read_observations(args.data)
    except OSError as error:
        print(f"{args.data}: {error.strerror}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"{args.data}: {error}", file=sys.stderr)
        return 1
    try:
        result = calibrate(
            _backend(args.method, None),
            model,
            observations,
            particles=args.particles,
            populations=args.populations,
            seed=args.seed,
            workers=args.workers,
        )
    except (ValueError, RuntimeError) as error:
        print(f"{args.file}: {error}", file=sys.stderr)
        return 1

    _write_posterior(result, sys.stdout)
    print(
        f"{result.simulations} simulations; final tolerance {result.tolerances[-1]:.4g}; "
        f"effective sample size {result.effective_sample_size:.0f} of {len(result.weights)}",
        file=sys.stderr,
    )
    if args.out is not None:
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["weight", *result.names])
            for weight, particle in zip(result.weights, result.particles, strict=True):
                writer.writerow([repr(float(weight)), *(repr(float(x)) for x in particle)])
    return 0


def _run(args: argparse.Namespace) -> int:
    model = _select(args)
    if model is None:
        return 1
    diag = check_semantics(model, _METHOD_SEMANTICS[args.method])
    if diag is not None:
        print(f"{args.file}:{diag}", file=sys.stderr)
        return 1
    try:
        backend = _backend(args.method, args.epsilon)
        config = SimulationConfig(t_end=args.t_end, n_points=args.points, seed=args.seed)
        if args.runs is None:
            result = backend.run(model, config)

            def write(stream: TextIO) -> None:
                _write_csv(result, stream)
        elif args.method == "ode":
            raise ValueError("--runs needs a stochastic method (gillespie or tau-leap)")
        else:
            ensemble = run_ensemble(backend, model, config, args.runs, workers=args.workers)

            def write(stream: TextIO) -> None:
                _write_summary(ensemble, args.quantiles, stream)
    except (ValueError, RuntimeError) as error:
        print(f"{args.file}: {error}", file=sys.stderr)
        return 1

    if args.out is None:
        write(sys.stdout)
    else:
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            write(stream)
    return 0


def _server(args: argparse.Namespace) -> int:  # noqa: ARG001
    from epidsl.lsp import make_server as _make_lsp

    _make_lsp().start_io()
    return 0


def _studio(args: argparse.Namespace) -> int:
    if args.file is not None and not args.file.is_file():
        print(f"{args.file}: no such file", file=sys.stderr)
        return 1
    try:
        server = make_server(args.file, args.port)
    except OSError as error:
        print(f"cannot listen on port {args.port}: {error.strerror}", file=sys.stderr)
        return 1
    print(f"EpiDSL Studio is running at {server.url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _points(text: str) -> int:
    value = int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("must be at least 2")
    return value


def _runs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _workers(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 (one per processor) or more")
    return value


def _quantiles(text: str) -> list[float]:
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected numbers separated by commas") from None
    if not all(0 <= value <= 1 for value in values):
        raise argparse.ArgumentTypeError("each quantile must be between 0 and 1")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="epidsl", description="EpiDSL compiler and simulator")
    parser.add_argument("--version", action="version", version=f"epidsl {version('epidsl')}")
    commands = parser.add_subparsers(dest="command", required=True)

    check_cmd = commands.add_parser("check", help="parse a file and run the static checks")
    check_cmd.add_argument("file", type=Path)
    check_cmd.add_argument("--strict", action="store_true", help="treat warnings as errors")
    check_cmd.set_defaults(handler=_check)

    run_cmd = commands.add_parser("run", help="simulate a model and write trajectories as CSV")
    run_cmd.add_argument("file", type=Path)
    run_cmd.add_argument("--t-end", type=float, required=True, help="end time of the simulation")
    run_cmd.add_argument("--points", type=_points, default=201, help="number of output points")
    run_cmd.add_argument(
        "--method",
        choices=list(_METHODS),
        default="ode",
        help="simulation method (default: ode)",
    )
    run_cmd.add_argument("--seed", type=int, help="random seed for stochastic methods")
    run_cmd.add_argument(
        "--runs",
        type=_runs,
        help="run this many independent simulations and write their mean and quantiles",
    )
    run_cmd.add_argument(
        "--quantiles",
        type=_quantiles,
        default=[0.025, 0.975],
        help="quantiles written with --runs, comma-separated (default: 0.025,0.975)",
    )
    run_cmd.add_argument(
        "--epsilon",
        type=float,
        help="accuracy of tau-leap, between 0 and 1; smaller is more accurate (default: 0.03)",
    )
    run_cmd.add_argument(
        "--workers",
        type=_workers,
        default=1,
        help="processes to spread several runs over, 0 for one per processor (default: 1)",
    )
    run_cmd.add_argument("--model", help="model to run when the file declares several")
    run_cmd.add_argument("--out", type=Path, help="CSV file to write (default: standard output)")
    run_cmd.add_argument("--strict", action="store_true", help="treat warnings as errors")
    run_cmd.set_defaults(handler=_run)

    cal_cmd = commands.add_parser(
        "calibrate", help="estimate the parameters that have a prior from observed data"
    )
    cal_cmd.add_argument("file", type=Path)
    cal_cmd.add_argument(
        "--data", type=Path, required=True, help="CSV of observations: column t, then compartments"
    )
    cal_cmd.add_argument(
        "--method", choices=list(_METHODS), default="ode", help="simulation method (default: ode)"
    )
    cal_cmd.add_argument(
        "--particles", type=int, default=200, help="size of each population (default: 200)"
    )
    cal_cmd.add_argument(
        "--populations", type=int, default=5, help="number of populations (default: 5)"
    )
    cal_cmd.add_argument("--seed", type=int, help="random seed, for a reproducible result")
    cal_cmd.add_argument(
        "--workers",
        type=_workers,
        default=1,
        help="processes to spread the simulations over, 0 for one per processor (default: 1)",
    )
    cal_cmd.add_argument("--model", help="model to calibrate when the file declares several")
    cal_cmd.add_argument("--out", type=Path, help="CSV file for the weighted posterior sample")
    cal_cmd.add_argument("--strict", action="store_true", help="treat warnings as errors")
    cal_cmd.set_defaults(handler=_calibrate)

    studio_cmd = commands.add_parser(
        "studio", help="open the visual workbench for a model in the browser"
    )
    studio_cmd.add_argument("file", type=Path, nargs="?", help="model file (default: a template)")
    studio_cmd.add_argument(
        "--port", type=int, help="local port (default: 8642, or a free one if it is taken)"
    )
    studio_cmd.add_argument(
        "--no-browser", action="store_true", help="do not open the browser automatically"
    )
    studio_cmd.set_defaults(handler=_studio)

    server_cmd = commands.add_parser(
        "server", help="start the LSP language server (stdio transport)"
    )
    server_cmd.set_defaults(handler=_server)

    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())
