import ast
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
FORBIDDEN_IMPORTS = {
    "indoria.benchmark.truth",
    "indoria.benchmark.truth_client",
    "indoria.benchmark.score",
}


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text("utf-8"), filename=str(path))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_blind_runner_and_phase02_candidate_engine_do_not_import_truth_or_scorer():
    paths = [
        PROJECT / "src/indoria/benchmark/runner.py",
        PROJECT / "src/indoria/benchmark/sandbox.py",
        PROJECT / "src/indoria/images/preparation.py",
        PROJECT / "src/indoria/motion/extract.py",
        PROJECT / "src/indoria/motion/link.py",
    ]
    imports = set().union(*(_imported_modules(path) for path in paths))
    assert not imports.intersection(FORBIDDEN_IMPORTS)


def test_blind_runner_interface_has_no_truth_or_ephemeris_parameter():
    tree = ast.parse(
        (PROJECT / "src/indoria/benchmark/runner.py").read_text("utf-8"),
        filename="runner.py",
    )
    runner = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_case"
    )
    arguments = {arg.arg.lower() for arg in runner.args.args + runner.args.kwonlyargs}
    assert not any(
        token in arg for token in ("truth", "ephemeris", "object_number") for arg in arguments
    )
