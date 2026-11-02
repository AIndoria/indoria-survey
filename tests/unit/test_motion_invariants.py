import ast
import inspect
from pathlib import Path

from indoria.experiments.tier_a import _run_image_sequence
from indoria.experiments.workflow import run_detect_link
from indoria.motion.extract import extract_candidates
from indoria.motion.link import bounded_link_result, suppress_stationary


def test_candidate_formation_has_no_truth_ephemeris_catalog_or_ml_inputs():
    for function in (
        extract_candidates,
        suppress_stationary,
        bounded_link_result,
        run_detect_link,
        _run_image_sequence,
    ):
        assert not any(
            "truth" in name.lower() or "ephemeris" in name.lower() or "catalog" in name.lower()
            for name in inspect.signature(function).parameters
        )
    root = Path(__file__).parents[2] / "src/indoria"
    restricted = (root / "motion", root / "experiments/workflow.py", root / "images/preparation.py")
    forbidden = {"torch", "tensorflow", "keras", "jplephem", "astroquery", "mpc", "skybot"}
    for item in restricted:
        paths = sorted(item.glob("*.py")) if item.is_dir() else [item]
        for path in paths:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0].lower() for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [str(node.module or "").split(".")[0].lower()]
                else:
                    continue
                assert not forbidden.intersection(names), f"forbidden dependency in {path}: {names}"
