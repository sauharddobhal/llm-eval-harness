import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_evaluate_runs_end_to_end_in_heuristic_mode(tmp_path):
    export_path = tmp_path / "results.json"
    result = subprocess.run(
        [sys.executable, "evaluate.py", "--export", str(export_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "HEURISTIC MODE" in result.stdout
    assert export_path.exists()

    exported = json.loads(export_path.read_text())
    assert len(exported) == 6
    assert all("faithfulness" in row for row in exported)
