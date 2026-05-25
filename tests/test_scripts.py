import subprocess
import sys


def test_train_detr_script_runs_from_repo_root():
    result = subprocess.run(
        [sys.executable, "scripts/train_detr.py", "--config", "configs/base.yaml"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "DETR config OK: facebook/detr-resnet-50, classes=1" in result.stdout
