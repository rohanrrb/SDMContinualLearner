"""No NGA module may take a task ID, class label, or test-accuracy signal anywhere in the
forward/calibration path; NGA/calibrate.py may only ever touch an explicitly-named validation
tensor it's handed, never the logger's self.test_x/self.test_y or trainer.datamodule.curr_index.

Reads source files directly by path rather than importing the modules: NGA.calibrate and
NGA.layer pull in sdm_logging/models at call time, which need a working pytorch_lightning install
this check shouldn't depend on -- the property under test is purely about what the source code
says, not about executing it.
"""
from pathlib import Path

from NGA.tests._check import check

NGA_DIR = Path(__file__).resolve().parents[1]

FORBIDDEN = ["curr_index", "task_classes", "dataloader_idx", "self.test_x", "self.test_y", "class_to_task"]
for name in ["layer.py", "novelty.py", "commitment.py", "recruitment.py", "breadth.py", "gates.py"]:
    src = (NGA_DIR / name).read_text()
    for token in FORBIDDEN:
        check(token not in src, f"NGA/{name}: no reference to {token!r} (no task-ID/label leakage)")

calib_src = (NGA_DIR / "calibrate.py").read_text()
for token in ["test_x", "test_y", "self.test"]:
    check(token not in calib_src, f"NGA/calibrate.py: no reference to {token!r} (never touches test data)")
check("val_x" in calib_src, "NGA/calibrate.py operates on an explicitly-named validation tensor parameter")

install_src = (NGA_DIR / "layer.py").read_text()
check("def install(cfg):" in install_src, "NGA.layer.install takes only a config, nothing task/label-shaped")

print("PASS test_no_leakage")
