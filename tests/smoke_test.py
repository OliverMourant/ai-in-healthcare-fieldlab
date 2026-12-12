"""End-to-end test of notebooks 02 to 07 on synthetic data.

Generates small RSNA-like and CQ500-like DICOM sets and a BHX-like box file in a temporary
folder (tests/make_synthetic.py), then executes the notebooks in order with a cell of overrides
inserted after each '# Settings' cell (paths, a tiny ResNet-18, one epoch, few bootstrap samples,
threads instead of processes so it also runs on Windows). The test passes when every notebook runs
to the end; it checks that the code works, not the numbers, which come from the Kaggle runs. One
check on 02: every CQ500 exam is either prepared or listed as skipped with its reason.

- 03 and 04 also run once with their optional switches on (2.5D input and test-time augmentation;
  the brain mask settings), when the notebook has them.
- 03b runs when it exists. 04b runs once, and 07 reads its output.
- 05 runs once without and once with the BHX boxes.
- 06 gets a stub model (no download) that returns JSON answers, one malformed answer and one failed
  call, and runs a second time to resume from the first. 06b gets the same stub, once.
- 07 runs a small grid with few replications, reading the outputs of 06 and 06b.

GitHub runs this on every push and pull request (.github/workflows/lint.yml).
Needs: pip install -r requirements.txt nbconvert ipykernel
Run from the repository root:  python tests/smoke_test.py
To iterate on a later notebook:  python tests/smoke_test.py <kept folder> <first notebook number, e.g. 05>
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from nbformat.v4 import new_code_cell

REPO = Path(__file__).resolve().parents[1]
CQ500_EXAMS = 16  # written by make_synthetic.py

STUB_MODEL = '''
import itertools
_calls, _last = itertools.count(), [""]
def _answer():
    i = next(_calls)
    if i == 3:
        return "I cannot assess this image."  # malformed: must be counted, not dropped
    if i == 5:
        raise RuntimeError("stub out of memory")  # must be recorded and asked again in the next session
    yes = i % 3 != 0
    return "```json" + chr(10) + json.dumps(
        {"haemorrhage": "yes" if yes else "no", "subtypes": ["subdural", "bogus"] if yes else [], "confidence": 55 + i % 45}
    ) + chr(10) + "```"
class _Inputs(dict):
    def to(self, device):
        return self
class AutoProcessor:
    @staticmethod
    def from_pretrained(folder, **kwargs):
        assert Path(folder).name == Path(MODELS[0]).name  # a Kaggle model folder (06) or a Hugging Face id (06b)
        return AutoProcessor()
    def apply_chat_template(self, messages, **kwargs):
        kinds = [part["type"] for part in messages[0]["content"]]
        assert kinds.count("image") in (1, 5), kinds
        assert all(part[part["type"]] is not None for part in messages[0]["content"])
        return _Inputs(input_ids=torch.zeros((1, 20), dtype=torch.long))
    def decode(self, tokens, **kwargs):
        return _last[0]
class AutoModelForImageTextToText:
    device = "cpu"
    @staticmethod
    def from_pretrained(folder, **kwargs):
        return AutoModelForImageTextToText()
    def eval(self):
        return self
    def generate(self, **kwargs):
        _last[0] = _answer()
        return torch.zeros((1, 25), dtype=torch.long)
'''


FIRST = sys.argv[2] if len(sys.argv) > 2 else "02"


def source(notebook: str) -> str:
    """All code of a notebook as one string ('' if the notebook does not exist)."""
    path = REPO / "notebooks" / notebook
    if not path.exists():
        return ""
    return "\n".join(c.source for c in nbformat.read(path, as_version=4).cells if c.cell_type == "code")


def run(notebook: str, overrides: str, workdir: Path, name: str = "") -> None:
    if notebook[:2] < FIRST:
        return
    nb = nbformat.read(REPO / "notebooks" / notebook, as_version=4)
    i = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.startswith("# Settings"))
    nb.cells.insert(i + 1, new_code_cell(overrides))
    print(">", notebook, name, flush=True)
    start = time.time()
    ExecutePreprocessor(timeout=1200).preprocess(nb, {"metadata": {"path": str(workdir)}})
    nbformat.write(nb, workdir / (name or notebook))
    print(f"  {time.time() - start:.0f} s", flush=True)


def main(tmp: Path) -> None:
    if FIRST == "02":
        subprocess.run([sys.executable, str(REPO / "tests" / "make_synthetic.py"), str(tmp / "synth")], check=True)
    prepared, model = (tmp / "prepared").as_posix(), (tmp / "model").as_posix()
    rsna, cq500 = f'Path(r"{prepared}/rsna")', f'Path(r"{prepared}/cq500")'
    run(
        "02_data_preparation.ipynb",
        f"""N_EXAMS = 120
N_WORKERS = 2
ProcessPoolExecutor = ThreadPoolExecutor
RSNA_DIR = Path(r"{(tmp / 'synth' / 'rsna').as_posix()}")
CQ500_DIR = Path(r"{(tmp / 'synth' / 'cq500').as_posix()}")
OUT = Path(r"{prepared}")""",
        tmp,
    )
    if FIRST == "02":
        summary = json.loads((tmp / "prepared" / "summary.json").read_text())
        skipped = summary["cq500_exams_skipped"]
        print("  CQ500 skipped:", skipped)
        assert summary["cq500_exams"] + len(skipped) == CQ500_EXAMS, "a CQ500 exam is missing without a reason"
    detection = f"""BACKBONE = "resnet18"
PRETRAINED = False
EPOCHS = 1
BATCH_SIZE = 32
N_WORKERS = 0
N_BOOTSTRAP = 100
RSNA = {rsna}
CQ500 = {cq500}"""
    run("03_train_and_evaluate.ipynb", detection + f'\nOUT = Path(r"{model}")', tmp)
    if "CONTEXT" in source("03_train_and_evaluate.ipynb"):
        run(
            "03_train_and_evaluate.ipynb",
            detection
            + f"""
TTA = True
CONTEXT = 1
N_SLICES = 2 * CONTEXT + 1
OUT = Path(r"{(tmp / 'model_switches').as_posix()}")""",
            tmp,
            "03_train_and_evaluate_switches.ipynb",
        )
    if source("03b_local_recalibration.ipynb"):
        run(
            "03b_local_recalibration.ipynb",
            f"""LOCAL_SIZES = [4, 8]  # the synthetic CQ500 has 13 exams
REPEATS = 20
MODEL = Path(r"{model}")
CQ500 = {cq500}
OUT = Path(r"{(tmp / 'local_recalibration').as_posix()}")""",
            tmp,
        )
    baseline = f"""N_BOOTSTRAP = 100
N_WORKERS = 2
RSNA = {rsna}
CQ500 = {cq500}
MODEL = Path(r"{model}")"""
    run("04_simple_baseline.ipynb", baseline + f'\nOUT = Path(r"{(tmp / "baseline").as_posix()}")', tmp)
    if "BONE_MARGIN" in source("04_simple_baseline.ipynb"):
        run(
            "04_simple_baseline.ipynb",
            baseline
            + f"""
BONE_MARGIN = 2
LARGEST_REGION = True
MIN_BRAIN_FRACTION = 0.3
OUT = Path(r"{(tmp / 'baseline_switches').as_posix()}")""",
            tmp,
            "04_simple_baseline_switches.ipynb",
        )
    run("04b_histogram_baseline.ipynb", baseline + f'\nOUT = Path(r"{(tmp / "baseline_histogram").as_posix()}")', tmp)
    explain = f"""BACKBONE = "resnet18"
N_PER_GROUP = 2
N_BOOTSTRAP = 100
RSNA = {rsna}
CQ500 = {cq500}
MODEL = Path(r"{model}")"""
    run(
        "05_explainability.ipynb",
        explain + f"""
BHX = None
OUT = Path(r"{(tmp / 'explain_no_bhx').as_posix()}")""",
        tmp,
        "05_explainability_no_bhx.ipynb",
    )
    run(
        "05_explainability.ipynb",
        explain + f"""
BHX = Path(r"{(tmp / 'synth' / 'bhx').as_posix()}")
CQ500_PIXELS = 128  # the synthetic slices are 128 x 128
OUT = Path(r"{(tmp / 'explain').as_posix()}")""",
        tmp,
    )
    fake_models = tmp / "fake_models" / "gemma-4-e4b-it"
    fake_models.mkdir(parents=True, exist_ok=True)
    (fake_models / "config.json").write_text("{}")
    # 07 reads the default (CQ500) run; the second CQ500 run resumes from the first and asks the failed call again
    for exam_set, out, name in [("rsna", "llm_rsna", "rsna"), ("cq500", "llm", "cq500"), ("cq500", "llm", "cq500_resume")]:
        run(
            "06_llm_benchmark.ipynb",
            f"""N_EXAMS = 1000  # all synthetic exams
N_BOOTSTRAP = 100
EXAM_SET = "{exam_set}"
EXAMPLE_TYPES, N_NEGATIVE_EXAMPLES = (["intraparenchymal"], 3) if EXAM_SET == "cq500" else (EXAMPLE_TYPES, 2)  # synthetic CQ500 labels
INPUT_ROOT = Path(r"{(tmp / 'fake_models').as_posix()}")
RSNA = {rsna}
CQ500 = {cq500}
MODEL = Path(r"{model}")
OUT = Path(r"{(tmp / out).as_posix()}")"""
            + STUB_MODEL,
            tmp,
            f"06_llm_benchmark_{name}.ipynb",
        )
    run(
        "06b_qwen_benchmark.ipynb",
        f"""N_EXAMS = 1000  # all synthetic exams
N_BOOTSTRAP = 100
EXAMPLE_TYPES, N_NEGATIVE_EXAMPLES = ["intraparenchymal"], 3  # synthetic CQ500 labels
INPUT_ROOT = Path(r"{(tmp / 'fake_models').as_posix()}")
RSNA = {rsna}
CQ500 = {cq500}
MODEL = Path(r"{model}")
OUT = Path(r"{(tmp / 'llm_qwen').as_posix()}")"""
        + STUB_MODEL,
        tmp,
    )
    run(
        "07_queue_simulation.ipynb",
        f"""EXAMS_PER_DAY = [86]
STAFFING = [(1, 1), (2, 1)]
PREVALENCES = [0.10]
SIM_DAYS, WARMUP_DAYS, COOLDOWN_DAYS, REPLICATIONS = 4, 1, 1, 3
OCCUPANCY = [0.5, 0.9]
ERLANG_DAYS, ERLANG_REPLICATIONS = 40, 10
CNN = Path(r"{model}")
BASELINE = Path(r"{(tmp / 'baseline_histogram').as_posix()}")
LLMS = [Path(r"{(tmp / 'llm').as_posix()}"), Path(r"{(tmp / 'llm_qwen').as_posix()}")]
OUT = Path(r"{(tmp / 'simulation').as_posix()}")""",
        tmp,
    )
    for folder in sorted(p for p in tmp.iterdir() if p.is_dir() and p.name not in ("synth", "prepared", "fake_models")):
        print(f"{folder.name}:", ", ".join(sorted(p.name for p in folder.iterdir())))
    print("Smoke test passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as folder:
            main(Path(folder))
