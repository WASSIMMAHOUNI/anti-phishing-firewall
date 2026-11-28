import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

EXPECTED_DATASET_SHA256 = (
    "95155F7D9AB86220F08A444E37EC2D7B8965EC88AB51834A03544C8894B67D0F"
)
EXPECTED_TRANSFORMER_SHA256 = (
    "DFC315D2411E72B898E88977A81A6558FD55065540070371B2646D59C11A00B2"
)
PROB_TOL = 1e-6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "agent3_outputs"

    dataset_path = root / "data" / "processed" / "emails_clean.csv"
    a1_path = root / "agent1_binary_outputs" / "agent1_scores.csv"
    a2_path = root / "transformer_scores.csv"

    assert dataset_path.exists(), f"Missing {dataset_path}"
    assert a1_path.exists(), f"Missing {a1_path}"
    assert a2_path.exists(), f"Missing {a2_path}"

    ds_sha = sha256_file(dataset_path)
    a2_sha = sha256_file(a2_path)
    assert ds_sha == EXPECTED_DATASET_SHA256, f"Dataset hash mismatch: {ds_sha}"
    assert a2_sha == EXPECTED_TRANSFORMER_SHA256, f"Transformer hash mismatch: {a2_sha}"

    data = pd.read_csv(dataset_path)[["email_id", "split", "label"]]
    a1 = pd.read_csv(a1_path)
    a2 = pd.read_csv(a2_path)

    assert len(a1) == 14683 and len(a2) == 14683
    assert not a1["email_id"].duplicated().any()
    assert not a2["email_id"].duplicated().any()
    assert set(a1["email_id"]) == set(a2["email_id"])

    merged = (
        a1.merge(a2, on=["email_id", "split"], validate="one_to_one")
        .merge(data, on=["email_id", "split"], validate="one_to_one")
    )
    assert len(merged) == 14683 and not merged.isna().any().any()
    assert set(merged["split"]) == {"val", "test"}

    for req_file in [
        "agent3_logreg.joblib",
        "agent3_meta.json",
        "agent3_config.json",
        "reference_examples.json",
        "agent3.py",
    ]:
        assert (out_dir / req_file).exists(), f"Missing artifact: {req_file}"

    meta = json.loads((out_dir / "agent3_meta.json").read_text(encoding="utf-8"))
    assert meta["training_split"] == "val"
    assert meta["hyperparameter_selection_split"] == "val"
    assert meta["evaluation_split"] == "test"
    assert meta["threshold_policy"] == "fixed_0.5"
    assert meta["artifacts_sha256"]["transformer_scores_csv"] == EXPECTED_TRANSFORMER_SHA256
    assert meta["artifacts_sha256"]["emails_clean_csv"] == EXPECTED_DATASET_SHA256

    refs = json.loads((out_dir / "reference_examples.json").read_text(encoding="utf-8"))
    assert len(refs) > 0, "reference_examples.json must not be empty."

    fresh_code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, 'agent3_outputs')
import joblib, agent3

bundle = joblib.load('agent3_outputs/agent3_logreg.joblib')
assert 'model' in bundle and bundle['threshold'] == 0.5

refs_loaded = json.loads(Path('agent3_outputs/reference_examples.json').read_text(encoding='utf-8'))
for ex in refs_loaded:
    res = agent3.predict(ex['nb_score'], ex['text_score'])
    assert set(res.keys()) >= {{'final_probability', 'final_class'}}
    assert 0.0 <= res['final_probability'] <= 1.0
    assert abs(res['final_probability'] - ex['final_probability']) <= {PROB_TOL!r}, (
        f"Probability mismatch for email_id={{ex['email_id']}}: "
        f"got={{res['final_probability']}}, expected={{ex['final_probability']}}"
    )
    assert res['final_class'] == ex['final_class'], (
        f"Class mismatch for email_id={{ex['email_id']}}: "
        f"got={{res['final_class']}}, expected={{ex['final_class']}}"
    )

invalid_cases = [
    (float('nan'), 0.5),
    (0.5, float('nan')),
    (float('inf'), 0.5),
    (0.5, float('-inf')),
    (-0.01, 0.5),
    (0.5, -0.2),
    (1.01, 0.5),
    (0.5, 1.5),
    (True, 0.5),
    (0.5, False),
]

for nb_bad, txt_bad in invalid_cases:
    raised = False
    try:
        agent3.predict(nb_bad, txt_bad)
    except ValueError:
        raised = True
    assert raised, f"Expected ValueError for invalid inputs ({{nb_bad!r}}, {{txt_bad!r}})"

print(f"FRESH_INFERENCE_AND_VALIDATION_OK: {{len(refs_loaded)}} reference examples + {{len(invalid_cases)}} invalid cases")
"""
    proc = subprocess.run(
        [sys.executable, "-c", fresh_code],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess verification failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    print(proc.stdout.strip())
    print(
        "VERIFICATION_OK | Python:",
        platform.python_version(),
        "| sklearn:",
        sklearn.__version__,
        "| numpy:",
        np.__version__,
        "| pandas:",
        pd.__version__,
    )


if __name__ == "__main__":
    main()
