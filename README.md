# Agent 2: Semantic Text Classification (distilbert-base-uncased)

Contextual email subject + body classification agent for PHISHGUARD.

## 1. Model Weights & Placement (`models/distilbert_phishing_model/`)
- Size: `247.2 MB` (`235.7 MiB`) zipped (`268 MB` unpacked: `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `training_args.bin`).
- Pinned Archive SHA-256: `f0d715fa7f53a8bad16b5d37315b18f6001ade7dbe88ecd7b338c74fdc711a38`
- Download & extract from Release `v1.0-agent2-model`:
```bash
mkdir -p models/distilbert_phishing_model
curl -L -o distilbert_phishing_model.zip https://github.com/WASSIMMAHOUNI/anti-phishing-firewall/releases/download/v1.0-agent2-model/distilbert_phishing_model.zip
unzip -oq distilbert_phishing_model.zip -d models/distilbert_phishing_model/
```

## 2. Installation (Shared Environment — Python 3.13.3, CPU-only)
```bash
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Standalone Inference & Reference Verification (`text_agent.py`)
- Label mapping: `0 = Safe`, `1 = Not Safe` (softmax index `1`).
- Preprocessing: `f"{subject or ''} {body or ''}".strip()`, WordPiece (`distilbert-base-uncased`), `max_length=256`, `truncation=True`. Handles `None`, empty, or very long strings.
- Model & tokenizer load ONCE at module level (`text_agent.py` is a library module with no `__main__` CLI).
```python
from text_agent import predict_email
score = predict_email("URGENT: Account Suspended", "Click here to verify your credentials.")
```
- Verify against `reference_examples.json`:
```bash
python -c "import json; from text_agent import predict_email; refs = json.load(open('reference_examples.json')); assert all(abs(predict_email(r['subject'], r['body']) - r['text_score']) <= 1e-6 for r in refs); print('All 7 reference examples verified within 1e-6.')"
```

## 4. Reference Verification Examples (`reference_examples.json`)
| Case | Subject | Body | Verified `text_score` |
| :--- | :--- | :--- | :---: |
| Empty subject / safe | `""` | `"Team meeting moved to Thursday at 10 AM in Room B2. Please bring your laptop."` | `0.057951` |
| Urgent credential lure | `"URGENT: Account Suspended"` | `"URGENT: Your bank account has been suspended due to unusual login. Click here immediately to verify your credentials."` | `0.999732` |
| Routine project sync | `"Project sync"` | `"Hi team, let us meet tomorrow at 10 AM in room B2."` | `0.007523` |
| Invoice lure | `"Overdue Invoice #4821"` | `"Dear customer, your account will be locked unless you open the attached payment portal and confirm your billing details."` | `0.999779` |
| `email_id=1` (`val`) | *(from `emails_clean.csv`)* | *(from `emails_clean.csv`)* | `0.999836` |
| `email_id=8` (`val`) | *(from `emails_clean.csv`)* | *(from `emails_clean.csv`)* | `0.000171` |
| `email_id=11` (`test`) | *(from `emails_clean.csv`)* | *(from `emails_clean.csv`)* | `0.999729` |

## 5. Offline Predictions (`transformer_scores.csv`) & Agent 3 Schema
- Dataset: `data/processed/emails_clean.csv` (SHA-256: `95155F7D9AB86220F08A444E37EC2D7B8965EC88AB51834A03544C8894B67D0F`)
- Committed artifact path: `transformer_scores.csv` at repository root (`data/` is gitignored; `generate_scores.py` writes to `data/processed/transformer_scores.csv` locally, so copy to root if regenerating).
- Columns: `email_id,split,text_score` (`14,683` rows: `7,340` `val` + `7,343` `test`; `train` excluded).
- Regenerate without notebook: `python generate_scores.py && cp data/processed/transformer_scores.csv transformer_scores.csv`
- Agent 3: inner-join on `email_id` with `emails_clean.csv`, train fusion on `split == "val"`, evaluate once on `split == "test"`.

## 6. Saved Evaluation Metrics (`agent2_metrics.json`)
- Validation (`7,340` emails): Accuracy `0.9950`, Precision `0.9945`, Recall `0.9966`, F1 `0.9955`, ROC-AUC `0.9997`, Confusion Matrix: `TN=3181, FP=23, FN=14, TP=4122`.
- Test (`7,343` emails, copied from `agent3_outputs/agent3_meta.json` key `agent2_alone`): Accuracy `0.9879`, Precision `0.9877`, Recall `0.9908`, F1 `0.9893`, ROC-AUC `0.9992`, Confusion Matrix: `TN=3154, FP=51, FN=38, TP=4100`.
