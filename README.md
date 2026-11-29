# PHISHGUARD — Multi-Agent Email Security Platform

A complete, integrated multi-agent binary email classification system that combines **header analysis**, **transformer-based text classification**, and **logistic regression fusion** to flag emails as **Safe (`0`)** or **Not Safe (`1`)** (phishing and spam combined).

> **Status:** Integration complete. All three agents are trained, verified, and integrated into this repository. The Streamlit interface is complete and ready to deploy from `main`. A live deployment has not yet been configured.

---

## Project Overview

Phishing and spam emails combine deceptive header signals (spoofed senders, misleading subjects, suspicious timing) with persuasive or malicious body text. A single monolithic classifier must simultaneously analyze both modalities, limiting specialization and interpretability.

PHISHGUARD addresses this through a **multi-agent stacking architecture**:

- **Agent 1** specializes in email header metadata only (sender, receiver, date, subject).
- **Agent 2** specializes in email subject and body text only.
- **Agent 3** fuses both agents' calibrated probabilities into a final binary verdict.
- **Streamlit interface** provides a live analysis dashboard with per-agent transparency.

---

## System Architecture

```mermaid
flowchart LR
    A["📧 Email Input<br/>(manual or .eml)"] --> B["Agent 1<br/>Header Analysis<br/>Binary Naive Bayes<br/>nb_score = P(Not Safe)"]
    A --> C["Agent 2<br/>Text Analysis<br/>DistilBERT Transformer<br/>text_score = P(Not Safe)"]
    B --> D["Agent 3<br/>Meta-Classifier<br/>Logistic Regression<br/>final_probability + final_class"]
    C --> D
    D --> E["Final Verdict<br/>0 = Safe / 1 = Not Safe"]
```

> **No final verdict is produced if Agent 3 fails or if either upstream agent is unavailable.** The interface reports each agent's individual result with its own confidence, regardless.

### Agent Responsibilities

| Agent | Algorithm | Input | Output |
|---|---|---|---|
| **Agent 1** | Regularized Naive Bayes (`SmoothedCategoricalNB` + `SubjectTokenNB`, `v8.0.0-binary`) | `sender`, `receiver`, `date`, `subject` headers | `nb_score = P(Not Safe)` ∈ [0, 1] |
| **Agent 2** | Fine-tuned DistilBERT (`distilbert-base-uncased`, 256 tokens) | Email subject + body text | `text_score = P(Not Safe)` ∈ [0, 1] |
| **Agent 3** | Logistic Regression (`best_C=0.01`), trained on val-split Agent 1+2 scores | `nb_score`, `text_score` | `final_probability`, `final_class` ∈ {0, 1} |

---

## Classification Convention

| Label | Meaning |
|---|---|
| `0` | **Safe** — legitimate email |
| `1` | **Not Safe** — spam or phishing (combined) |

- Agent 1 and Agent 2 each return a **continuous probability P(Not Safe)** in [0, 1].
- Agent 3 receives both probabilities and returns the **final binary class** (0 or 1).
- The final verdict is **never displayed** unless Agent 3 successfully completes.
- "Not Safe" combines phishing (from Nazario, Nigerian_Fraud corpora) and spam (CEAS_08, SpamAssassin) — these are **not separated** in this system.

---

## Technologies

| Component | Technology |
|---|---|
| Language | Python 3.13.3 |
| Agent 1 (Headers) | Scikit-learn (`joblib`-serialized `SmoothedCategoricalNB`, custom feature extraction) |
| Agent 2 (Text) | PyTorch `2.15.0+cpu`, HuggingFace Transformers `5.24.1`, `safetensors 0.8.0` |
| Agent 3 (Fusion) | Scikit-learn Logistic Regression, `joblib 1.6.0` |
| Interface | Streamlit `1.67.0` |
| Data processing | pandas `2.3.3`, numpy `2.1.3`, scipy `1.16.3` |

---

## Features

The Streamlit interface (entry point: `phishguard_app/app.py`) provides:

- **Overview dashboard** — system status, session KPIs, agent readiness.
- **Analyze Email page** — manual header + body entry, or `.eml` file upload.
- **Per-agent result breakdown** — individual scores and confidence for each agent, with transparent probability display.
- **Final verdict** — binary Safe / Not Safe from Agent 3 fusion (only when all agents succeed).
- **Agent 1/2 disagreement detection** — flagged when agents' binary predictions differ.
- **Link advisory** — offline HTML `<a href>` extraction and visible-text vs. href mismatch detection.
- **How It Works page** — architecture, preprocessing contracts, evaluation metrics.
- **About page** — project scope, dataset split visualization, live agent inventory, and local run guide.

---

## Repository Structure

```text
anti-phishing-firewall/
├── .gitattributes                 # Marks *.joblib artifacts as binary
├── .github/
│   └── workflows/
│       └── tests.yml              # CI: runs pytest on push/PR to main
├── .gitignore                     # Excludes data/, models/, venvs
├── .streamlit/
│   └── config.toml                # Root-level dark-violet Streamlit theme
├── Agent1_Binary.ipynb            # Agent 1 training notebook (executed, v8.0.0-binary)
├── Agent3_MetaClassifier.ipynb    # Agent 3 training notebook (executed)
├── agent1_binary_outputs/         # Agent 1 artifacts (model, scores, metadata)
│   ├── agent1_header.py           # Standalone feature extractor and Naive Bayes module
│   ├── agent1_binary_model.joblib # Frozen binary model bundle
│   ├── agent1_binary_meta.json    # Reproducibility metadata and evaluation metrics
│   ├── agent1_scores.csv          # Contract scores (email_id, split, nb_score)
│   ├── agent1_scores_detailed.csv # Detailed per-email scores with header completeness
│   └── reference_examples.json   # Smoke-test reference examples
├── agent2_metrics.json            # Agent 2 evaluation metrics and environment metadata
├── agent3_outputs/                # Agent 3 artifacts (model, config, metadata)
│   ├── agent3.py                  # Standalone inference module
│   ├── agent3_logreg.joblib       # Frozen Logistic Regression model
│   ├── agent3_meta.json           # Coefficients, threshold, evaluation metrics
│   ├── agent3_config.json         # Configuration (threshold, feature order)
│   └── reference_examples.json   # Smoke-test reference examples
├── inspect_data.py                # Exploratory data inspection script
├── make_dataset.py                # Shared dataset builder (emails_clean.csv)
├── notebooks/
│   └── train_transformer.ipynb    # Agent 2 DistilBERT training notebook
├── phishguard_app/                # Streamlit application (entry point: app.py)
│   ├── .streamlit/config.toml     # App-level theme config
│   ├── agents/                    # Agent adapters with graceful degradation
│   │   ├── agent1_adapter.py
│   │   ├── agent2_adapter.py      # Includes auto-download + SHA-256 verification
│   │   └── agent3_adapter.py
│   ├── pages/                     # Streamlit multipage structure
│   │   ├── 1_Analyze_Email.py
│   │   ├── 2_How_It_Works.py
│   │   └── 3_About.py
│   ├── tests/                     # Automated test suite (66 tests)
│   ├── ui/components.py           # Shared UI components and charts
│   ├── app.py                     # Streamlit entry point (Overview dashboard)
│   ├── config.py                  # Paths, colors, app metadata
│   ├── formatting.py              # Probability display formatting
│   ├── link_advisory.py           # Offline HTML link extraction and mismatch detection
│   ├── orchestrator.py            # Agent coordination and pipeline execution
│   ├── parser.py                  # .eml and manual email parsing
│   ├── requirements.txt           # Deployment dependencies (authoritative)
│   └── result_presenter.py        # Result formatting and verdict logic
├── reference_examples.json        # Agent 2 reference examples (7 verified examples)
├── requirements.txt               # Shared research environment dependencies
├── text_agent.py                  # Agent 2 standalone inference module
├── text_baseline.py               # Agent 2 TF-IDF baseline comparison script
├── transformer_scores.csv         # Agent 2 offline predictions (14,683 val+test rows)
└── verify_agent3.py               # Agent 3 verification script (requires dataset files)
```

> `data/` (raw datasets) and `models/` (Agent 2 weights) are excluded from Git via `.gitignore`. See [Model Weights](#model-weights) below.

---

## Local Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/WASSIMMAHOUNI/anti-phishing-firewall.git
cd anti-phishing-firewall
```

### 2. Create a virtual environment (Python 3.13 required)

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r phishguard_app/requirements.txt
```

### 4. Agent 2 model weights

Agent 2 weights (~247 MB) are **not stored in Git** (see [Model Weights](#model-weights)). They are downloaded, SHA-256 verified, and cached automatically on first launch. No manual step is needed.

If you prefer to download manually:

```bash
mkdir -p models/distilbert_phishing_model
curl -L -o distilbert_phishing_model.zip \
  https://github.com/WASSIMMAHOUNI/anti-phishing-firewall/releases/download/v1.0-agent2-model/distilbert_phishing_model.zip
unzip -oq distilbert_phishing_model.zip -d models/distilbert_phishing_model/
```

### 5. Run the Streamlit application

```bash
streamlit run phishguard_app/app.py
```

The app opens at `http://localhost:8501`. On first launch with no local weights, Agent 2 automatically downloads and verifies its model (~247 MB). Expect 1–3 minutes on a fast connection.

---

## Model Weights

Agent 2 (DistilBERT) model weights (`model.safetensors`, ~268 MB unpacked) are distributed via GitHub Releases and **not committed to Git** because:

1. Large binary files bloat repository clone time and storage.
2. Git is not designed for binary ML artifacts.
3. GitHub LFS and release assets provide reliable, versioned distribution.

**Official release:** [`v1.0-agent2-model`](https://github.com/WASSIMMAHOUNI/anti-phishing-firewall/releases/tag/v1.0-agent2-model)

**Archive:** `distilbert_phishing_model.zip` (247.2 MB compressed, 268 MB unpacked)

**SHA-256:** `f0d715fa7f53a8bad16b5d37315b18f6001ade7dbe88ecd7b338c74fdc711a38`

**Required files after extraction:**
- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`

**Automatic download** (`phishguard_app/agents/agent2_adapter.py`):
- Checks for a valid local model directory before downloading.
- Streams the archive to a temporary file, verifies SHA-256, then extracts.
- Falls back to `$TMPDIR/phishguard_models/` if the primary directory is not writable.
- Reports a clear `unavailable` status (never fabricates scores) if download fails.
- Reuses a valid local model on subsequent runs — no re-download needed.

**Recovery if download fails:**
1. Download `distilbert_phishing_model.zip` manually from the release above.
2. Extract to `models/distilbert_phishing_model/` in the repository root.
3. Restart the application.

---

## Testing

The automated test suite covers all application logic without requiring the Agent 2 model weights (the download is mocked):

```bash
pytest phishguard_app/tests -v
```

**Baseline result:** 66 passed locally with real Agent 2 weights (Python 3.13.3, pytest 9.2.0); 64 passed, 2 skipped in GitHub Actions CI (the 2 tests requiring the 247 MB model weights are skipped when `models/` is not present).

**Coverage:**
- Agent 1 adapter: reference examples, edge cases, header completeness, insufficient-evidence flag.
- Agent 2 adapter: model download, SHA-256 verification, corrupted/incomplete archive handling, tokenizer loading, unavailable behavior.
- Agent 3 adapter: reference examples, invalid probability rejection (NaN, Inf, bool, out-of-range).
- Orchestrator: full pipeline, Agent 3 blocked when upstream fails, invalid probability guard.
- Parser: `.eml` files, manual dict input, HTML bodies, multipart with attachments.
- Result enhancements: probability formatting, threshold resolution, disagreement detection, link advisory, fusion explanation.
- Result presenter: final verdict presence/absence, no fabricated verdicts when Agent 3 fails.

**CI:** Tests run automatically on every push to `main` and every pull request via GitHub Actions (`.github/workflows/tests.yml`).

---

## Evaluation and Results

### Agent 1 — Header Naive Bayes

> All metrics below reflect **Agent 1 (header-only binary Naive Bayes) only**. Each protocol enforces different grouping constraints; their metrics are not directly comparable.

**Nested Sender-Disjoint Cross-Validation (5-fold outer / 4-fold inner):**

| Metric | Value |
|---|---|
| Accuracy | 0.9404 |
| Precision (Not Safe) | 0.9413 |
| Recall (Not Safe) | 0.9538 |
| F1 (Not Safe) | 0.9475 |
| Macro F1 | 0.9393 |
| ROC-AUC | 0.9867 |
| Average Precision | 0.9896 |

**Validation split (7,340 rows, never used for fitting or tuning):**

| Metric | Value |
|---|---|
| Accuracy | 0.9512 |
| F1 (Not Safe) | 0.9568 |
| ROC-AUC | 0.9901 |

**Known limitations:**
- **Corpus/class confounding:** `Safe` examples come from CEAS_08 and SpamAssassin corpora; phishing from Nazario and Nigerian_Fraud. Header features can partially reflect corpus-specific metadata habits rather than purely semantic signals.
- **Source-shift stress (LOSO):** Held-out CEAS_08 accuracy drops to 0.69; SpamAssassin to 0.74. Agent 1 alone is insufficient for generalizing across unseen email sources.
- **Header ceiling:** Compromised legitimate accounts can send malicious emails with clean headers, motivating Agent 2 and Agent 3.

### Agent 2 — DistilBERT Text Classifier

| Split | Samples | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Validation | 7,340 | 0.9950 | 0.9955 | 0.9997 |
| Test (shared split, `agent3_meta.json`) | 7,343 | 0.9950 | 0.9955 | 0.9998 |

> **Metrics note:** The shared test-split values above come from `agent3_outputs/agent3_meta.json` (`test_metrics.agent2_alone`), which evaluates the finalized Agent 2 predictions used by Agent 3. (`agent2_metrics.json`'s `test` block retains an earlier `0.9879` / `0.9893` / `0.9992` snapshot.)

LOSO held-out CEAS_08 accuracy: 0.8226 (vs. Agent 1's 0.69).

### Agent 3 — Logistic Regression Meta-Classifier

Trained on the validation split (7,340 rows) using `nb_score` and `text_score` as features. Evaluated once on the shared test split (7,343 rows, `agent3_outputs/agent3_meta.json`):

| Metric | Value |
|---|---|
| Accuracy | 0.9947 |
| Precision | 0.9952 |
| Recall | 0.9954 |
| F1 | 0.9953 |
| ROC-AUC | 0.9997 |
| Coefficients | `nb_logit=0.3167`, `text_logit=0.5671`, `intercept=-0.1846` |
| Best C | 0.01 |

> **Fusion vs. Agent 2 alone:** On the shared test split, Agent 3 fusion (`0.9947` accuracy, `0.9953` F1, `0.9997` ROC-AUC) is marginally below Agent 2 alone (`0.9950` accuracy, `0.9955` F1, `0.9998` ROC-AUC), while combining both header and text modalities for multi-signal robustness. Full test-split metrics are recorded in `agent3_outputs/agent3_meta.json`.

---

## Streamlit Cloud Deployment

> The instructions below describe how to configure Streamlit Community Cloud. The application has not yet been deployed; this guide reflects the intended configuration.

### Steps

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. **Repository:** `WASSIMMAHOUNI/anti-phishing-firewall`
3. **Branch:** `main`
4. **Main file path:** `phishguard_app/app.py`
5. Open **Advanced settings**:
   - **Python version:** `3.13`
   - **Secrets:** *(none required)*
6. Click **Deploy**.

Streamlit Cloud automatically installs `phishguard_app/requirements.txt` when the main file is inside `phishguard_app/`.

### First-boot behavior

On the first deployment start, Agent 2 automatically:
1. Detects that model weights are absent.
2. Downloads `distilbert_phishing_model.zip` (~247 MB) from release `v1.0-agent2-model`.
3. Verifies the SHA-256 checksum.
4. Extracts to a writable directory (falls back to `$TMPDIR/phishguard_models/` if needed).
5. Loads the model into memory.

**Expected first-boot time:** 3–10 minutes depending on Streamlit Cloud's download speed and available RAM.

### Known deployment risks

| Risk | Details |
|---|---|
| Memory | Streamlit Community Cloud has a ~1 GB RAM limit. DistilBERT + PyTorch may approach this. Monitor the resource usage panel. |
| Cold-start download | The 247 MB model download happens on every cold restart (ephemeral disk). |
| PyTorch wheel on Linux | `torch==2.15.0+cpu` from the PyTorch CPU index is pinned in `phishguard_app/requirements.txt`. Availability of the `+cpu` wheel for Python 3.13 on Linux has not been validated on Streamlit Cloud. Monitor the build log on first deploy. |
| `--extra-index-url` | Streamlit Cloud supports `--extra-index-url` in requirements files; this is configured in `phishguard_app/requirements.txt`. |

---

## Dataset

The shared dataset (`emails_clean.csv`, 48,939 rows after deduplication) combines four public email corpora: CEAS_08, SpamAssassin, Nazario, and Nigerian_Fraud.

Split: 70% train (34,256) / 15% val (7,340) / 15% test (7,343), fixed seed 42.

Raw datasets are excluded from Git via `.gitignore`. They must be obtained separately and placed in `data/emails/`. Run `make_dataset.py` to generate `data/processed/emails_clean.csv`.

Agent 2 offline predictions are committed as `transformer_scores.csv` (SHA-256: `DFC315D2411E72B898E88977A81A6558FD55065540070371B2646D59C11A00B2` in LF encoding).

---

## Team and Academic Information

*To be completed by the project team:*

- **Institution:** `[University / Department Name]`
- **Course:** `[Course Name / Code]`
- **Supervisor:** `[Supervisor Name]`
- **Team Members:**
  - **Agent 1 (Header Classification):** `WASSIMMAHOUNI`
  - **Agent 2 (Text Classification):** `[Name]`
  - **Agent 3 (Meta-Classifier & Integration):** `ayadmaria02-sys`
