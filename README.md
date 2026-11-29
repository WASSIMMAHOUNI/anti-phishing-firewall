# PHISHGUARD — Multi-Agent Email Security Platform

PHISHGUARD is an academic machine learning project designed to analyze incoming emails using a multi-agent binary classification architecture. It combines **email header analysis**, **Transformer-based text classification**, and **Logistic Regression fusion** to classify emails as **Safe (`0`)** or **Not Safe (`1`)**.

The system uses three specialized agents, each responsible for a different part of the email analysis process, and provides an interactive Streamlit interface for email inspection.

> **Project Status:** All three agents are implemented and integrated. The Streamlit application is complete and prepared for deployment. A public live deployment has not yet been configured.

---

## Project Overview

Phishing and spam emails often combine deceptive sender information, suspicious metadata, and persuasive or malicious message content.

Analyzing only one aspect of an email may overlook important warning signals. PHISHGUARD addresses this through a multi-agent architecture in which each agent specializes in a different analysis task.

The system consists of:

- **Agent 1 — Header Analysis:** Uses Naive Bayes to analyze email header information.
- **Agent 2 — Text Analysis:** Uses a fine-tuned DistilBERT Transformer to analyze the email subject and body.
- **Agent 3 — Meta-Classifier:** Uses Logistic Regression to combine the outputs of the first two agents and produce the final classification.
- **Streamlit Interface:** Provides an interactive dashboard for analyzing emails and inspecting individual agent results.

---

## System Architecture

```mermaid
flowchart TD
    A["Email Input"] --> B["Agent 1: Header Analysis"]
    A --> C["Agent 2: Text Analysis"]

    B --> D["Agent 3: Logistic Regression"]
    C --> D

    D --> E["Final Classification"]
    E --> F["Safe (0)"]
    E --> G["Not Safe (1)"]
```

### Agent Responsibilities

| Agent | Algorithm | Input | Output |
|---|---|---|---|
| Agent 1 | Regularized Naive Bayes | Sender, receiver, date, subject headers | `nb_score = P(Not Safe)` |
| Agent 2 | Fine-tuned DistilBERT | Email subject and body | `text_score = P(Not Safe)` |
| Agent 3 | Logistic Regression | Agent 1 and Agent 2 probabilities | Final binary classification |

### Important System Behavior

- Agent 1 analyzes email headers without accessing the email body.
- Agent 2 analyzes the subject and body text.
- Agent 3 combines both agents' probability scores.
- The application does not produce a final verdict if Agent 3 fails or either upstream agent is unavailable.
- Individual agent results can still be displayed when available.
- The system does not fabricate predictions when an agent is unavailable.

---

## Classification Convention

PHISHGUARD uses a binary classification system.

| Label | Classification | Meaning |
|---|---|---|
| `0` | Safe | Legitimate email |
| `1` | Not Safe | Spam or phishing email |

**Not Safe** combines spam and phishing into one category. The system does not distinguish between these two threat types in its final classification.

Agent 1 and Agent 2 return continuous probabilities representing `P(Not Safe)`. Agent 3 uses these probabilities to produce the final binary prediction.

---

## Technologies

| Component | Technology |
|---|---|
| Programming Language | Python 3.13 |
| Agent 1 — Header Analysis | Scikit-learn, Naive Bayes, Joblib |
| Agent 2 — Text Analysis | PyTorch, Hugging Face Transformers, DistilBERT |
| Agent 3 — Prediction Fusion | Scikit-learn, Logistic Regression |
| Data Processing | Pandas, NumPy, SciPy |
| Web Interface | Streamlit |
| Testing | Pytest |
| Version Control and CI | Git, GitHub Actions |

---

## Application Features

The Streamlit application (`phishguard_app/app.py`) provides the following features:

- **Overview Dashboard:** Displays system status, agent readiness, and session information.
- **Email Analysis:** Allows users to enter email information manually or upload an `.eml` file.
- **Individual Agent Results:** Displays the outputs and confidence information of the available agents.
- **Final Classification:** Displays the final Safe / Not Safe verdict produced by Agent 3.
- **Agent Disagreement Detection:** Identifies cases where Agent 1 and Agent 2 produce different binary predictions.
- **Link Advisory:** Extracts HTML links and identifies possible mismatches between visible link text and actual destinations.
- **How It Works:** Explains the system architecture, agent responsibilities, and evaluation results.
- **About:** Presents project information, dataset details, and application information.

---

## Repository Structure

```text
anti-phishing-firewall/
├── .gitattributes
├── .github/
│   └── workflows/
│       └── tests.yml
├── .gitignore
├── .streamlit/
│   └── config.toml
├── Agent1_Binary.ipynb
├── Agent3_MetaClassifier.ipynb
├── agent1_binary_outputs/
│   ├── agent1_header.py
│   ├── agent1_binary_model.joblib
│   ├── agent1_binary_meta.json
│   ├── agent1_scores.csv
│   ├── agent1_scores_detailed.csv
│   └── reference_examples.json
├── agent2_metrics.json
├── agent3_outputs/
│   ├── agent3.py
│   ├── agent3_logreg.joblib
│   ├── agent3_meta.json
│   ├── agent3_config.json
│   └── reference_examples.json
├── notebooks/
│   └── train_transformer.ipynb
├── phishguard_app/
│   ├── agents/
│   │   ├── agent1_adapter.py
│   │   ├── agent2_adapter.py
│   │   └── agent3_adapter.py
│   ├── pages/
│   │   ├── 1_Analyze_Email.py
│   │   ├── 2_How_It_Works.py
│   │   └── 3_About.py
│   ├── tests/
│   ├── ui/
│   │   └── components.py
│   ├── .streamlit/
│   │   └── config.toml
│   ├── app.py
│   ├── config.py
│   ├── formatting.py
│   ├── link_advisory.py
│   ├── orchestrator.py
│   ├── parser.py
│   ├── requirements.txt
│   └── result_presenter.py
├── inspect_data.py
├── make_dataset.py
├── reference_examples.json
├── requirements.txt
├── text_agent.py
├── text_baseline.py
├── transformer_scores.csv
└── verify_agent3.py
```

Raw datasets (`data/`) and Agent 2 model weights (`models/`) are excluded from Git.

---

## Local Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/WASSIMMAHOUNI/anti-phishing-firewall.git
cd anti-phishing-firewall
```

### 2. Create a Virtual Environment

Python 3.13 is used for the application environment.

```bash
python3.13 -m venv .venv
```

Activate it:

**Linux / macOS**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r phishguard_app/requirements.txt
```

### 4. Run the Application

```bash
streamlit run phishguard_app/app.py
```

The application will be available locally at:

`http://localhost:8501`

On first launch, Agent 2 automatically downloads its model weights if they are not already available locally.

---

## Agent 2 Model Weights

The fine-tuned DistilBERT model weights are not stored directly in the Git repository because of their size.

They are distributed through GitHub Releases.

**Official release:**

https://github.com/WASSIMMAHOUNI/anti-phishing-firewall/releases/tag/v1.0-agent2-model

- Archive: `distilbert_phishing_model.zip`
- Compressed size: approximately 247 MB
- Unpacked size: approximately 268 MB

**SHA-256 checksum:**

`f0d715fa7f53a8bad16b5d37315b18f6001ade7dbe88ecd7b338c74fdc711a38`

The Agent 2 adapter:

- Checks whether valid local model files already exist.
- Downloads the model archive when necessary.
- Verifies the SHA-256 checksum.
- Extracts the model safely.
- Reuses valid local weights on subsequent launches.
- Reports an unavailable status if the download or loading process fails.

The application does not generate artificial Agent 2 predictions when the model is unavailable.

---

## Evaluation and Results

The following metrics are taken from the saved evaluation artifacts. Agent-specific results and final fusion results are reported separately.

### Agent 1 — Header-Based Naive Bayes

Agent 1 uses a regularized binary Naive Bayes architecture to analyze email headers.

**Nested Sender-Disjoint Cross-Validation:**

| Metric | Value |
|---|---:|
| Accuracy | 0.9404 |
| Precision (Not Safe) | 0.9413 |
| Recall (Not Safe) | 0.9538 |
| F1 (Not Safe) | 0.9475 |
| Macro F1 | 0.9393 |
| ROC-AUC | 0.9867 |
| Average Precision | 0.9896 |

**Validation Split:**

| Metric | Value |
|---|---:|
| Accuracy | 0.9512 |
| F1 (Not Safe) | 0.9568 |
| ROC-AUC | 0.9901 |

**Known Limitations:**

- Header information alone may not reveal malicious messages sent from compromised legitimate accounts.
- Header patterns can reflect characteristics of the source email corpora.
- Performance decreases on some unseen-source stress tests, demonstrating the limitations of relying exclusively on headers.

### Agent 2 — DistilBERT Text Classifier

Agent 2 uses a fine-tuned DistilBERT Transformer to analyze email subject and body text.

| Split | Samples | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Validation | 7,340 | 0.9950 | 0.9955 | 0.9997 |
| Test | 7,343 | 0.9950 | 0.9955 | 0.9998 |

The shared test-split metrics are taken from `agent3_outputs/agent3_meta.json`, under `test_metrics.agent2_alone`.

**Metrics clarification:** `agent2_metrics.json` contains an earlier test prediction snapshot with Accuracy 0.9879, F1 0.9893, and ROC-AUC 0.9992. The finalized Agent 2 predictions used for Agent 3 evaluation are recorded in `agent3_meta.json`. The two snapshots are not identical and should not be treated as the same prediction run.

### Agent 3 — Logistic Regression Meta-Classifier

Agent 3 combines the probability outputs from Agent 1 and Agent 2.

It was trained using the validation split (7,340 rows) and evaluated once on the shared test split (7,343 rows).

| Metric | Value |
|---|---:|
| Accuracy | 0.9947 |
| Precision | 0.9952 |
| Recall | 0.9954 |
| F1 | 0.9953 |
| ROC-AUC | 0.9997 |
| Best C | 0.01 |

**Model coefficients:**

- `nb_logit = 0.3167`
- `text_logit = 0.5671`
- `intercept = -0.1846`

**Fusion comparison:**

On the shared test split, Agent 3 fusion is marginally below Agent 2 alone:

- Agent 2 Accuracy: 0.9950
- Agent 3 Accuracy: 0.9947
- Agent 2 F1: 0.9955
- Agent 3 F1: 0.9953

Although the fusion does not improve these headline metrics, it combines two different information sources: email headers and message content. The results are reported transparently rather than claiming an improvement that the evaluation does not demonstrate.

---

## Dataset

The shared email dataset contains 48,939 rows after deduplication and combines four public email corpora:

- CEAS_08
- SpamAssassin
- Nazario
- Nigerian_Fraud

The dataset is divided into:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 34,256 | 70% |
| Validation | 7,340 | 15% |
| Testing | 7,343 | 15% |
| **Total** | **48,939** | **100%** |

The split uses a fixed random seed (`42`).

The raw datasets are not included in the repository. They must be obtained separately and placed in `data/emails/`.

Run the following command to generate the processed dataset:

```bash
python make_dataset.py
```

The target labels are:

- `0`: Safe
- `1`: Not Safe (spam and phishing combined)

---

## Testing and Continuous Integration

PHISHGUARD includes an automated test suite covering the application components and agent integrations.

Run the tests locally:

```bash
pytest phishguard_app/tests -v
```

**Latest reported results:**

- Local environment with actual Agent 2 weights: **66 passed**.
- GitHub Actions CI: **64 passed, 2 skipped**.

The two CI tests requiring the actual model weights are skipped when those weights are not present in the clean CI environment.

Test coverage includes:

- Agent 1 adapter and header processing.
- Agent 2 model download and checksum verification.
- Agent 3 inference and probability validation.
- Multi-agent orchestration and failure handling.
- Email parsing and `.eml` uploads.
- Result formatting and final verdict handling.
- Link advisory and agent disagreement detection.

GitHub Actions runs the automated tests on pushes to `main` and pull requests.

---

## Deployment

PHISHGUARD is prepared for deployment using Streamlit Community Cloud. A public deployment has not yet been configured.

**Deployment configuration:**

| Setting | Value |
|---|---|
| Platform | Streamlit Community Cloud |
| Repository | `WASSIMMAHOUNI/anti-phishing-firewall` |
| Branch | `main` |
| Main file path | `phishguard_app/app.py` |
| Python version | 3.13 |
| Secrets | None required |

Deployment platform:

https://share.streamlit.io/

### First Launch

On its first launch in an environment without local model weights, Agent 2 automatically downloads and verifies its model archive before loading the Transformer.

The first startup may take several minutes depending on network speed and available resources.

### Deployment Considerations

- **Memory:** The DistilBERT model and PyTorch runtime require sufficient memory. Available resources depend on the hosting plan and runtime configuration.
- **Cold starts:** The model may need to be downloaded again after a hosting restart if the environment does not retain its local files.
- **Model download:** The first launch depends on access to the GitHub Release containing the model archive.
- **Dependencies:** The application uses a CPU-only PyTorch dependency configuration. GitHub Actions has successfully tested dependency installation on Ubuntu with Python 3.13, but the actual Streamlit Cloud deployment should still be verified through its build logs.

---

## Limitations

PHISHGUARD is an academic machine learning project and should be considered an assistive email analysis tool rather than a guarantee of email safety.

- Classification depends on the quality and representativeness of the training data.
- False positives and false negatives remain possible.
- Spam and phishing are combined into one Not Safe category.
- The system does not guarantee detection of every malicious email.
- Agent 2 requires model weights and sufficient resources to load the Transformer.
- Deployment availability depends on the hosting platform and model download availability.

Users should always exercise caution with suspicious emails and verify sensitive requests through trusted channels.

---

## Team and Academic Information

- **Institution:** [University / Department Name]
- **Course:** [Course Name / Code]
- **Supervisor:** [Supervisor Name]

**Team Members:**

- **Agent 1 — Header Classification:** WASSIMMAHOUNI
- **Agent 2 — Text Classification:** [Name]
- **Agent 3 — Meta-Classifier and Integration:** [Name]

---

*PHISHGUARD — Multi-Agent Email Security Platform*
