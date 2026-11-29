# PHISHGUARD App — Setup & Run Guide

## Overview

PHISHGUARD is a Streamlit web interface for the Multi-Agent Anti-Phishing Firewall.
It runs three independent ML agents in sequence to classify an email as **Safe (`0`)** or **Not Safe (`1`)**:

1. **Agent 1** — Header-based binary Naive Bayes (`agent1_binary_outputs/`)
2. **Agent 2** — DistilBERT text classifier (`text_agent.py` + `models/distilbert_phishing_model/`)
3. **Agent 3** — Logistic Regression fusion meta-classifier (`agent3_outputs/agent3.py` + `agent3_logreg.joblib`)

---

## Requirements

- Python **3.13** (matches the serialized Agent 1 and Agent 3 scikit-learn `1.6.1` artifacts)
- CPU-only PyTorch supported (suitable for low-RAM / non-GPU machines; models are loaded once via `@st.cache_resource`)

---

## Installation

```bash
# 1. Install CPU PyTorch first (verified version on Windows / non-GPU machines)
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu

# 2. Install remaining pinned dependencies from the repo root
pip install -r phishguard_app/requirements.txt
```

> **Note:** `phishguard_app/requirements.txt` is the authoritative deployment dependency file. `phishguard_app/requirements_app.txt` is **deprecated** and kept only for backward compatibility.

### Agent 2 Weights (Automatic Download & Verification)

Agent 2's weights (`268 MB` unpacked) are excluded from Git via `.gitignore` (`models/`).
On first startup, `Agent2Adapter` automatically:

1. Checks `models/distilbert_phishing_model/` (and `$TMPDIR/phishguard_models/` as a fallback) for existing weights.
2. If missing, downloads `distilbert_phishing_model.zip` (~247 MB) from GitHub Release `v1.0-agent2-model`.
3. Verifies the archive's SHA-256 checksum (`f0d715fa7f53a8bad16b5d37315b18f6001ade7dbe88ecd7b338c74fdc711a38`).
4. Safely extracts the archive and caches it locally for subsequent runs.

---

## Running the App

```bash
# From the repo root
streamlit run phishguard_app/app.py
```

Open `http://localhost:8501` in your browser.

---

## Running Tests

```bash
# From the repo root
python -m pytest phishguard_app/tests/ -v
```

---

## Environment Variables (Optional Path Overrides)

| Variable | Default | Description |
|---|---|---|
| `AGENT1_DIR` | `../agent1_binary_outputs` | Path to Agent 1 artifacts |
| `AGENT2_MODEL_DIR` | `../models/distilbert_phishing_model` | Path to Agent 2 weights |
| `AGENT2_SCRIPT_DIR` | `../` (repo root) | Directory containing `text_agent.py` |
| `AGENT3_DIR` | `../agent3_outputs` | Path to Agent 3 artifacts |
