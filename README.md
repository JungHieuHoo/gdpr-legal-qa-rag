# GDPR Legal Question Answering

This project compares three sequence-to-sequence systems that answer English questions about the EU General Data Protection Regulation (**GDPR**, Regulation (EU) 2016/679). The primary experiment is **`expanded_v2`**, which expands the dataset to **1,000** deduplicated EU GDPR QA pairs (**800 train / 100 validation / 100 test**) and fixes the M3 prompt truncation issue so **0/100** test questions are truncated. The earlier 82-sample **`baseline_v1`** run is preserved under `runs/baseline_v1/` and `data/processed_baseline_v1/` for reference.

## Systems

| System | Method | Entry point |
| --- | --- | --- |
| M1 | Train Google T5 Efficient Tiny (`15.57M` params) from randomly initialized weights. | [`train.py`](train.py) |
| M2 | Fine-tune pretrained Google T5 Efficient Tiny weights on the same split. | [`train.py`](train.py) |
| M3 | Hybrid RAG (FAISS + BM25 fused with RRF, Top-3 GDPR passages) + Legal Citations using the selected M2 checkpoint. | [`run_rag_m3.py`](run_rag_m3.py) |

M1 and M2 use the exact same architecture (`google/t5-efficient-tiny`, revision `3441d7e`: 4 encoder layers, 4 decoder layers, hidden size 256, FFN 1,024, 4 attention heads, 15,570,688 parameters), tokenizer, training split, and training hyperparameters. M3 reuses `M2_best_checkpoint` with a question-first prompt (`answer briefly: {question}\ncontext:\n{passages}`, capped at 100 words/passage within a 512-token input limit) and aligned decoding (`max_new_tokens=160`, `num_beams=2`, `no_repeat_ngram_size=3`).

## Data and retrieval index

[`prepare_data.py`](prepare_data.py) builds the **1,000-sample** English EU GDPR QA dataset (`expanded_gdpr_v2`) by combining three open-license EU GDPR sources:
- **[SNTSVV/ClaimRAG-LAW](https://huggingface.co/datasets/SNTSVV/ClaimRAG-LAW)** (CC BY 4.0): 82 clean GDPR QA pairs (filtered from 149 source rows).
- **[AYI-NEDJIMI/gdpr-en](https://huggingface.co/datasets/AYI-NEDJIMI/gdpr-en)** (Apache-2.0): 33 concise GDPR QA pairs.
- **[cycloevan/gdpr-sft-2277-combined](https://huggingface.co/datasets/cycloevan/gdpr-sft-2277-combined)** (Apache-2.0): 885 EU GDPR QA pairs (excluding non-GDPR regulations such as CTR/NIS2/AI Act/UK GDPR, with deterministic concise-answer extraction ≤ 120 words).

All 1,000 samples (answer length 2–120 words) are clustered into **862 independent near-duplicate groups** (86 multi-sample groups kept intact within a single split) before splitting with seed `42`. Audit details are written to `data/processed/preprocessing_audit.json`.

| Split | Questions | Purpose |
| --- | ---: | --- |
| [Train](data/processed/train.json) | 800 | Update M1 and M2 model weights |
| [Validation](data/processed/val.json) | 100 | Select the M1 and M2 checkpoints |
| [Test](data/processed/test.json) | 100 | Evaluate M1, M2, and M3 on identical question IDs |

M3 retrieves from a separate legal corpus built from the [official English text of Regulation (EU) 2016/679](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng). [`build_index.py`](build_index.py) splits `data/raw/gdpr_full.pdf` into **621 structure-aware chunks** (210 Recital chunks + 411 Article chunks, max 250 words with 40-word overlap), encodes them with `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized), and indexes them in `FAISS IndexFlatIP`. The leakage audit in [`index_meta.json`](index/index_meta.json) verifies **0 leaked test questions** and **0 leaked reference answers** (`status: CLEAN`).

## Results (`expanded_v2`)

M1 and M2 were trained for **15 epochs** (1,500 optimizer steps), batch size 8, AdamW (`lr = 0.0005`, weight decay `0.01`, gradient clipping `1.0`, seed `42`) on an NVIDIA GeForce RTX 5060 Laptop GPU (`PyTorch 2.9.1+cu128`). Both selected epoch 15 by lowest validation cross-entropy loss.

| Model | Train loss (Ep 1 → Ep 15) | Val loss (Ep 1 → Ep 15) | Best Epoch | Time |
| --- | :---: | :---: | ---: | ---: |
| M1 | 8.3025 → 3.5777 | 7.2694 → **4.1816** | 15 | 234.17s |
| M2 | 5.3645 → 3.3105 | 3.9261 → **3.1297** | 15 | 215.17s |

Evaluation scores (%) on the same **100 held-out test questions** (`0/100` questions truncated in M3):

| System | Exact Match | Token F1 | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 0.00 | 14.43 | 18.21 | 3.48 | 13.16 | 74.45 |
| M2 | 0.00 | 22.62 | 28.01 | **8.44** | **19.78** | 78.97 |
| M3 | 0.00 | **26.65** | **33.37** | 8.38 | 19.17 | **79.52** |

### Independent Legal Citation Evaluation (M3)

- **Citation Coverage (N = 100):** **100.0%** (100/100 answers include standardized GDPR citations).
- **Manual Audit on 20 Stratified Test Questions** (all 4 ClaimRAG-LAW + all 4 AYI-NEDJIMI + 12 Cycloevan samples, recorded in [`citation_evaluation_sheet.csv`](runs/expanded_v2/citation_evaluation_sheet.csv)):
  - **Identifies Correct Provision (Primary Rank-1 Citation):** **50.0%** (10/20)
  - **Provision Supports Generated Answer:** **0.0%** (0/20) — reflecting the grounding bottleneck of the 15.5M-parameter T5-tiny generator despite accurate retrieval.
- **Automated Article Recall (83 test questions referencing explicit GDPR Articles):** **49.4%** (41/83) exact Article match at Rank-1, **72.3%** (60/83) within Top-3 retrieved passages.

## Reproduce the experiment

Run these commands from `NLP_Final/` in PowerShell:

### Set up the environment

```powershell
python -m venv .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt
```

### Prepare data, train M1/M2, run M3, and evaluate (`expanded_v2`)

```powershell
& $python prepare_data.py
& $python train.py --output runs/expanded_v2 --epochs 15 --batch-size 8 --lr-m1 0.0005 --lr-m2 0.0005 --max-target-tokens 256 --device auto
& $python run_rag_m3.py --run_dir runs/expanded_v2 --retriever hybrid --top_k 3
& $python evaluate.py --run_dir runs/expanded_v2
```

To score the saved `expanded_v2` predictions without retraining:

```powershell
& $python evaluate.py --run_dir runs/expanded_v2
```

## Run the Interactive Web App

Launch the built-in FastAPI demo web app (`app.py`):

```powershell
& $python app.py
```

Open `http://127.0.0.1:8000` in your browser to:
- Compare **M1**, **M2**, and **M3** live on custom or preset GDPR questions.
- Inspect **Hybrid (FAISS + BM25 + RRF)**, **FAISS**, or **BM25** retrieved passages and legal citations.
- Browse all **100 held-out test samples** and featured error-analysis cases side by side.

## Outputs (`runs/expanded_v2/`)

| File | Contents |
| --- | --- |
| [`training_validation_loss.png`](runs/expanded_v2/training_validation_loss.png) | Training & validation loss curves for M1 and M2 |
| [`M1_training.json`](runs/expanded_v2/M1_training.json), [`M2_training.json`](runs/expanded_v2/M2_training.json) | Full training configuration, hardware, and timing logs |
| [`evaluation_summary.csv`](runs/expanded_v2/evaluation_summary.csv) | Aggregate EM, Token F1, ROUGE-1/2/L, and BERTScore F1 for M1–M3 |
| [`per_sample_comparison.csv`](runs/expanded_v2/per_sample_comparison.csv) | Per-question predictions and scores across all 100 test questions |
| [`M3_predictions.json`](runs/expanded_v2/M3_predictions.json) | Generated answers, retrieved passages, and legal citations |
| [`error_analysis_candidates.json`](runs/expanded_v2/error_analysis_candidates.json) | Candidate improvement and error cases for qualitative analysis |
| [`citation_evaluation_sheet.csv`](runs/expanded_v2/citation_evaluation_sheet.csv) | Stratified manual citation review sheet |
| [`citation_evaluation_summary.json`](runs/expanded_v2/citation_evaluation_summary.json) | Independent citation evaluation summary |

## Sources

- Souvick Das, Sallam Abualhaija, and Domenico Bianculli. [ClaimRAG-LAW dataset](https://huggingface.co/datasets/SNTSVV/ClaimRAG-LAW) (CC BY 4.0).
- [AYI-NEDJIMI/gdpr-en](https://huggingface.co/datasets/AYI-NEDJIMI/gdpr-en) (Apache-2.0) and [cycloevan/gdpr-sft-2277-combined](https://huggingface.co/datasets/cycloevan/gdpr-sft-2277-combined) (Apache-2.0).
- EUR-Lex. [Regulation (EU) 2016/679, official English text](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng).
- Hugging Face model cards for [Google T5 Efficient Tiny](https://huggingface.co/google/t5-efficient-tiny), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), and [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased).
