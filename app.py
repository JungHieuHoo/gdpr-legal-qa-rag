"""Localhost Web App for GDPR Legal Question Answering (M1 vs M2 vs M3 Hybrid RAG)."""

import csv
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from run_rag_m3 import GDPRRetriever, build_rag_prompt, deduplicate_citations

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
RUN_DIR = BASE_DIR / "runs" / "expanded_v2"
DATA_DIR = BASE_DIR / "data" / "processed"
INDEX_META_PATH = BASE_DIR / "index" / "index_meta.json"

FEATURED_ERROR_IDS = {
    "cyc-0222": {"group": "M3 Improvement", "diagnosis": "Retrieval Correct • Generation Partial (+26.3 F1)"},
    "cyc-1117": {"group": "M3 Improvement", "diagnosis": "Retrieval Partial • Eliminated Repetition Loop (+22.9 F1)"},
    "gdpr-072": {"group": "M3 Improvement", "diagnosis": "Retrieval Correct • Health Data Art. 9(2) (+21.1 F1)"},
    "ayi-016": {"group": "Remaining Error", "diagnosis": "Retrieval Exact (Art. 5(2)) • Tiny Generator Hallucination"},
    "cyc-1795": {"group": "Remaining Error", "diagnosis": "Retrieval Exact (Art. 28(4)/(3)) • Generator Grounding Error"},
    "cyc-0248": {"group": "Remaining Error", "diagnosis": "Both Retrieval (missed Art. 33/56) & Generation Error"},
}

PRESET_QUESTIONS = [
    {
        "label": "Processor Instructions (Art. 28)",
        "question": "What are the requirements for processors to process data only on documented instructions from the controller under the GDPR?",
    },
    {
        "label": "Employee Health Data (Art. 9)",
        "question": "An employer uses employee medical records to build a predictive model for future staff absenteeism, claiming this is necessary for the legitimate business interest of workforce planning. Is this processing lawful on that basis alone?",
    },
    {
        "label": "Accountability Evidence (Art. 5)",
        "question": "What evidence of compliance is needed for accountability?",
    },
    {
        "label": "Erasure vs Rectification (Art. 16–18)",
        "question": "Distinguish the right to erasure (Article 17) from rectification (Article 16) and restriction of processing (Article 18) under GDPR.",
    },
    {
        "label": "Consent Withdrawal (Art. 7)",
        "question": "How to manage consent withdrawal?",
    },
    {
        "label": "Automated Decisions (Art. 22)",
        "question": "Distinguish between automated decision-making under Article 22 and general processing under Articles 6/9 in GDPR.",
    },
]

BASELINE_V1_METRICS = [
    {"System": "M1_From_Scratch", "Num_Test": 8, "Exact_Match": 0.0, "Token_F1": 13.63, "ROUGE_1": 19.52, "ROUGE_2": 2.94, "ROUGE_L": 12.02, "BERTScore_F1": None},
    {"System": "M2_FineTuned", "Num_Test": 8, "Exact_Match": 0.0, "Token_F1": 26.96, "ROUGE_1": 32.14, "ROUGE_2": 10.47, "ROUGE_L": 21.85, "BERTScore_F1": None},
    {"System": "M3_RAG", "Num_Test": 8, "Exact_Match": 0.0, "Token_F1": 25.66, "ROUGE_1": 30.89, "ROUGE_2": 10.16, "ROUGE_L": 18.96, "BERTScore_F1": None},
]


class AppState:
    device: str = "cpu"
    gpu_name: Optional[str] = None
    m1_tokenizer: Any = None
    m1_model: Any = None
    m2_tokenizer: Any = None
    m2_model: Any = None
    retriever: Optional[GDPRRetriever] = None
    test_samples_cache: List[Dict[str, Any]] = []


state = AppState()


def load_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_test_samples_cache() -> List[Dict[str, Any]]:
    per_sample = load_csv_rows(RUN_DIR / "per_sample_comparison.csv")
    test_raw = json.loads((DATA_DIR / "test.json").read_text(encoding="utf-8")) if (DATA_DIR / "test.json").exists() else []
    m3_raw = json.loads((RUN_DIR / "M3_predictions.json").read_text(encoding="utf-8")) if (RUN_DIR / "M3_predictions.json").exists() else []
    cit_rows = load_csv_rows(RUN_DIR / "citation_evaluation_sheet.csv")

    source_by_id = {r["id"]: r.get("source", "unknown") for r in test_raw}
    m3_by_id = {r["id"]: r for r in m3_raw}
    cit_by_id = {r["id"]: r for r in cit_rows}

    merged = []
    for row in per_sample:
        rid = row["id"]
        m3_info = m3_by_id.get(rid, {})
        cit_info = cit_by_id.get(rid, {})
        m1_f1 = float(row.get("M1_From_Scratch_F1", 0.0))
        m2_f1 = float(row.get("M2_FineTuned_F1", 0.0))
        m3_f1 = float(row.get("M3_RAG_F1", 0.0))
        featured = FEATURED_ERROR_IDS.get(rid)
        merged.append(
            {
                "id": rid,
                "source": source_by_id.get(rid, "unknown"),
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "m1_pred": row.get("M1_From_Scratch_pred", ""),
                "m2_pred": row.get("M2_FineTuned_pred", ""),
                "m3_pred": row.get("M3_RAG_pred", ""),
                "m1_f1": m1_f1,
                "m2_f1": m2_f1,
                "m3_f1": m3_f1,
                "m1_rougeL": float(row.get("M1_From_Scratch_ROUGEL", 0.0)),
                "m2_rougeL": float(row.get("M2_FineTuned_ROUGEL", 0.0)),
                "m3_rougeL": float(row.get("M3_RAG_ROUGEL", 0.0)),
                "delta_m3_m2": round(m3_f1 - m2_f1, 2),
                "primary_citation": m3_info.get("primary_citation", "N/A"),
                "citations": m3_info.get("citations", []),
                "retrieved_passages": m3_info.get("retrieved_passages", []),
                "manual_correct_provision": cit_info.get("identifies_correct_provision", ""),
                "manual_supports_answer": cit_info.get("supports_answer", ""),
                "manual_notes": cit_info.get("notes", ""),
                "featured_group": featured["group"] if featured else None,
                "featured_diagnosis": featured["diagnosis"] if featured else None,
            }
        )
    return merged


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.device = "cuda" if torch.cuda.is_available() else "cpu"
    state.gpu_name = torch.cuda.get_device_name(0) if state.device == "cuda" else "CPU"
    print(f"[App] Loading models on {state.device} ({state.gpu_name})...")

    m1_dir = RUN_DIR / "M1_best_checkpoint"
    m2_dir = RUN_DIR / "M2_best_checkpoint"

    state.m1_tokenizer = AutoTokenizer.from_pretrained(str(m1_dir))
    state.m1_model = AutoModelForSeq2SeqLM.from_pretrained(str(m1_dir)).to(state.device).eval()

    state.m2_tokenizer = AutoTokenizer.from_pretrained(str(m2_dir))
    state.m2_model = AutoModelForSeq2SeqLM.from_pretrained(str(m2_dir)).to(state.device).eval()

    state.retriever = GDPRRetriever(mode="hybrid")
    state.test_samples_cache = build_test_samples_cache()
    print(f"[App] Ready! Loaded M1, M2, Hybrid Retriever (621 chunks), and {len(state.test_samples_cache)} test samples.")
    yield


app = FastAPI(title="GDPR Legal QA — M1 / M2 / M3 Hybrid RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1500)
    retriever: Literal["hybrid", "dense"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=5)
    run_m1: bool = True
    run_m2: bool = True
    run_m3: bool = True


class SearchCorpusRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=800)
    retriever: Literal["hybrid", "dense"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=15)


def retrieve_with_mode(query: str, mode: str, top_k: int) -> List[Dict[str, Any]]:
    assert state.retriever is not None
    orig_mode = state.retriever.mode
    state.retriever.mode = mode if (mode == "hybrid" and state.retriever.bm25 is not None) else "dense"
    try:
        return state.retriever.retrieve(query, top_k=top_k)
    finally:
        state.retriever.mode = orig_mode


@app.get("/")
def serve_index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/loss-plot")
def serve_loss_plot():
    plot_path = RUN_DIR / "training_validation_loss.png"
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail="Loss plot not found")
    return FileResponse(str(plot_path), media_type="image/png")


@app.get("/api/overview")
def get_overview():
    eval_rows = load_csv_rows(RUN_DIR / "evaluation_summary.csv")
    eval_clean = []
    for r in eval_rows:
        eval_clean.append(
            {
                "System": r["System"],
                "Num_Test": int(r["Num_Test"]),
                "Exact_Match": float(r["Exact_Match"]),
                "Token_F1": float(r["Token_F1"]),
                "ROUGE_1": float(r["ROUGE_1"]),
                "ROUGE_2": float(r["ROUGE_2"]),
                "ROUGE_L": float(r["ROUGE_L"]),
                "BERTScore_F1": float(r["BERTScore_F1"]) if r.get("BERTScore_F1") not in (None, "", "N/A") else None,
            }
        )

    m1_train = json.loads((RUN_DIR / "M1_training.json").read_text(encoding="utf-8"))
    m2_train = json.loads((RUN_DIR / "M2_training.json").read_text(encoding="utf-8"))
    cit_summary = json.loads((RUN_DIR / "citation_evaluation_summary.json").read_text(encoding="utf-8"))
    index_meta = json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
    audit = json.loads((DATA_DIR / "preprocessing_audit.json").read_text(encoding="utf-8"))

    return {
        "device": state.device,
        "gpu_name": state.gpu_name,
        "dataset": {
            "total": audit["total_kept"],
            "splits": audit["split_counts"],
            "split_sources": audit["split_source_counts"],
            "groups": audit["group_count"],
            "multi_groups": audit["multi_sample_group_count"],
            "word_range": audit["answer_word_range"],
        },
        "index_meta": index_meta,
        "training": {"M1": m1_train, "M2": m2_train},
        "expanded_v2_metrics": eval_clean,
        "baseline_v1_metrics": BASELINE_V1_METRICS,
        "citation_summary": cit_summary,
        "presets": PRESET_QUESTIONS,
    }


@app.post("/api/ask")
def ask_question(req: AskRequest):
    q = " ".join(req.question.strip().split())
    result: Dict[str, Any] = {
        "question": q,
        "retriever_mode": req.retriever,
        "top_k": req.top_k,
        "device": state.gpu_name,
    }

    if req.run_m1:
        t0 = time.perf_counter()
        inp = state.m1_tokenizer(
            f"answer briefly: {q}",
            max_length=192,
            truncation=True,
            return_tensors="pt",
        ).to(state.device)
        with torch.inference_mode():
            out = state.m1_model.generate(**inp, max_new_tokens=160, num_beams=2, do_sample=False)
        pred = state.m1_tokenizer.decode(out[0], skip_special_tokens=True).strip()
        result["m1"] = {"answer": pred, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    if req.run_m2:
        t0 = time.perf_counter()
        inp = state.m2_tokenizer(
            f"answer briefly: {q}",
            max_length=192,
            truncation=True,
            return_tensors="pt",
        ).to(state.device)
        with torch.inference_mode():
            out = state.m2_model.generate(**inp, max_new_tokens=160, num_beams=2, do_sample=False)
        pred = state.m2_tokenizer.decode(out[0], skip_special_tokens=True).strip()
        result["m2"] = {"answer": pred, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    if req.run_m3:
        t0 = time.perf_counter()
        passages = retrieve_with_mode(q, req.retriever, req.top_k)
        prompt = build_rag_prompt(q, passages, max_passage_words=100)
        q_tokens = len(state.m2_tokenizer.encode(f"answer briefly: {q}", add_special_tokens=False))
        prompt_tokens = len(state.m2_tokenizer.encode(prompt, add_special_tokens=False))
        inp = state.m2_tokenizer(
            prompt,
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(state.device)
        with torch.inference_mode():
            out = state.m2_model.generate(
                **inp,
                max_new_tokens=160,
                num_beams=2,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        pred = state.m2_tokenizer.decode(out[0], skip_special_tokens=True).strip()
        citations = deduplicate_citations(passages)
        result["m3"] = {
            "answer": pred,
            "primary_citation": citations[0] if citations else "N/A",
            "citations": citations,
            "passages": passages,
            "question_truncated": q_tokens >= 512,
            "input_tokens_used": min(prompt_tokens, 512),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    return result


@app.get("/api/test-samples")
def get_test_samples():
    return {"total": len(state.test_samples_cache), "samples": state.test_samples_cache}


@app.post("/api/search-corpus")
def search_corpus(req: SearchCorpusRequest):
    t0 = time.perf_counter()
    passages = retrieve_with_mode(req.query.strip(), req.retriever, req.top_k)
    return {
        "query": req.query.strip(),
        "retriever_mode": req.retriever,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "results": passages,
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
