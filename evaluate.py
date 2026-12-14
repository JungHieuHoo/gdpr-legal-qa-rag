import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from rouge_score import rouge_scorer

from utils import (
    load_json_records,
    extract_field,
    get_record_id,
    align_predictions,
    compute_exact_match,
    compute_token_f1,
    QUESTION_KEYS,
    REFERENCE_KEYS,
)

BASE_DIR = Path(__file__).resolve().parent
TEST_PATH = BASE_DIR / "data" / "processed" / "test.json"
RUN_DIR = BASE_DIR / "runs" / "baseline_v1"

M1_PRED_PATH = RUN_DIR / "M1_predictions.json"
M2_PRED_PATH = RUN_DIR / "M2_predictions.json"
M3_PRED_PATH = RUN_DIR / "M3_predictions.json"

SUMMARY_OUT = RUN_DIR / "evaluation_summary.csv"
PER_SAMPLE_OUT = RUN_DIR / "per_sample_comparison.csv"
ERROR_CASES_OUT = RUN_DIR / "error_analysis_candidates.json"
CITATION_SHEET_PATH = RUN_DIR / "citation_evaluation_sheet.csv"
CITATION_SUMMARY_OUT = RUN_DIR / "citation_evaluation_summary.json"


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: List[Dict]):
    if not rows:
        return
    headers = list(rows[0].keys())
    widths = {
        h: max(len(str(h)), max(len(str(r.get(h, ""))) for r in rows))
        for h in headers
    }
    header_line = " | ".join(str(h).ljust(widths[h]) for h in headers)
    sep_line = "-+-".join("-" * widths[h] for h in headers)
    print(header_line)
    print(sep_line)
    for r in rows:
        print(" | ".join(str(r.get(h, "")).ljust(widths[h]) for h in headers))


def compute_metrics_for_system(
    predictions: List[str],
    references: List[str],
    use_bertscore: bool = True,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    em_list, f1_list = [], []
    r1_list, r2_list, rl_list = [], [], []

    for pred, ref in zip(predictions, references):
        em_list.append(compute_exact_match(pred, ref))
        f1_list.append(compute_token_f1(pred, ref))
        scores = scorer.score(ref, pred)
        r1_list.append(scores["rouge1"].fmeasure)
        r2_list.append(scores["rouge2"].fmeasure)
        rl_list.append(scores["rougeL"].fmeasure)

    summary = {
        "Exact_Match": round(float(np.mean(em_list)) * 100, 2),
        "Token_F1": round(float(np.mean(f1_list)) * 100, 2),
        "ROUGE_1": round(float(np.mean(r1_list)) * 100, 2),
        "ROUGE_2": round(float(np.mean(r2_list)) * 100, 2),
        "ROUGE_L": round(float(np.mean(rl_list)) * 100, 2),
    }
    per_sample = {
        "em": em_list,
        "f1": f1_list,
        "rougeL": rl_list,
    }

    if use_bertscore:
        try:
            from bert_score import score as bert_score_fn

            _, _, b_f1 = bert_score_fn(
                predictions,
                references,
                lang="en",
                model_type="distilbert-base-uncased",
                verbose=False,
            )
            b_f1_list = [float(x) for x in b_f1]
            summary["BERTScore_F1"] = round(float(np.mean(b_f1_list)) * 100, 2)
            per_sample["bertscore_f1"] = b_f1_list
        except Exception as e:
            print(f"[Cảnh báo] Không tính được BERTScore ({e}). Đã bỏ qua.")
            summary["BERTScore_F1"] = "N/A"

    return summary, per_sample


def evaluate_citations_sheet(citation_sheet_path: Path, citation_summary_out: Path):
    """Tổng hợp kết quả đánh giá trích dẫn (Mục 5) nếu người dùng đã điền 1/0 trong CSV."""
    if not citation_sheet_path.exists():
        return

    rows = []
    with open(citation_sheet_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    total = len(rows)
    has_citation = sum(
        1 for r in rows if r.get("primary_citation", "").strip() not in {"", "N/A"}
    )

    annotated_prov = [
        int(r["identifies_correct_provision"])
        for r in rows
        if str(r.get("identifies_correct_provision", "")).strip() in {"0", "1"}
    ]
    annotated_supp = [
        int(r["supports_answer"])
        for r in rows
        if str(r.get("supports_answer", "")).strip() in {"0", "1"}
    ]

    report = {
        "total_test_questions": total,
        "citation_coverage_pct": round((has_citation / total) * 100, 2) if total else 0.0,
        "annotated_samples": len(annotated_prov),
        "correct_provision_accuracy_pct": (
            round((sum(annotated_prov) / len(annotated_prov)) * 100, 2)
            if annotated_prov
            else None
        ),
        "provision_supports_answer_pct": (
            round((sum(annotated_supp) / len(annotated_supp)) * 100, 2)
            if annotated_supp
            else None
        ),
        "note": (
            "Hoàn tất đánh giá trích dẫn."
            if annotated_prov
            else "Mở file citation_evaluation_sheet.csv, điền 1 (Đúng) hoặc 0 (Sai) vào 2 cột cuối rồi chạy lại evaluate.py để tính % chính xác trích dẫn."
        ),
    }

    citation_summary_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== BÁO CÁO TRÍCH DẪN PHÁP LÝ (RIÊNG BIỆT) ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="Đánh giá so sánh M1, M2, M3 và lọc mẫu phân tích lỗi"
    )
    parser.add_argument(
        "--run_dir",
        type=Path,
        default=RUN_DIR,
        help="Thư mục chứa kết quả dự đoán M1/M2/M3 (mặc định: runs/baseline_v1)",
    )
    parser.add_argument(
        "--test_path",
        type=Path,
        default=TEST_PATH,
        help="Đường dẫn tập test JSON (mặc định: data/processed/test.json)",
    )
    parser.add_argument(
        "--skip_bertscore",
        action="store_true",
        help="Bỏ qua BERTScore nếu máy chạy CPU chậm hoặc bị chặn thư viện",
    )
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else (BASE_DIR / args.run_dir)
    test_path = args.test_path if args.test_path.is_absolute() else (BASE_DIR / args.test_path)

    m1_pred_path = run_dir / "M1_predictions.json"
    m2_pred_path = run_dir / "M2_predictions.json"
    m3_pred_path = run_dir / "M3_predictions.json"
    summary_out = run_dir / "evaluation_summary.csv"
    per_sample_out = run_dir / "per_sample_comparison.csv"
    error_cases_out = run_dir / "error_analysis_candidates.json"
    citation_sheet_path = run_dir / "citation_evaluation_sheet.csv"
    citation_summary_out = run_dir / "citation_evaluation_summary.json"

    test_records = load_json_records(test_path)
    ids = [get_record_id(r, i) for i, r in enumerate(test_records)]
    questions = [extract_field(r, QUESTION_KEYS) for r in test_records]
    references = [extract_field(r, REFERENCE_KEYS) for r in test_records]

    systems = {
        "M1_From_Scratch": m1_pred_path,
        "M2_FineTuned": m2_pred_path,
        "M3_RAG": m3_pred_path,
    }

    all_preds: Dict[str, List[str]] = {}
    all_per_sample: Dict[str, Dict[str, List[float]]] = {}
    summary_rows = []
    m3_raw_records = []

    for sys_name, path in systems.items():
        if not path.exists():
            print(f"[Cảnh báo] Không tìm thấy {path.name}, bỏ qua {sys_name}.")
            continue
        raw_recs = load_json_records(path)
        if sys_name == "M3_RAG":
            m3_raw_records = raw_recs
        preds = align_predictions(test_records, raw_recs)
        all_preds[sys_name] = preds

        print(f"Đang chấm điểm {sys_name} trên {len(references)} câu hỏi Test...")
        summary, per_sample = compute_metrics_for_system(
            preds, references, use_bertscore=not args.skip_bertscore
        )
        all_per_sample[sys_name] = per_sample
        row = {"System": sys_name, "Num_Test": len(references), **summary}
        summary_rows.append(row)

    # 1. Xuất bảng tổng hợp so sánh M1 - M2 - M3
    write_csv(summary_out, summary_rows)
    print("\n=== BẢNG SO SÁNH ĐỊNH LƯỢNG M1 - M2 - M3 (%) ===")
    print_table(summary_rows)
    print(f"-> Đã lưu bảng tổng hợp tại: {summary_out}")

    # 2. Xuất bảng so sánh chi tiết từng câu hỏi
    per_rows = []
    for i in range(len(test_records)):
        row = {
            "id": ids[i],
            "question": questions[i],
            "reference_answer": references[i],
        }
        for sys_name in all_preds:
            row[f"{sys_name}_pred"] = all_preds[sys_name][i]
            row[f"{sys_name}_F1"] = round(all_per_sample[sys_name]["f1"][i] * 100, 2)
            row[f"{sys_name}_ROUGEL"] = round(all_per_sample[sys_name]["rougeL"][i] * 100, 2)
        per_rows.append(row)

    write_csv(per_sample_out, per_rows)
    print(f"-> Đã lưu chi tiết từng câu tại: {per_sample_out}")

    # 3. Tự động lọc mẫu để viết Error Analysis (tối đa 4 câu cải thiện + 4 câu còn lỗi)
    if "M3_RAG" in all_preds:
        m3_f1 = all_per_sample["M3_RAG"]["f1"]
        m2_f1 = all_per_sample.get("M2_FineTuned", {}).get("f1", [0.0] * len(ids))
        m1_f1 = all_per_sample.get("M1_From_Scratch", {}).get("f1", [0.0] * len(ids))

        gain_indices = sorted(
            range(len(ids)),
            key=lambda i: (m3_f1[i] - m2_f1[i], m3_f1[i] - m1_f1[i]),
            reverse=True,
        )[:4]

        fail_indices = [
            i
            for i in sorted(range(len(ids)), key=lambda i: m3_f1[i])
            if i not in gain_indices
        ][:4]

        selected = []
        for tag, idx_list in [
            ("M3_IMPROVEMENT", gain_indices),
            ("M3_REMAINING_ERROR", fail_indices),
        ]:
            for i in idx_list:
                m3_extra = m3_raw_records[i] if i < len(m3_raw_records) else {}
                selected.append(
                    {
                        "category": tag,
                        "id": ids[i],
                        "question": questions[i],
                        "reference_answer": references[i],
                        "M1_prediction": all_preds.get("M1_From_Scratch", [""] * len(ids))[i],
                        "M1_F1": round(m1_f1[i] * 100, 2),
                        "M2_prediction": all_preds.get("M2_FineTuned", [""] * len(ids))[i],
                        "M2_F1": round(m2_f1[i] * 100, 2),
                        "M3_prediction": all_preds["M3_RAG"][i],
                        "M3_F1": round(m3_f1[i] * 100, 2),
                        "M3_citations": m3_extra.get("citations", []),
                        "M3_retrieved_passages": m3_extra.get("retrieved_passages", []),
                        "diagnosis_guide": "Kiểm tra M3_retrieved_passages để kết luận lỗi do: Retrieval / Generation / Both",
                    }
                )

        error_cases_out.write_text(
            json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"-> Đã lọc sẵn {len(selected)} câu mẫu phân tích lỗi tại: {error_cases_out}")

    # 4. Đánh giá bảng trích dẫn (Mục 5)
    evaluate_citations_sheet(citation_sheet_path, citation_summary_out)


if __name__ == "__main__":
    main()