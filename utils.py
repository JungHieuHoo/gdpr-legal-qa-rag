import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


QUESTION_KEYS = ["question", "query", "input", "prompt", "Question", "text"]
REFERENCE_KEYS = [
    "reference_answer",
    "answer",
    "target",
    "ground_truth",
    "gold_answer",
    "reference",
    "Answer",
    "output",
]
PREDICTION_KEYS = [
    "prediction",
    "predicted_answer",
    "generated_answer",
    "pred",
    "model_answer",
    "output",
    "answer",
]
ID_KEYS = ["id", "qid", "question_id", "idx", "sample_id"]


def load_json_records(path: Path) -> List[Dict[str, Any]]:
    """Đọc file JSON/JSONL và chuẩn hóa về dạng list[dict]."""
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    text = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ["data", "items", "predictions", "records", "results", "examples", "test"]:
            if k in data and isinstance(data[k], list):
                return data[k]
        records = []
        for k, v in data.items():
            if isinstance(v, dict):
                item = dict(v)
                item.setdefault("id", k)
                records.append(item)
            else:
                records.append({"id": k, "prediction": str(v)})
        return records
    raise ValueError(f"Định dạng JSON không hỗ trợ trong file: {path}")


def extract_field(record: Dict[str, Any], candidate_keys: List[str], default: str = "") -> str:
    """Tự động tìm giá trị theo danh sách tên key phổ biến."""
    if not isinstance(record, dict):
        return str(record)
    for key in candidate_keys:
        if key in record and record[key] is not None:
            val = record[key]
            if isinstance(val, list):
                return " ".join(str(x) for x in val).strip()
            return str(val).strip()
    return default


def get_record_id(record: Dict[str, Any], fallback_idx: int) -> str:
    for key in ID_KEYS:
        if key in record and record[key] is not None:
            return str(record[key])
    return str(fallback_idx)


def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản theo chuẩn SQuAD để tính EM và Token-level F1."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = " ".join(text.split())
    return text


def compute_exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def compute_token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def align_predictions(
    test_records: List[Dict[str, Any]], pred_records: List[Dict[str, Any]]
) -> List[str]:
    """Khớp dự đoán với tập test theo ID (ưu tiên) hoặc theo thứ tự index."""
    pred_by_id: Dict[str, str] = {}
    has_explicit_id = False
    for idx, rec in enumerate(pred_records):
        if any(k in rec for k in ID_KEYS):
            has_explicit_id = True
        rid = get_record_id(rec, idx)
        pred_by_id[rid] = extract_field(rec, PREDICTION_KEYS, default="")

    if has_explicit_id:
        matched = 0
        aligned = []
        for idx, trec in enumerate(test_records):
            tid = get_record_id(trec, idx)
            if tid in pred_by_id:
                matched += 1
                aligned.append(pred_by_id[tid])
            else:
                aligned.append("")
        if matched > 0:
            return aligned

    if len(pred_records) != len(test_records):
        print(
            f"[Cảnh báo] Số mẫu prediction ({len(pred_records)}) khác tập test ({len(test_records)}). "
            "Đang khớp theo thứ tự tối thiểu."
        )
    aligned = []
    for idx in range(len(test_records)):
        if idx < len(pred_records):
            aligned.append(extract_field(pred_records[idx], PREDICTION_KEYS, default=""))
        else:
            aligned.append("")
    return aligned
