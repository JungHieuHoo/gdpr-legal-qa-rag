import json
from pathlib import Path
from utils import load_json_records, extract_field, QUESTION_KEYS, REFERENCE_KEYS, PREDICTION_KEYS

BASE_DIR = Path(__file__).resolve().parent

FILES_TO_CHECK = [
    BASE_DIR / "data" / "raw" / "gdpr_full.pdf",
    BASE_DIR / "data" / "processed" / "test.json",
    BASE_DIR / "runs" / "baseline_v1" / "M1_predictions.json",
    BASE_DIR / "runs" / "baseline_v1" / "M2_predictions.json",
    BASE_DIR / "runs" / "baseline_v1" / "M2_training.json",
    BASE_DIR / "runs" / "baseline_v1" / "M2_best_checkpoint",
]


def main():
    print("=" * 65)
    print("KIỂM TRA TỔNG QUAN CÁC FILE ĐẦU VÀO TẠI:", BASE_DIR)
    print("=" * 65)

    for path in FILES_TO_CHECK:
        rel = path.relative_to(BASE_DIR)
        if not path.exists():
            print(f"[THIẾU] {rel}")
            continue

        if path.is_dir():
            subfiles = [f.name for f in path.iterdir()]
            print(f"[OK - THƯ MỤC] {rel} ({len(subfiles)} files: {subfiles[:5]}...)")
            continue

        size_kb = path.stat().st_size / 1024
        print(f"[OK - FILE] {rel} ({size_kb:.1f} KB)")

        if path.suffix.lower() in {".json", ".jsonl"}:
            try:
                if path.name == "M2_training.json":
                    data = json.loads(path.read_text(encoding="utf-8"))
                    print("   Keys:", list(data.keys()) if isinstance(data, dict) else type(data))
                    print("   Preview:", json.dumps(data, indent=2, ensure_ascii=False)[:400])
                else:
                    records = load_json_records(path)
                    print(f"   Số lượng mẫu: {len(records)}")
                    if records:
                        sample = records[0]
                        print("   Keys mẫu 0:", list(sample.keys()) if isinstance(sample, dict) else type(sample))
                        if path.name == "test.json":
                            print("   -> Auto-detect Question:", extract_field(sample, QUESTION_KEYS)[:120])
                            print("   -> Auto-detect Ref Ans :", extract_field(sample, REFERENCE_KEYS)[:120])
                        else:
                            print("   -> Auto-detect Pred    :", extract_field(sample, PREDICTION_KEYS)[:120])
            except Exception as e:
                print(f"   [Lỗi đọc JSON]: {e}")
        print("-" * 65)


if __name__ == "__main__":
    main()
