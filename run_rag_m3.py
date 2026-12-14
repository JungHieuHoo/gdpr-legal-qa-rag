import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

from utils import (
    load_json_records,
    extract_field,
    get_record_id,
    QUESTION_KEYS,
    REFERENCE_KEYS,
)

try:
    from rank_bm25 import BM25Okapi

    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False


BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "index"
RUN_DIR = BASE_DIR / "runs" / "baseline_v1"

CHUNKS_PATH = INDEX_DIR / "gdpr_chunks.json"
FAISS_PATH = INDEX_DIR / "gdpr_faiss.index"
META_PATH = INDEX_DIR / "index_meta.json"

TEST_PATH = BASE_DIR / "data" / "processed" / "test.json"
M2_CHECKPOINT_DEFAULT = RUN_DIR / "M2_best_checkpoint"

M3_OUT_PATH = RUN_DIR / "M3_predictions.json"
CITATION_SHEET_PATH = RUN_DIR / "citation_evaluation_sheet.csv"


class LocalEmbedder:
    """Tạo vector embedding bằng transformers + torch thuần (không phụ thuộc sklearn)."""

    def __init__(self, model_name: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _mean_pooling(model_output, attention_mask):
        token_embeddings = model_output[0]
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

    def encode(
        self,
        texts,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ):
        if isinstance(texts, str):
            texts = [texts]
        all_embs = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                output = self.model(**encoded)
            emb = self._mean_pooling(output, encoded["attention_mask"])
            if normalize_embeddings:
                emb = F.normalize(emb, p=2, dim=1)
            all_embs.append(emb.cpu().numpy())
            if show_progress_bar and ((i // batch_size) % 5 == 0 or i + batch_size >= total):
                print(f"   Đã mã hóa {min(i + batch_size, total)}/{total} đoạn...")
        return np.vstack(all_embs).astype("float32")


def tokenize_bm25(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class GDPRRetriever:
    """Bộ truy xuất hỗ trợ Dense (FAISS) hoặc Hybrid (Dense + BM25 RRF)."""

    def __init__(self, mode: str = "hybrid"):
        if not FAISS_PATH.exists() or not CHUNKS_PATH.exists():
            raise FileNotFoundError(
                "Chưa tìm thấy FAISS Index. Vui lòng chạy 'python build_index.py' trước."
            )

        self.chunks: List[Dict] = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        self.meta: Dict = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.embed_model = LocalEmbedder(self.meta["embedding_model"])
        # Đọc file nhị phân qua Python để tránh lỗi đường dẫn Unicode trên Windows
        self.faiss_index = faiss.deserialize_index(
            np.frombuffer(FAISS_PATH.read_bytes(), dtype=np.uint8).copy()
        )

        self.mode = mode if (mode == "hybrid" and HAS_BM25) else "dense"
        if self.mode == "hybrid":
            tokenized_corpus = [tokenize_bm25(c["text"]) for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        pool_k = min(len(self.chunks), max(top_k * 4, 15))
        q_emb = self.embed_model.encode([query], normalize_embeddings=True).astype("float32")
        dense_scores, dense_indices = self.faiss_index.search(q_emb, k=pool_k)

        if self.mode == "dense":
            results = []
            for rank, (score, idx) in enumerate(
                zip(dense_scores[0][:top_k], dense_indices[0][:top_k]), 1
            ):
                chunk = self.chunks[int(idx)]
                results.append(
                    {
                        "rank": rank,
                        "score": round(float(score), 4),
                        "chunk_id": chunk["chunk_id"],
                        "citation": chunk["citation"],
                        "type": chunk["type"],
                        "number": chunk["number"],
                        "paragraph": chunk.get("paragraph"),
                        "title": chunk["title"],
                        "text": chunk["text"],
                    }
                )
            return results

        # Hybrid: Reciprocal Rank Fusion (RRF) giữa FAISS và BM25
        rrf_k = 60
        rrf_scores: Dict[int, float] = {}
        dense_map: Dict[int, float] = {}

        for rank, (score, idx) in enumerate(zip(dense_scores[0], dense_indices[0]), 1):
            i = int(idx)
            dense_map[i] = float(score)
            rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (rrf_k + rank)

        bm25_scores = self.bm25.get_scores(tokenize_bm25(query))
        bm25_top = np.argsort(bm25_scores)[::-1][:pool_k]
        for rank, idx in enumerate(bm25_top, 1):
            i = int(idx)
            rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (rrf_k + rank)

        ranked_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for rank, (idx, rrf_score) in enumerate(ranked_indices, 1):
            chunk = self.chunks[idx]
            results.append(
                {
                    "rank": rank,
                    "score": round(float(rrf_score), 5),
                    "dense_score": round(dense_map.get(idx, 0.0), 4),
                    "chunk_id": chunk["chunk_id"],
                    "citation": chunk["citation"],
                    "type": chunk["type"],
                    "number": chunk["number"],
                    "paragraph": chunk.get("paragraph"),
                    "title": chunk["title"],
                    "text": chunk["text"],
                }
            )
        return results


def build_rag_prompt(question: str, passages: List[Dict], max_passage_words: int = 100) -> str:
    """Place the question first (matching M2's training prefix) so truncation never drops the question."""
    context_blocks = []
    for p in passages:
        words = p["text"].split()
        snippet = " ".join(words[:max_passage_words])
        context_blocks.append(f"[{p['citation']}] {snippet}")
    context_str = "\n".join(context_blocks)
    return f"answer briefly: {question}\ncontext:\n{context_str}"


def deduplicate_citations(passages: List[Dict]) -> List[str]:
    seen = set()
    citations = []
    for p in passages:
        c = p["citation"]
        if c not in seen:
            seen.add(c)
            citations.append(c)
    return citations


def main():
    parser = argparse.ArgumentParser(description="Chạy hệ thống M3 (RAG + Legal Citations)")
    parser.add_argument("--top_k", type=int, default=3, help="Số đoạn luật truy xuất (mặc định: 3)")
    parser.add_argument(
        "--retriever",
        type=str,
        default="hybrid",
        choices=["hybrid", "dense"],
        help="Chế độ tìm kiếm: hybrid (FAISS+BM25) hoặc dense (FAISS)",
    )
    parser.add_argument(
        "--run_dir",
        type=Path,
        default=RUN_DIR,
        help="Thư mục chứa checkpoint M2 và lưu kết quả M3 (mặc định: runs/baseline_v1)",
    )
    parser.add_argument(
        "--test_path",
        type=Path,
        default=TEST_PATH,
        help="Đường dẫn tập test JSON (mặc định: data/processed/test.json)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Đường dẫn M2_best_checkpoint (mặc định: <run_dir>/M2_best_checkpoint)",
    )
    parser.add_argument("--max_passage_words", type=int, default=100, help="Số từ tối đa mỗi đoạn truy xuất")
    parser.add_argument("--max_input_length", type=int, default=512, help="Độ dài token đầu vào tối đa")
    parser.add_argument("--max_new_tokens", type=int, default=160, help="Độ dài câu trả lời tối đa")
    parser.add_argument("--num_beams", type=int, default=2, help="Beam search size")
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else (BASE_DIR / args.run_dir)
    test_path = args.test_path if args.test_path.is_absolute() else (BASE_DIR / args.test_path)
    model_path = args.model_path or str(run_dir / "M2_best_checkpoint")
    m3_out_path = run_dir / "M3_predictions.json"
    citation_sheet_path = run_dir / "citation_evaluation_sheet.csv"

    print(f"1. Đang tải tập Test từ: {test_path}")
    test_records = load_json_records(test_path)
    print(f" -> Tổng số câu hỏi Test: {len(test_records)}")

    print(f"2. Đang khởi tạo Retriever (mode={args.retriever}, top_k={args.top_k})...")
    retriever = GDPRRetriever(mode=args.retriever)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"3. Đang nạp mô hình M2 từ: {model_path} (device={device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    model.eval()

    m3_results = []
    citation_rows = []
    question_truncated_count = 0

    print("4. Đang chạy suy luận M3 (RAG + Legal Citations)...")
    for idx, rec in enumerate(tqdm(test_records, desc="M3 RAG Inference")):
        qid = get_record_id(rec, idx)
        question = extract_field(rec, QUESTION_KEYS)
        reference = extract_field(rec, REFERENCE_KEYS)

        passages = retriever.retrieve(question, top_k=args.top_k)
        prompt = build_rag_prompt(question, passages, max_passage_words=args.max_passage_words)
        q_prefix_len = len(tokenizer.encode(f"answer briefly: {question}", add_special_tokens=False))
        if q_prefix_len >= args.max_input_length:
            question_truncated_count += 1
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_length,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        pred_answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        citations = deduplicate_citations(passages)
        primary_citation = citations[0] if citations else "N/A"
        citation_suffix = "; ".join(citations)
        answer_with_citations = (
            f"{pred_answer} (Source: {citation_suffix})" if citation_suffix else pred_answer
        )

        m3_results.append(
            {
                "id": qid,
                "question": question,
                "reference_answer": reference,
                "prediction": pred_answer,
                "answer_with_citations": answer_with_citations,
                "primary_citation": primary_citation,
                "citations": citations,
                "retrieved_passages": passages,
            }
        )

        citation_rows.append(
            {
                "id": qid,
                "question": question,
                "reference_answer": reference,
                "m3_prediction": pred_answer,
                "primary_citation": primary_citation,
                "all_citations": " | ".join(citations),
                "top1_passage_preview": passages[0]["text"][:260] if passages else "",
                "identifies_correct_provision": "",
                "supports_answer": "",
                "notes": "",
            }
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    m3_out_path.write_text(json.dumps(m3_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> Đã lưu kết quả M3 tại: {m3_out_path}")
    print(f"-> Số câu hỏi bị cắt cụt (question truncation): {question_truncated_count}/{len(test_records)}")

    fieldnames = list(citation_rows[0].keys()) if citation_rows else []
    with open(citation_sheet_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(citation_rows)
    print(f"-> Đã tạo bảng chấm điểm trích dẫn tại: {citation_sheet_path}")

    print("\n=== XEM NHANH 2 KẾT QUẢ ĐẦU TIÊN CỦA M3 ===")
    for item in m3_results[:2]:
        print(f"ID {item['id']} | Q: {item['question']}")
        print(f"  Ref : {item['reference_answer'][:160]}")
        print(f"  M3  : {item['answer_with_citations'][:200]}")
        print("-" * 60)


if __name__ == "__main__":
    main()