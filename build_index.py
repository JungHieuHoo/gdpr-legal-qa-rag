import json
import re
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from pypdf import PdfReader
from transformers import AutoModel, AutoTokenizer

from utils import load_json_records, extract_field, QUESTION_KEYS, REFERENCE_KEYS

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "raw" / "gdpr_full.pdf"
HTML_PATH = BASE_DIR / "data" / "raw" / "gdpr_full.html"
TEST_PATH = BASE_DIR / "data" / "processed" / "test.json"

INDEX_DIR = BASE_DIR / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS_OUT = INDEX_DIR / "gdpr_chunks.json"
FAISS_OUT = INDEX_DIR / "gdpr_faiss.index"
META_OUT = INDEX_DIR / "index_meta.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DOC_NAME = "Regulation (EU) 2016/679 (GDPR)"
MAX_WORDS_PER_CHUNK = 250
OVERLAP_WORDS = 40


# ==========================================
# 1B. BỘ TẠO EMBEDDING THUẦN TRANSFORMERS + TORCH
# (Không phụ thuộc sentence-transformers / sklearn)
# ==========================================
class LocalEmbedder:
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


# ==========================================
# 2. ĐỌC & LÀM SẠCH VĂN BẢN GDPR TỪ EUR-LEX
# ==========================================
def extract_and_clean_text() -> str:
    if PDF_PATH.exists():
        print(f"-> Đang đọc file PDF: {PDF_PATH.name}")
        reader = PdfReader(str(PDF_PATH))
        pages_text = []
        for page in reader.pages:
            text = page.extract_text() or ""
            # Xóa header/footer đặc trưng của Official Journal (EUR-Lex)
            text = re.sub(
                r"4\.5\.2016\s+EN\s+Official Journal of the European Union\s+L\s*119/\d+",
                "",
                text,
            )
            text = re.sub(
                r"L\s*119/\d+\s+EN\s+Official Journal of the European Union\s+4\.5\.2016",
                "",
                text,
            )
            pages_text.append(text)
        full_text = "\n".join(pages_text)
    elif HTML_PATH.exists():
        print(f"-> Đang đọc file HTML: {HTML_PATH.name}")
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(HTML_PATH.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        full_text = soup.get_text("\n")
    else:
        raise FileNotFoundError(
            f"Không tìm thấy văn bản luật GDPR tại {PDF_PATH} hoặc {HTML_PATH}.\n"
            "Vui lòng đặt file gdpr_full.pdf vào thư mục data/raw/."
        )

    full_text = re.sub(r"\r\n?", "\n", full_text)
    full_text = re.sub(r"[ \t]+", " ", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    return full_text


# ==========================================
# 3. CHIA CHUNK THEO RECITALS & ARTICLES
# ==========================================
def split_long_text(text: str, max_words: int = MAX_WORDS_PER_CHUNK) -> List[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]
    chunks = []
    step = max(1, max_words - OVERLAP_WORDS)
    for i in range(0, len(words), step):
        sub = " ".join(words[i : i + max_words]).strip()
        if sub:
            chunks.append(sub)
        if i + max_words >= len(words):
            break
    return chunks


def parse_gdpr_chunks(full_text: str) -> List[Dict]:
    chunks: List[Dict] = []
    chunk_id = 0

    split_marker = "HAVE ADOPTED THIS REGULATION:"
    if split_marker in full_text:
        preamble_text, body_text = full_text.split(split_marker, 1)
    else:
        preamble_text, body_text = "", full_text

    # --- A. Tách Recitals (1) đến (173) ---
    if preamble_text:
        whereas_idx = preamble_text.find("Whereas:")
        if whereas_idx != -1:
            preamble_text = preamble_text[whereas_idx + len("Whereas:") :]

        recital_pattern = re.compile(
            r"(?:^|\n)\((\d{1,3})\)\s+(.*?)(?=(?:\n\(\d{1,3}\)\s+)|\Z)",
            re.DOTALL,
        )
        for match in recital_pattern.finditer(preamble_text):
            rec_num = int(match.group(1))
            if rec_num > 173:
                continue
            rec_text = re.sub(r"\s+", " ", match.group(2)).strip()
            if len(rec_text.split()) < 10:
                continue
            for part_idx, sub_text in enumerate(split_long_text(rec_text)):
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_name": DOC_NAME,
                        "type": "recital",
                        "number": rec_num,
                        "paragraph": None,
                        "title": f"Recital {rec_num}",
                        "citation": f"{DOC_NAME}, Recital {rec_num}",
                        "part": part_idx + 1,
                        "text": f"Recital {rec_num}: {sub_text}",
                    }
                )
                chunk_id += 1

    # --- B. Tách Articles 1 đến 99 ---
    done_idx = body_text.find("Done at Brussels")
    if done_idx != -1:
        body_text = body_text[:done_idx]

    article_pattern = re.compile(
        r"(?:^|\n)Article\s+(\d{1,2})\s*\n(.*?)(?=(?:\nArticle\s+\d{1,2}\s*\n)|\Z)",
        re.DOTALL,
    )
    for match in article_pattern.finditer(body_text):
        art_num = int(match.group(1))
        art_raw = match.group(2).strip()
        lines = [ln.strip() for ln in art_raw.split("\n") if ln.strip()]
        if not lines:
            continue

        art_title = lines[0]
        art_content = "\n".join(lines[1:]).strip()
        art_content = re.sub(r"\nCHAPTER\s+[IVXLC]+.*$", "", art_content, flags=re.DOTALL).strip()
        art_content = re.sub(r"\nSection\s+\d+.*$", "", art_content, flags=re.DOTALL).strip()

        para_pattern = re.compile(
            r"(?:^|\n)(\d{1,2})\.\s+(.*?)(?=(?:\n\d{1,2}\.\s+)|\Z)",
            re.DOTALL,
        )
        para_matches = list(para_pattern.finditer(art_content))

        if para_matches:
            for pm in para_matches:
                p_num = int(pm.group(1))
                p_text = re.sub(r"\s+", " ", pm.group(2)).strip()
                if len(p_text.split()) < 5:
                    continue
                for part_idx, sub_text in enumerate(split_long_text(p_text)):
                    chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "doc_name": DOC_NAME,
                            "type": "article",
                            "number": art_num,
                            "paragraph": p_num,
                            "title": art_title,
                            "citation": f"{DOC_NAME}, Article {art_num}({p_num})",
                            "part": part_idx + 1,
                            "text": f"Article {art_num} ({art_title}) - Paragraph {p_num}: {sub_text}",
                        }
                    )
                    chunk_id += 1
        else:
            clean_body = re.sub(r"\s+", " ", art_content).strip()
            if not clean_body:
                clean_body = art_title
            for part_idx, sub_text in enumerate(split_long_text(clean_body)):
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_name": DOC_NAME,
                        "type": "article",
                        "number": art_num,
                        "paragraph": None,
                        "title": art_title,
                        "citation": f"{DOC_NAME}, Article {art_num}",
                        "part": part_idx + 1,
                        "text": f"Article {art_num} ({art_title}): {sub_text}",
                    }
                )
                chunk_id += 1

    return chunks


# ==========================================
# 4. KIỂM TRA CHỐNG RÒ RỈ TẬP TEST
# ==========================================
def check_test_leakage(chunks: List[Dict], test_path: Path) -> Dict:
    report = {
        "test_file_found": test_path.exists(),
        "test_samples": 0,
        "leaked_questions": 0,
        "leaked_reference_answers": 0,
        "status": "SKIPPED",
    }
    if not test_path.exists():
        print("[Cảnh báo] Chưa có data/processed/test.json để kiểm tra rò rỉ.")
        return report

    test_data = load_json_records(test_path)
    corpus_blob = "\n".join(c["text"].lower() for c in chunks)

    leaked_q = 0
    leaked_a = 0
    for item in test_data:
        q = extract_field(item, QUESTION_KEYS).lower()
        a = extract_field(item, REFERENCE_KEYS).lower()
        if q and len(q) > 20 and q in corpus_blob:
            leaked_q += 1
        if a and len(a) > 30 and a in corpus_blob:
            leaked_a += 1

    report.update(
        {
            "test_samples": len(test_data),
            "leaked_questions": leaked_q,
            "leaked_reference_answers": leaked_a,
            "status": "CLEAN" if (leaked_q == 0 and leaked_a == 0) else "CHECK_WARNING",
        }
    )
    print(
        f"[Data Leakage Check] Test questions trùng trong Index: {leaked_q}/{len(test_data)} | "
        f"Reference answers trùng: {leaked_a}/{len(test_data)} -> {report['status']}"
    )
    return report


# ==========================================
# 5. TẠO EMBEDDING & LƯU FAISS INDEX
# ==========================================
def main():
    print("1. Đang đọc và làm sạch văn bản luật GDPR...")
    full_text = extract_and_clean_text()

    print("2. Đang chia đoạn (Chunking) theo Recitals & Articles...")
    chunks = parse_gdpr_chunks(full_text)
    rec_count = sum(1 for c in chunks if c["type"] == "recital")
    art_count = sum(1 for c in chunks if c["type"] == "article")
    print(f" -> Tổng số chunks: {len(chunks)} (Recitals: {rec_count}, Articles: {art_count})")

    if len(chunks) == 0:
        raise RuntimeError("Không tách được chunk nào từ file GDPR. Kiểm tra lại định dạng PDF.")

    leakage_report = check_test_leakage(chunks, TEST_PATH)

    print(f"3. Đang tạo vector embedding với {EMBEDDING_MODEL_NAME}...")
    model = LocalEmbedder(EMBEDDING_MODEL_NAME)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    FAISS_OUT.write_bytes(faiss.serialize_index(index).tobytes())
    CHUNKS_OUT.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    META_OUT.write_text(
        json.dumps(
            {
                "doc_name": DOC_NAME,
                "source_file": PDF_PATH.name if PDF_PATH.exists() else HTML_PATH.name,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "max_words_per_chunk": MAX_WORDS_PER_CHUNK,
                "overlap_words": OVERLAP_WORDS,
                "num_chunks": len(chunks),
                "recital_chunks": rec_count,
                "article_chunks": art_count,
                "embedding_dim": dim,
                "similarity": "cosine (IndexFlatIP + L2 normalized)",
                "leakage_check": leakage_report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"4. Đã lưu thành công Index tại: {INDEX_DIR}")

    sample_q = "How long does a controller have to respond to a data subject access request?"
    q_emb = model.encode([sample_q], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, k=3)
    print(f"\n=== TEST TRUY XUẤT NHANH: '{sample_q}' ===")
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        c = chunks[idx]
        print(f"Top {rank} (score={score:.4f}) | {c['citation']}")
        print(f"   {c['text'][:180]}...")


if __name__ == "__main__":
    main()