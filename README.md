# Hỏi đáp GDPR bằng Transformer

Phần Member A xây dữ liệu hỏi đáp tiếng Anh về GDPR và so sánh hai Transformer encoder–decoder. Member B có thể lấy `val.json` và `test.json` để nối hệ thống và dùng cùng ID khi chấm M1, M2 và M3. Xem `KE_HOACH.md` để theo dõi tiến độ và đầu ra.

## Nguồn và phạm vi

- Dữ liệu QA lấy từ [ClaimRAG-LAW](https://huggingface.co/datasets/SNTSVV/ClaimRAG-LAW) của Souvick Das, Sallam Abualhaija và Domenico Bianculli, giấy phép CC BY 4.0. [Bài báo v4](https://arxiv.org/html/2605.21071v4) mô tả cách tạo QA bằng LLM và chuyên gia rà soát. Mã tải đúng revision của file GDPR và ghi SHA-256 trong audit.
- Khu vực pháp lý là Liên minh châu Âu. Kho truy xuất của B dùng [bản tiếng Anh của Regulation (EU) 2016/679 trên EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng).
- Kiến trúc và tokenizer lấy từ [Google T5 Efficient Tiny](https://huggingface.co/google/t5-efficient-tiny). M1 tạo model từ config với trọng số ngẫu nhiên. M2 nạp trọng số pretrained ở revision `3441d7e`. Cả hai dùng cùng tập train, tokenizer, cấu hình, batch size, learning rate và số epoch trong lần so sánh đầu.

## Dữ liệu đã chuẩn bị

File công khai có 149 dòng, trong đó 113 `Correct` và 36 `Partially Correct`. Sau lọc còn 82 mẫu, chia 66 train, 8 validation và 8 test. Pipeline giữ đáp án nguồn của mẫu được chọn và chuẩn hóa khoảng trắng. Các lời giải còn lại dài từ 2 đến 120 từ. Mốc 120 từ giữ được các đáp án nhiều ý cần thiết và cần được ghi rõ trong báo cáo. Bảng `preprocessing_audit.json` ghi lý do loại từng mẫu, nhóm câu gần trùng, split và seed 42.

Quy tắc giữ mẫu gồm nhãn `Correct`, câu hỏi có thể hiểu độc lập và đáp án tối đa 120 từ. Việc chia tập dùng so khớp ID, câu hỏi gần trùng và đáp án y hệt sau chuẩn hóa, cùng các nhóm diễn đạt lại được rà thủ công. Các thành viên trong một nhóm nằm cùng split. Bộ dữ liệu nhỏ và các câu có thể vẫn trùng về ý ngoài phạm vi đã rà, nên kết quả chỉ phản ánh thí nghiệm này. Cả 8 câu test nằm trong nhãn `General Legal Research` của nguồn, nên kết quả test chỉ mô tả nhóm câu này.

Hai ví dụ được diễn đạt gọn từ `train.json` minh họa dạng hỏi điều khoản.

| ID | Question | Answer |
| --- | --- | --- |
| `gdpr-022` | Which GDPR article covers approved codes of conduct? | Article 40. |
| `gdpr-031` | Which GDPR article covers records of processing activities? | Article 30. |

## Chạy trên Windows

Mở PowerShell trong thư mục chứa `train.py`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe train.py --output runs/smoke --epochs 1 --limit-train 8 --limit-val 4 --skip-test
.\.venv\Scripts\python.exe train.py --output runs/baseline_v1 --epochs 12 --batch-size 4
```

Mỗi lần chạy cần một thư mục output mới. Chế độ mặc định chọn CUDA khi PyTorch phát hiện GPU và dùng CPU khi không có CUDA. Hai checkpoint được chọn theo validation loss thấp nhất. Log gồm cross-entropy trung bình mỗi token, bỏ token padding, cùng cấu hình huấn luyện và thời gian chạy.

## Bàn giao cho Member B

- Dùng `data/processed/val.json` để điều chỉnh `top_k` và độ dài đoạn. Dùng `data/processed/test.json` cho lần chấm chung. Các trường là `id`, `question`, `answer`.
- Load thư mục `M2_best_checkpoint` bằng `AutoTokenizer` và `AutoModelForSeq2SeqLM`. `qa_generation.json` mô tả prompt và cấu hình giải mã. Đưa câu hỏi lên đầu prompt rồi ghép những đoạn B tự truy xuất.
- Dùng `M1_predictions.json` và `M2_predictions.json` để đối chiếu theo `id`. Đáp án tham chiếu trong test dùng cho chấm điểm. Lập index từ EUR-Lex và giữ test QA ngoài index. Trường `relevant_chunk` trong bộ dữ liệu gốc có thể dùng để đối chiếu trong bước phân tích lỗi sau khi chạy M3.
