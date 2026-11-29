# Kế hoạch Member A cho NLP Final

Mục tiêu là xây dựng dữ liệu hỏi đáp về GDPR của EU và huấn luyện hai Transformer encoder–decoder sinh câu trả lời ngắn bằng tiếng Anh. M1 khởi tạo trọng số ngẫu nhiên. M2 bắt đầu từ checkpoint pretrained. Hai mô hình dùng cùng kiến trúc, tokenizer và tập huấn luyện để so sánh ảnh hưởng của pretraining. Member B có thể xây retriever từ văn bản tiếng Anh trên EUR-Lex song song.

## Thứ tự thực hiện

| Giai đoạn | Công việc | Đầu ra |
| --- | --- | --- |
| 1 | Xác minh nguồn, phiên bản, giấy phép, schema và các nhãn của ClaimRAG-LAW GDPR | Số mẫu thực tế và quy tắc chọn mẫu |
| 2 | Lọc đáp án, rà câu hỏi thiếu ngữ cảnh, kiểm tra câu gần trùng và chia tập theo nhóm | `train.json`, `val.json`, `test.json`, thống kê và ví dụ đại diện |
| 3 | Chốt Transformer nhỏ và kiểm tra tokenizer, khởi tạo, vòng train và suy luận | Mã chạy được cho M1 và M2, cấu hình có thể tái lập |
| 4 | Huấn luyện, chọn checkpoint theo validation loss, ghi loss mỗi epoch và vẽ biểu đồ | Checkpoint, lịch sử loss, biểu đồ và nhận xét hội tụ |
| 5 | Chạy M1/M2 trên cùng test và bàn giao M2 cho B | Hai file predictions theo `id`, checkpoint M2, tokenizer, cấu hình sinh |

## Checklist

- [x] Chốt chủ đề và phạm vi là GDPR của Liên minh châu Âu, câu hỏi và câu trả lời bằng tiếng Anh.
- [x] Xác định nguồn ClaimRAG-LAW GDPR và văn bản gốc EUR-Lex để B lập chỉ mục.
- [x] Tải đúng phiên bản dữ liệu. Ghi SHA-256, số dòng và số lượng từng nhãn.
- [x] Rà mẫu và thiết lập lọc câu hỏi thiếu ngữ cảnh, đáp án dài và nhóm câu gần trùng cho lần chạy đầu.
- [x] Chia 66 train, 8 validation và 8 test. Xác minh `id`, đáp án trùng nguyên văn sau chuẩn hóa và câu gần trùng theo ngưỡng đã công bố.
- [x] Chốt T5 Efficient Tiny với cấu hình chung. Viết pipeline dùng chung tokenizer và chỉ thay cách khởi tạo trọng số.
- [x] Chạy thử huấn luyện và validation trên tập con. Xác nhận lưu checkpoint và tải lại để sinh đáp án trong lượt chạy đầy đủ.
- [x] Huấn luyện cả hai mô hình trong 12 epoch trên CPU. Xuất loss curve và chọn checkpoint theo validation loss.
- [x] Xuất 8 dự đoán mỗi model trên cùng test, cùng cấu hình sinh. Chuẩn bị checkpoint M2 và dữ liệu để B chạy M3.

Lượt chạy đầu tiên đủ đầu ra của Member A để Member B tiếp tục. Việc còn lại của nhóm là chạy M3, so sánh chất lượng đáp án của ba hệ thống và phân tích ít nhất năm câu test.

## Dữ liệu bàn giao cho Member B

Hai file validation và test dùng các trường `id`, `question`, `answer`. Pipeline sinh đáp án chỉ đọc `id` và `question`. File dự đoán dùng `id` và `prediction`. M3 lấy checkpoint M2 rồi tự truy xuất từ corpus EUR-Lex. Câu hỏi và đáp án tham chiếu của tập test được giữ ngoài dữ liệu train và chỉ mục truy xuất.
