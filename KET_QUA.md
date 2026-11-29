# Kết quả huấn luyện Member A

Lượt chạy `baseline_v1` dùng 66 câu train, 8 câu validation và 8 câu test. Cả hai hệ thống dùng T5 encoder–decoder 15,570,688 tham số, cùng tokenizer, seed, optimizer và learning rate. M1 khởi tạo ngẫu nhiên. M2 nạp pretrained từ Google T5 Efficient Tiny. Chạy trên CPU với PyTorch 2.9.1+cpu.

Cấu hình gồm 4 encoder layer, 4 decoder layer, hidden size 256, feed-forward size 1024 và 4 attention head. Cả hai dùng cross-entropy bỏ qua padding, AdamW với learning rate 0.0005, batch size 4 và seed 42. Checkpoint được chọn theo validation loss thấp nhất.

| Hệ thống | Bước optimizer | Epoch được chọn | Validation loss tốt nhất | Thời gian train |
| --- | ---: | ---: | ---: | ---: |
| M1 | 204 | 12 | 5.8762 | 231.1 s |
| M2 | 204 | 12 | 2.5976 | 180.6 s |

Ảnh `runs/baseline_v1/training_validation_loss.png` có đường loss train/validation và vị trí checkpoint được chọn cho từng mô hình. Chi tiết kiến trúc, tham số và toàn bộ log có trong các file JSON cạnh biểu đồ.

- **M1** giảm training loss từ 9.1820 xuống 4.1626. Validation loss cuối lượt chạy là thấp nhất trong 12 epoch. Chênh lệch train/validation và tập validation nhỏ giới hạn kết luận về overfitting. Xuất 8 dự đoán, trong đó 0 đáp án rỗng. Đáp án dài nhất có 98 từ.
- **M2** giảm training loss từ 6.3967 xuống 2.7138. Validation loss cuối lượt chạy là thấp nhất trong 12 epoch. Chênh lệch train/validation và tập validation nhỏ giới hạn kết luận về overfitting. Xuất 8 dự đoán, trong đó 0 đáp án rỗng. Đáp án dài nhất có 143 từ.

Validation loss đo độ phù hợp với token của đáp án tham chiếu trong chế độ teacher forcing. Chất lượng đáp án sinh ra được đánh giá ở bước so sánh chung M1, M2 và M3. Tập test chỉ có 8 câu, đều thuộc nhóm `General Legal Research`, nên kết quả chỉ có giá trị mô tả cho phạm vi này.

Kiểm tra định tính phát hiện M1 lặp từ liên tiếp ở `gdpr-028`. M2 lặp ý ở cùng câu và có đáp án dài hơn 120 từ. Hai file dự đoán ghi đúng đầu ra của lần chạy với cấu hình giải mã chung đã chọn trước khi chạy test.

Member B có thể load `runs/baseline_v1/M2_best_checkpoint`, dùng cấu hình `qa_generation.json` và chấm các dự đoán M1/M2 cùng M3 bằng `id` trong `data/processed/test.json`.
