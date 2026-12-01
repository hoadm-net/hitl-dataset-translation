# Đo thời gian dịch tay (cho bảng chi phí)

Dịch theo đúng cách nhóm đã dịch L5 trước đây (giữ giá trị trong CSDL nguyên văn, dịch tự nhiên).
Mỗi file làm liền một mạch, bấm giờ từ lúc bắt đầu đến lúc xong (không tính thời gian nghỉ):
- spider.csv: 30 câu (chỉ câu hỏi)
- bird.csv: 20 câu (câu hỏi + evidence)
- tat_qa.csv: 20 câu (chỉ câu hỏi)
Điền cột vietnamese_translation. Ghi lại số phút cho từng file vào timing.json, ví dụ:
{"spider_minutes": 25, "bird_minutes": 40, "tat_qa_minutes": 15, "translator": "A"}
Nếu có 2 người làm, mỗi người một bản (timing_A.json, timing_B.json).
