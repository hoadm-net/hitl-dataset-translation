# Hướng dẫn chấm bản dịch (chấm mù)

Mỗi dòng gồm câu hỏi tiếng Anh (BIRD có thêm evidence), câu SQL đúng, và một bản dịch tiếng Việt.
Bạn không biết bản dịch do hệ thống nào tạo ra — đừng cố đoán.

Điền 5 cột cuối, KHÔNG sửa các cột khác:
- meaning_1to4 — đúng nghĩa: 4 = giữ nguyên nghĩa; 3 = mất sắc thái nhỏ; 2 = nghĩa bị đổi một phần; 1 = sai / không dùng được.
- naturalness_1to4 — tự nhiên: 4 = tiếng Việt trôi chảy như người bản ngữ; 3 = hiểu được, hơi gượng; 2 = vụng về; 1 = không phải câu tiếng Việt.
- schema_value_refs_ok_yes_no — "yes" nếu mọi giá trị/thực thể cần để trả lời (chuỗi cần khớp chính xác, con số…) vẫn giữ được và không mất thông tin cấu trúc; ngược lại "no".
- error_labels — để trống nếu không có lỗi; nếu có, chọn một hoặc nhiều nhãn, ngăn bằng dấu chấm phẩy:
    over_translation (dịch mất thứ phải giữ nguyên như giá trị trong CSDL);
    schema_leakage (để nguyên tên cột/bảng hoặc từ tiếng Anh trong khi tiếng Việt có từ tự nhiên);
    question_type_change (đổi loại câu hỏi, vd. liệt kê → đếm);
    quantity_or_comparison_error (sai số lượng, so sánh, top-k…);
    missing_condition (bỏ sót điều kiện);
    broken_match_value (giá trị cần khớp bị dịch/biến đổi);
    other.
- comment — tuỳ chọn.

Quy trình: chấm calibration.csv trước (cùng người chấm kia), thống nhất những chỗ lệch, rồi
chấm file rater của mình ĐỘC LẬP. Lưu lại dạng CSV UTF-8. Ghi lại tổng số giờ đã chấm.
