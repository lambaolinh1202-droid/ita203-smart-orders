from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "order_priority_model.pkl"

TRAINING_DATA = [
    # --- HIGH PRIORITY ---
    ("Khách VIP cần giao gấp trong hôm nay, hàng thiếu cho sự kiện khai trương", "High"),
    ("Đơn hàng bị giao sai sản phẩm nghiêm trọng, khách đang khiếu nại gay gắt", "High"),
    ("Thiết bị y tế khẩn cấp cho bệnh viện, cần xử lý và xuất kho ngay lập tức", "High"),
    ("Hàng dễ vỡ bị móp nát khi vận chuyển, cần đổi mới gấp trong ngày", "High"),
    ("Đơn số lượng lớn cho đối tác chiến lược, trễ hạn sẽ phạt hợp đồng", "High"),
    ("Khách báo thanh toán trùng tiền hai lần, cần hỗ trợ xử lý khẩn", "High"),
    ("Urgent hospital supply order needed today before 5 PM", "High"),
    ("Critical server hardware replacement for production outage, rush shipping", "High"),
    ("VIP client complaint about missing high-value items, immediate action required", "High"),
    ("Emergency order for event tonight, express delivery required", "High"),
    ("Đơn hàng bị kẹt ở kho và trễ 2 ngày so với cam kết SLA", "High"),
    ("Khách hủy đơn giá trị cao nếu không xác nhận giao sớm hôm nay", "High"),

    # --- MEDIUM PRIORITY ---
    ("Khách muốn đổi size áo từ M sang L, giao trong tuần này", "Medium"),
    ("Đặt mua 10 bộ bàn phím văn phòng, giao theo lịch hành chính bình thường", "Medium"),
    ("Khách hỏi thêm hóa đơn VAT cho đơn hàng đã đặt hôm qua", "Medium"),
    ("Đổi địa chỉ nhận hàng sang quận khác, chưa cần giao gấp trong ngày", "Medium"),
    ("Đơn hàng tiêu chuẩn, giao trong 2 đến 3 ngày tới", "Medium"),
    ("Khách yêu cầu gọi điện trước khi giao 30 phút, giao bình thường", "Medium"),
    ("Standard order for 5 office chairs, delivery within 3 days", "Medium"),
    ("Customer requests size exchange from medium to large this week", "Medium"),
    ("Requesting VAT invoice for recent order, normal processing", "Medium"),
    ("Update delivery address before dispatch, standard shipping", "Medium"),
    ("Đặt thêm 3 hộp mực in cho phòng kế toán, giao tuần này", "Medium"),
    ("Khách hẹn giao vào buổi chiều các ngày trong tuần", "Medium"),

    # --- LOW PRIORITY ---
    ("Đặt mua sổ tay và bút bi, không gấp, giao khi nào tiện cũng được", "Low"),
    ("Khách tham khảo báo giá và đặt thử 1 mẫu nhỏ để kiểm tra", "Low"),
    ("Đơn hàng khuyến mãi giá trị thấp, giao tiêu chuẩn cuối tuần", "Low"),
    ("Mua thêm phụ kiện trang trí, không yêu cầu thời gian giao cụ thể", "Low"),
    ("Đặt hàng định kỳ tháng sau, chưa cần xuất kho ngay", "Low"),
    ("Khách đặt dư 1 món nhỏ, không vội xử lý", "Low"),
    ("Low priority stationery order, standard shipping whenever convenient", "Low"),
    ("Sample order for testing quality, no rush delivery needed", "Low"),
    ("Small discount accessory order, regular economy shipping", "Low"),
    ("Recurring supply order scheduled for next month, no urgent action", "Low"),
    ("Mua sticker dán trang trí, giao thường không cần gấp", "Low"),
    ("Đơn nhỏ lẻ thông thường, xử lý theo hàng đợi mặc định", "Low"),
]


def main():
    texts = [item[0] for item in TRAINING_DATA]
    labels = [item[1] for item in TRAINING_DATA]

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=3000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy trên tập test: {acc:.2%}")
    print(classification_report(y_test, y_pred, zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Đã lưu mô hình thành công tại: {MODEL_PATH}")

    sample_queries = [
        "Khách VIP báo lỗi nghiêm trọng, cần xử lý gấp trong hôm nay",
        "Đổi size giày sang 42, giao trong tuần",
        "Mua vài cây bút bi, không gấp",
    ]
    preds = pipeline.predict(sample_queries)
    for q, p in zip(sample_queries, preds):
        print(f"- '{q}' -> Priority: {p}")


if __name__ == "__main__":
    main()
