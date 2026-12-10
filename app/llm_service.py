from openai import OpenAI
from app.config import settings
from app.database import SessionLocal
from app.models import OrderLog


def _generate_fallback_email(customer_name: str, order_id: int, product_description: str) -> str:
    return (
        f"Tiêu đề: [KHẨN CẤP] Xác nhận ưu tiên xử lý đơn hàng #{order_id} - {customer_name}\n\n"
        f"Kính gửi Quý khách {customer_name},\n\n"
        f"Hệ thống Smart Order đã ghi nhận đơn hàng #{order_id} của Quý khách ở mức ƯU TIÊN CAO (HIGH PRIORITY) "
        f"với nội dung: \"{product_description}\".\n\n"
        f"Đội ngũ điều phối và kho vận đã được kích hoạt quy trình xử lý hỏa tốc ngay lập tức để đảm bảo "
        f"tiến độ và chất lượng tốt nhất cho Quý khách. Chuyên viên phụ trách sẽ liên hệ trực tiếp trong vòng 15 phút.\n\n"
        f"Trân trọng,\n"
        f"Bộ phận Chăm sóc Khách hàng & Điều phối Đơn hàng"
    )


def process_high_priority_order_task(order_id: int, customer_name: str, product_description: str):
    """BackgroundTask: Gọi OpenAI soạn email cho đơn High và ghi vào bảng OrderLogs."""
    api_key = (settings.OPENAI_API_KEY or "").strip()
    action_label = "AI_EMAIL_DRAFTED (OpenAI)"

    if not api_key or api_key in {"demo-mode", "your_openai_api_key_here"}:
        email_draft = _generate_fallback_email(customer_name, order_id, product_description)
        action_label = "AI_EMAIL_DRAFTED (Fallback Template)"
    else:
        try:
            client = OpenAI(api_key=api_key)
            prompt = (
                "Bạn là chuyên viên điều phối đơn hàng cấp cao. Một đơn hàng vừa được hệ thống AI "
                "phân loại mức độ ưu tiên CAO (High Priority).\n"
                f"- Mã đơn hàng: #{order_id}\n"
                f"- Tên khách hàng: {customer_name}\n"
                f"- Mô tả đơn hàng: {product_description}\n\n"
                "Hãy soạn một email phản hồi chuyên nghiệp, lịch sự bằng tiếng Việt gồm Tiêu đề và Nội dung, "
                "xác nhận đã tiếp nhận ưu tiên xử lý hỏa tốc và cam kết thời gian phản hồi sớm."
            )
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Bạn là trợ lý AI hỗ trợ vận hành và chăm sóc khách hàng chuyên nghiệp."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=450,
            )
            email_draft = response.choices[0].message.content.strip()
        except Exception as exc:
            email_draft = (
                _generate_fallback_email(customer_name, order_id, product_description)
                + f"\n\n[Ghi chú hệ thống: OpenAI fallback kích hoạt do lỗi kết nối API: {exc}]"
            )
            action_label = "AI_EMAIL_DRAFTED (Fallback on Error)"

    db = SessionLocal()
    try:
        log_entry = OrderLog(
            order_id=order_id,
            action=action_label,
            ai_email_draft=email_draft,
        )
        db.add(log_entry)
        db.commit()
    finally:
        db.close()
