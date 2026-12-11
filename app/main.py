import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Form,
    Header,
    HTTPException,
    Request,
    status,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

# =====================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & DATABASE (SUPABASE POSTGRESQL / FALLBACK)
# =====================================================================
CURRENT_FILE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_FILE_DIR.parent if CURRENT_FILE_DIR.name == "app" else CURRENT_FILE_DIR


def _resolve_templates_dir() -> Optional[Path]:
    candidates = [
        CURRENT_FILE_DIR / "templates",
        PROJECT_ROOT / "app" / "templates",
        PROJECT_ROOT / "templates",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


def _resolve_model_path() -> Optional[Path]:
    candidates = [
        CURRENT_FILE_DIR / "models" / "order_priority_model.pkl",
        CURRENT_FILE_DIR / "order_priority_model.pkl",
        PROJECT_ROOT / "app" / "models" / "order_priority_model.pkl",
        PROJECT_ROOT / "models" / "order_priority_model.pkl",
        PROJECT_ROOT / "order_priority_model.pkl",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


TEMPLATES_DIR = _resolve_templates_dir()
MODEL_PATH = _resolve_model_path()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
API_KEY = os.getenv("API_KEY", "ita203-secret-key-2026").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

if not DATABASE_URL:
    sqlite_path = "/tmp/smart_orders.db" if os.getenv("VERCEL") else str(PROJECT_ROOT / "smart_orders.db")
    DATABASE_URL = f"sqlite:///{sqlite_path}"

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args=connect_args,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# =====================================================================
# 2. ĐỊNH NGHĨA BẢNG DỮ LIỆU (ORDERS & ORDER_LOGS)
# =====================================================================
VALID_PRIORITIES = {"High", "Medium", "Low"}
VALID_STATUSES = {"Pending", "Processing", "Completed", "Cancelled"}


class Order(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, index=True)
    customer_name = Column(String(255), nullable=False)
    customer_email = Column(String(255), nullable=True)
    description = Column(Text, nullable=False)
    priority = Column(String(20), nullable=False, default="Low", index=True)
    status = Column(String(30), nullable=False, default="Pending", index=True)
    classification_reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    logs = relationship(
        "OrderLog",
        back_populates="order",
        cascade="all, delete-orphan",
        order_by="OrderLog.created_at.desc()",
    )


class OrderLog(Base):
    __tablename__ = "order_logs"

    id = Column(Integer, primary_key=True, index=True)
    order_id = Column(Integer, ForeignKey("orders.id", ondelete="CASCADE"), nullable=False, index=True)
    event_type = Column(String(100), nullable=False, default="HIGH_PRIORITY_AI_EMAIL")
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    order = relationship("Order", back_populates="logs")


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# =====================================================================
# 3. NẠP MÔ HÌNH ML (.PKL) & LOGIC PHÂN LOẠI (THEO SỐ NGÀY + ML)
# =====================================================================
ml_artifact: Any = None
if MODEL_PATH is not None:
    try:
        ml_artifact = joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"[WARN] Không thể nạp mô hình ML từ {MODEL_PATH}: {exc}")


def _extract_model_and_vectorizer(artifact: Any):
    if artifact is None:
        return None, None
    if isinstance(artifact, dict):
        return artifact.get("model") or artifact.get("classifier"), artifact.get("vectorizer")
    if isinstance(artifact, (list, tuple)) and len(artifact) >= 2:
        return artifact[0], artifact[1]
    return artifact, None


def predict_with_ml(description: str) -> Tuple[str, Dict[str, float]]:
    default_probs = {"High": 33.3, "Medium": 33.1, "Low": 33.6}
    model, vectorizer = _extract_model_and_vectorizer(ml_artifact)

    if model is None:
        return "Low", default_probs

    try:
        X = vectorizer.transform([description]) if vectorizer is not None else [description]
        pred_raw = model.predict(X)[0]
        priority = str(pred_raw).capitalize()
        if priority not in VALID_PRIORITIES:
            priority = "Low"

        probs_dict = dict(default_probs)
        if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
            raw_probs = model.predict_proba(X)[0]
            classes = [str(c).capitalize() for c in model.classes_]
            temp = {cls: round(float(p) * 100, 1) for cls, p in zip(classes, raw_probs)}
            for label in ("High", "Medium", "Low"):
                probs_dict[label] = temp.get(label, 0.0)

        return priority, probs_dict
    except Exception:
        return "Low", default_probs


def extract_days_from_text(description: str) -> Optional[int]:
    text = (description or "").lower().strip()
    if not text:
        return None

    day_match = re.search(r"\b(\d+)\s*(?:ngày|ngay|day|days)\b", text)
    if day_match:
        return int(day_match.group(1))

    week_match = re.search(r"\b(\d+)\s*(?:tuần|tuan|week|weeks)\b", text)
    if week_match:
        return int(week_match.group(1)) * 7

    month_match = re.search(r"\b(\d+)\s*(?:tháng|thang|month|months)\b", text)
    if month_match:
        return int(month_match.group(1)) * 30

    if re.search(r"\b(hôm nay|hom nay|trong ngày|trong ngay|24h|trong 24 giờ|trong 24 gio|ngay hôm nay)\b", text):
        return 1

    return None


def classify_order_priority(
    description: str,
    delivery_days: Optional[int] = None,
) -> Tuple[str, str, Dict[str, float]]:
    """
    Quy tắc thời hạn:
    - <= 1 ngày  -> "High"
    - <= 15 ngày -> "Medium"
    - > 15 ngày  -> "Low"
    - Không có số ngày -> dùng mô hình ML (.pkl)
    """
    ml_priority, ml_probs = predict_with_ml(description)
    days = delivery_days if delivery_days is not None else extract_days_from_text(description)

    if days is not None:
        if days <= 1:
            return (
                "High",
                f"Quy tắc thời hạn: {days} ngày (<= 1 ngày -> High)",
                {"High": 95.0, "Medium": 3.5, "Low": 1.5},
            )
        if days <= 15:
            return (
                "Medium",
                f"Quy tắc thời hạn: {days} ngày (từ 2 đến 15 ngày -> Medium)",
                {"High": 10.0, "Medium": 80.0, "Low": 10.0},
            )
        return (
            "Low",
            f"Quy tắc thời hạn: {days} ngày (> 15 ngày -> Low)",
            {"High": 2.0, "Medium": 8.0, "Low": 90.0},
        )

    return (
        ml_priority,
        f"Mô hình ML (TF-IDF + Logistic Regression) dự đoán: {ml_priority}",
        ml_probs,
    )


# =====================================================================
# 4. TÁC VỤ NỀN (BACKGROUND TASKS): SOẠN EMAIL KHẨN & GHI ORDER_LOGS
# =====================================================================
def generate_urgent_email_draft(
    order_id: int,
    customer_name: str,
    customer_email: Optional[str],
    description: str,
    reason: str,
) -> str:
    recipient = customer_email or "khách hàng"

    if OPENAI_API_KEY and OPENAI_API_KEY != "demo-mode":
        try:
            from openai import OpenAI

            client = OpenAI(api_key=OPENAI_API_KEY)
            prompt = (
                "Hãy viết một email phản hồi khẩn cấp ngắn gọn, chuyên nghiệp bằng tiếng Việt "
                f"cho khách hàng '{customer_name}' ({recipient}) về đơn hàng #{order_id}: "
                f"'{description}'. Lý do mức độ ưu tiên cao: {reason}."
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.4,
            )
            content = resp.choices[0].message.content
            if content:
                return content.strip()
        except Exception as exc:
            print(f"[WARN] OpenAI fallback sang mẫu email chuẩn: {exc}")

    return (
        f"[EMAIL KHẨN CẤP - ĐƠN #{order_id}]\n"
        f"Người nhận: {customer_name} <{recipient}>\n"
        f"Chủ đề: Xác nhận xử lý ưu tiên cao cho đơn hàng #{order_id}\n"
        f"Nội dung: Xin chào {customer_name}, hệ thống đã tiếp nhận yêu cầu "
        f"\"{description}\" với mức độ ưu tiên CAO ({reason}). "
        f"Đội ngũ vận hành đang ưu tiên xử lý và sẽ liên hệ lại sớm nhất."
    )


def process_high_priority_order_bg(
    order_id: int,
    customer_name: str,
    customer_email: Optional[str],
    description: str,
    reason: str,
) -> None:
    db = SessionLocal()
    try:
        email_draft = generate_urgent_email_draft(
            order_id=order_id,
            customer_name=customer_name,
            customer_email=customer_email,
            description=description,
            reason=reason,
        )
        log_entry = OrderLog(
            order_id=order_id,
            event_type="HIGH_PRIORITY_AI_EMAIL",
            content=email_draft,
        )
        db.add(log_entry)
        db.commit()
    except Exception as exc:
        db.rollback()
        print(f"[ERROR] Ghi OrderLog thất bại cho order #{order_id}: {exc}")
    finally:
        db.close()


# =====================================================================
# 5. BẢO MẬT API (X-API-KEY) & PYDANTIC SCHEMAS
# =====================================================================
def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-API-Key không hợp lệ hoặc bị thiếu.",
        )
    return x_api_key


class OrderCreateSchema(BaseModel):
    customer_name: str = Field(..., min_length=1, max_length=255)
    customer_email: Optional[str] = Field(default=None, max_length=255)
    description: str = Field(..., min_length=1)
    delivery_days: Optional[int] = Field(default=None, ge=0)


class OrderStatusUpdateSchema(BaseModel):
    status: str = Field(..., min_length=1, max_length=30)


# =====================================================================
# 6. KHỞI TẠO FASTAPI & ROUTES GIAO DIỆN / REST API
# =====================================================================
app = FastAPI(
    title="ITA203 • Smart Order AI System",
    version="1.2.3",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR)) if TEMPLATES_DIR else None


def _render_template_or_json(template_name: str, context: Dict[str, Any], fallback_payload: Dict[str, Any]):
    if templates and TEMPLATES_DIR and (TEMPLATES_DIR / template_name).exists():
        return templates.TemplateResponse(template_name, context)
    return JSONResponse(fallback_payload)


def _build_order_dict(order: Order) -> Dict[str, Any]:
    return {
        "id": order.id,
        "customer_name": order.customer_name,
        "customer_email": order.customer_email,
        "description": order.description,
        "priority": order.priority,
        "status": order.status,
        "classification_reason": order.classification_reason,
        "created_at": order.created_at.isoformat() if order.created_at else None,
        "logs": [
            {
                "id": log.id,
                "event_type": log.event_type,
                "content": log.content,
                "created_at": log.created_at.isoformat() if log.created_at else None,
            }
            for log in (order.logs or [])
        ],
    }


@app.get("/", response_class=HTMLResponse)
def home_page(
    request: Request,
    priority: Optional[str] = None,
    order_status: Optional[str] = None,
    status_filter: Optional[str] = None,
    db: Session = Depends(get_db),
):
    effective_status = order_status or status_filter
    query = db.query(Order)
    if priority and priority in VALID_PRIORITIES:
        query = query.filter(Order.priority == priority)
    if effective_status and effective_status in VALID_STATUSES:
        query = query.filter(Order.status == effective_status)

    orders = query.order_by(Order.id.desc()).all()
    all_orders = db.query(Order).all()
    recent_logs = db.query(OrderLog).order_by(OrderLog.id.desc()).limit(10).all()

    stats = {
        "total": len(all_orders),
        "high": sum(1 for o in all_orders if o.priority == "High"),
        "medium": sum(1 for o in all_orders if o.priority == "Medium"),
        "low": sum(1 for o in all_orders if o.priority == "Low"),
    }

    return _render_template_or_json(
        "index.html",
        {
            "request": request,
            "orders": orders,
            "stats": stats,
            "recent_logs": recent_logs,
            "selected_priority": priority or "",
            "selected_status": effective_status or "",
        },
        {"stats": stats, "orders": [_build_order_dict(o) for o in orders]},
    )


@app.post("/web/orders")
@app.post("/orders")
def create_order_form(
    background_tasks: BackgroundTasks,
    customer_name: str = Form(...),
    customer_email: Optional[str] = Form(default=None),
    description: Optional[str] = Form(default=None),
    product_description: Optional[str] = Form(default=None),
    delivery_days: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    clean_name = customer_name.strip()
    raw_desc = description if description is not None else product_description
    clean_desc = (raw_desc or "").strip()
    if not clean_name or not clean_desc:
        raise HTTPException(status_code=400, detail="Tên khách hàng và mô tả đơn hàng là bắt buộc.")

    parsed_days: Optional[int] = None
    if delivery_days is not None and str(delivery_days).strip() != "":
        try:
            parsed_days = int(str(delivery_days).strip())
            if parsed_days < 0:
                raise HTTPException(status_code=400, detail="Số ngày giao hàng không được âm.")
        except ValueError:
            raise HTTPException(status_code=400, detail="Số ngày giao hàng phải là số nguyên hợp lệ.")

    priority, reason, _ = classify_order_priority(
        description=clean_desc,
        delivery_days=parsed_days,
    )

    new_order = Order(
        customer_name=clean_name,
        customer_email=(customer_email or "").strip() or None,
        description=clean_desc,
        priority=priority,
        status="Pending",
        classification_reason=reason,
    )
    db.add(new_order)
    db.commit()
    db.refresh(new_order)

    if priority == "High":
        background_tasks.add_task(
            process_high_priority_order_bg,
            new_order.id,
            new_order.customer_name,
            new_order.customer_email,
            new_order.description,
            reason,
        )

    return RedirectResponse(url=f"/orders/{new_order.id}", status_code=status.HTTP_303_SEE_OTHER)


@app.get("/orders/{order_id}", response_class=HTMLResponse)
def order_detail_page(
    request: Request,
    order_id: int,
    db: Session = Depends(get_db),
):
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    _, probs = predict_with_ml(order.description)
    detail_template = "order_detail.html" if (TEMPLATES_DIR and (TEMPLATES_DIR / "order_detail.html").exists()) else "detail.html"

    return _render_template_or_json(
        detail_template,
        {
            "request": request,
            "order": order,
            "probs": probs,
            "valid_statuses": sorted(VALID_STATUSES),
        },
        {"order": _build_order_dict(order), "probs": probs},
    )


@app.post("/web/orders/{order_id}/status")
@app.post("/orders/{order_id}/status")
def update_order_status_form(
    order_id: int,
    order_status: str = Form(...),
    db: Session = Depends(get_db),
):
    if order_status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail="Trạng thái không hợp lệ.")

    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    order.status = order_status
    db.commit()
    return RedirectResponse(url=f"/orders/{order.id}", status_code=status.HTTP_303_SEE_OTHER)


@app.post("/web/orders/{order_id}/delete")
@app.post("/orders/{order_id}/delete")
def delete_order_form(
    order_id: int,
    db: Session = Depends(get_db),
):
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    db.delete(order)
    db.commit()
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


# =====================================================================
# 7. REST API ENDPOINTS (BẢO MẬT BẰNG X-API-KEY)
# =====================================================================
@app.get("/api/orders", dependencies=[Depends(verify_api_key)])
def api_list_orders(db: Session = Depends(get_db)):
    orders = db.query(Order).order_by(Order.id.desc()).all()
    return {"count": len(orders), "orders": [_build_order_dict(o) for o in orders]}


@app.post("/api/orders", status_code=status.HTTP_201_CREATED, dependencies=[Depends(verify_api_key)])
def api_create_order(
    payload: OrderCreateSchema,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    priority, reason, probs = classify_order_priority(
        description=payload.description.strip(),
        delivery_days=payload.delivery_days,
    )

    new_order = Order(
        customer_name=payload.customer_name.strip(),
        customer_email=(payload.customer_email or "").strip() or None,
        description=payload.description.strip(),
        priority=priority,
        status="Pending",
        classification_reason=reason,
    )
    db.add(new_order)
    db.commit()
    db.refresh(new_order)

    if priority == "High":
        background_tasks.add_task(
            process_high_priority_order_bg,
            new_order.id,
            new_order.customer_name,
            new_order.customer_email,
            new_order.description,
            reason,
        )

    return {
        "order": _build_order_dict(new_order),
        "classification_reason": reason,
        "probabilities": probs,
    }


@app.patch("/api/orders/{order_id}/status", dependencies=[Depends(verify_api_key)])
def api_update_order_status(
    order_id: int,
    payload: OrderStatusUpdateSchema,
    db: Session = Depends(get_db),
):
    if payload.status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail="Trạng thái không hợp lệ.")

    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    order.status = payload.status
    db.commit()
    db.refresh(order)
    return {"order": _build_order_dict(order)}


@app.delete("/api/orders/{order_id}", dependencies=[Depends(verify_api_key)])
def api_delete_order(order_id: int, db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    db.delete(order)
    db.commit()
    return {"deleted": True, "id": order_id}
