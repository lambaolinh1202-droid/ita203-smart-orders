from typing import List, Optional
from fastapi import BackgroundTasks, Depends, FastAPI, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config import settings
from app.database import Base, engine, get_db
from app.llm_service import process_high_priority_order_task
from app.ml_service import predict_priority
from app.models import Order, OrderLog
from app.schemas import OrderCreate, OrderLogOut, OrderOut, OrderUpdate
from app.security import verify_api_key

# Tự động tạo bảng orders và order_logs trên Supabase nếu chưa có
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="ITA203 Smart Order Classification System",
    description="Hệ thống phân loại mức độ ưu tiên đơn hàng tự động bằng ML + OpenAI BackgroundTasks",
    version="1.0.0",
)

templates = Jinja2Templates(directory=str(settings.TEMPLATES_DIR))


# ==================== SSR WEB ROUTES ====================

@app.get("/", response_class=HTMLResponse)
def home_page(
    request: Request,
    priority: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    query = db.query(Order)
    if priority and priority in {"High", "Medium", "Low"}:
        query = query.filter(Order.priority == priority)
    if status_filter and status_filter in {"Pending", "Processing", "Completed", "Cancelled"}:
        query = query.filter(Order.status == status_filter)

    orders = query.order_by(desc(Order.created_at)).all()
    all_orders = db.query(Order).all()
    recent_logs = db.query(OrderLog).order_by(desc(OrderLog.created_at)).limit(10).all()

    stats = {
        "total": len(all_orders),
        "high": sum(1 for o in all_orders if o.priority == "High"),
        "medium": sum(1 for o in all_orders if o.priority == "Medium"),
        "low": sum(1 for o in all_orders if o.priority == "Low"),
    }

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "orders": orders,
            "stats": stats,
            "recent_logs": recent_logs,
            "selected_priority": priority or "",
            "selected_status": status_filter or "",
            "demo_api_key": settings.API_KEY,
        },
    )


@app.post("/web/orders")
def web_create_order(
    background_tasks: BackgroundTasks,
    customer_name: str = Form(...),
    customer_email: str = Form("customer@example.com"),
    product_description: str = Form(...),
    db: Session = Depends(get_db),
):
    predicted_priority, _ = predict_priority(product_description)

    new_order = Order(
        customer_name=customer_name.strip(),
        customer_email=customer_email.strip() or "customer@example.com",
        product_description=product_description.strip(),
        priority=predicted_priority,
        status="Pending",
    )
    db.add(new_order)
    db.commit()
    db.refresh(new_order)

    if new_order.priority == "High":
        background_tasks.add_task(
            process_high_priority_order_task,
            new_order.order_id,
            new_order.customer_name,
            new_order.product_description,
        )

    return RedirectResponse(url=f"/orders/{new_order.order_id}", status_code=status.HTTP_303_SEE_OTHER)


@app.get("/orders/{order_id}", response_class=HTMLResponse)
def web_order_detail(order_id: int, request: Request, db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")

    logs = (
        db.query(OrderLog)
        .filter(OrderLog.order_id == order_id)
        .order_by(desc(OrderLog.created_at))
        .all()
    )
    _, probabilities = predict_priority(order.product_description)

    return templates.TemplateResponse(
        "order_detail.html",
        {
            "request": request,
            "order": order,
            "logs": logs,
            "probabilities": probabilities,
        },
    )


@app.post("/web/orders/{order_id}/status")
def web_update_status(
    order_id: int,
    new_status: str = Form(...),
    db: Session = Depends(get_db),
):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")
    order.status = new_status
    db.commit()
    return RedirectResponse(url=f"/orders/{order_id}", status_code=status.HTTP_303_SEE_OTHER)


@app.post("/web/orders/{order_id}/delete")
def web_delete_order(order_id: int, db: Session = Depends(get_db)):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if order:
        db.delete(order)
        db.commit()
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


# ==================== REST API ENDPOINTS (CÓ BẢO MẬT X-API-KEY) ====================

@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "ITA203 Smart Order System"}


@app.post("/api/predict")
def api_predict_only(payload: dict, _: str = Depends(verify_api_key)):
    text = str(payload.get("product_description", "")).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Thiếu trường product_description")
    priority, probs = predict_priority(text)
    return {"product_description": text, "predicted_priority": priority, "probabilities": probs}


@app.get("/api/orders", response_model=List[OrderOut])
def api_list_orders(db: Session = Depends(get_db), _: str = Depends(verify_api_key)):
    return db.query(Order).order_by(desc(Order.created_at)).all()


@app.post("/api/orders", response_model=OrderOut, status_code=status.HTTP_201_CREATED)
def api_create_order(
    order_in: OrderCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    _: str = Depends(verify_api_key),
):
    predicted_priority, _ = predict_priority(order_in.product_description)
    new_order = Order(
        customer_name=order_in.customer_name,
        customer_email=order_in.customer_email,
        product_description=order_in.product_description,
        priority=predicted_priority,
        status=order_in.status,
    )
    db.add(new_order)
    db.commit()
    db.refresh(new_order)

    if new_order.priority == "High":
        background_tasks.add_task(
            process_high_priority_order_task,
            new_order.order_id,
            new_order.customer_name,
            new_order.product_description,
        )
    return new_order


@app.get("/api/orders/{order_id}", response_model=OrderOut)
def api_get_order(order_id: int, db: Session = Depends(get_db), _: str = Depends(verify_api_key)):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    return order


@app.put("/api/orders/{order_id}", response_model=OrderOut)
def api_update_order(
    order_id: int,
    order_in: OrderUpdate,
    db: Session = Depends(get_db),
    _: str = Depends(verify_api_key),
):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    update_data = order_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(order, field, value)

    db.commit()
    db.refresh(order)
    return order


@app.delete("/api/orders/{order_id}")
def api_delete_order(order_id: int, db: Session = Depends(get_db), _: str = Depends(verify_api_key)):
    order = db.query(Order).filter(Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    db.delete(order)
    db.commit()
    return {"message": f"Đã xóa đơn hàng #{order_id}"}


@app.get("/api/orders/{order_id}/logs", response_model=List[OrderLogOut])
def api_get_order_logs(order_id: int, db: Session = Depends(get_db), _: str = Depends(verify_api_key)):
    return (
        db.query(OrderLog)
        .filter(OrderLog.order_id == order_id)
        .order_by(desc(OrderLog.created_at))
        .all()
    )
