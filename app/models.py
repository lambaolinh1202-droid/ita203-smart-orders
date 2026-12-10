from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship
from app.database import Base


class Order(Base):
    __tablename__ = "orders"

    order_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_name = Column(String(150), nullable=False)
    customer_email = Column(String(150), nullable=True, default="customer@example.com")
    product_description = Column(Text, nullable=False)
    priority = Column(String(20), nullable=False, default="Medium")  # High | Medium | Low
    status = Column(String(30), nullable=False, default="Pending")   # Pending | Processing | Completed | Cancelled
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    logs = relationship("OrderLog", back_populates="order", cascade="all, delete-orphan")


class OrderLog(Base):
    __tablename__ = "order_logs"

    log_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    order_id = Column(Integer, ForeignKey("orders.order_id", ondelete="CASCADE"), nullable=False)
    action = Column(String(100), nullable=False)
    ai_email_draft = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    order = relationship("Order", back_populates="logs")
