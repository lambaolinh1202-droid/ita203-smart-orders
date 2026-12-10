from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class OrderCreate(BaseModel):
    customer_name: str = Field(..., min_length=1, max_length=150)
    customer_email: Optional[str] = Field(default="customer@example.com", max_length=150)
    product_description: str = Field(..., min_length=3)
    status: str = Field(default="Pending")


class OrderUpdate(BaseModel):
    customer_name: Optional[str] = None
    customer_email: Optional[str] = None
    product_description: Optional[str] = None
    priority: Optional[str] = None
    status: Optional[str] = None


class OrderLogOut(BaseModel):
    log_id: int
    order_id: int
    action: str
    ai_email_draft: str
    created_at: datetime

    class Config:
        from_attributes = True


class OrderOut(BaseModel):
    order_id: int
    customer_name: str
    customer_email: Optional[str]
    product_description: str
    priority: str
    status: str
    created_at: datetime

    class Config:
        from_attributes = True
