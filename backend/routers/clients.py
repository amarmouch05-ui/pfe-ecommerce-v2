from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db

router = APIRouter()

@router.get("/")
def get_clients(limit: int = 100, offset: int = 0, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT customer_id, first_name, last_name, email, age, country, city,
               customer_segment, loyalty_score, membership_type, total_spent,
               churn_risk_score, days_since_last_login
        FROM customers
        ORDER BY customer_id
        LIMIT {limit} OFFSET {offset}
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/count")
def count_clients(db: Session = Depends(get_db)):
    result = db.execute(text("SELECT COUNT(*) FROM customers"))
    return {"total": result.scalar()}

@router.get("/{customer_id}")
def get_client(customer_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT c.*, m.cluster_nom, m.situation, m.priorite, m.agent_active,
               m.score_criticite, m.segment_rfm, m.recency, m.frequency,
               m.monetary, m.pct_positif, m.pct_negatif
        FROM customers c
        LEFT JOIN clients_ml m ON c.customer_id = m.customer_id
        WHERE c.customer_id = {customer_id}
    """))
    row = result.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Client non trouvé")
    return dict(row._mapping)

@router.get("/{customer_id}/commandes")
def get_client_commandes(customer_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT order_id, order_date, order_status, total_amount,
               payment_status, delivery_delay_days
        FROM orders
        WHERE customer_id = {customer_id}
        ORDER BY order_date DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/{customer_id}/reviews")
def get_client_reviews(customer_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT review_id, rating, review_text, review_date,
               sentiment_predit, sentiment_score_predit
        FROM reviews
        WHERE customer_id = {customer_id}
        ORDER BY review_date DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/segment/{segment}")
def get_clients_par_segment(segment: str, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT customer_id, first_name, last_name, email,
               customer_segment, loyalty_score, total_spent
        FROM customers
        WHERE customer_segment = '{segment}'
        ORDER BY total_spent DESC
        LIMIT 200
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]