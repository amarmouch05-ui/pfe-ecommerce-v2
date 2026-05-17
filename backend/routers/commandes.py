from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db

router = APIRouter()

@router.get("/")
def get_commandes(limit: int = 100, offset: int = 0, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT o.order_id, o.customer_id, c.first_name, c.last_name,
               o.order_date, o.order_status, o.payment_status,
               o.total_amount, o.delivery_delay_days
        FROM orders o
        LEFT JOIN customers c ON o.customer_id = c.customer_id
        ORDER BY o.order_date DESC
        LIMIT {limit} OFFSET {offset}
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/count")
def count_commandes(db: Session = Depends(get_db)):
    result = db.execute(text("SELECT COUNT(*) FROM orders"))
    return {"total": result.scalar()}

@router.get("/statuts")
def get_statuts(db: Session = Depends(get_db)):
    result = db.execute(text("""
        SELECT order_status, COUNT(*) as nb, SUM(total_amount) as ca_total
        FROM orders
        GROUP BY order_status
        ORDER BY nb DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/recent")
def get_commandes_recentes(jours: int = 30, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT o.order_id, o.customer_id, c.first_name,
               o.order_date, o.total_amount, o.order_status
        FROM orders o
        LEFT JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.order_date >= NOW() - INTERVAL '{jours} days'
        ORDER BY o.order_date DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/{order_id}")
def get_commande(order_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT o.*, c.first_name, c.last_name, c.email
        FROM orders o
        LEFT JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.order_id = {order_id}
    """))
    row = result.fetchone()
    if not row:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Commande non trouvée")
    return dict(row._mapping)

@router.get("/{order_id}/items")
def get_commande_items(order_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT oi.*, p.product_name, p.brand
        FROM order_items oi
        LEFT JOIN products p ON oi.product_id = p.product_id
        WHERE oi.order_id = {order_id}
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]