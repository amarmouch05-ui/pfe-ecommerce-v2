from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db

router = APIRouter()

@router.get("/")
def get_produits(limit: int = 100, offset: int = 0, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT p.*, c.category_name
        FROM products p
        LEFT JOIN categories c ON p.category_id = c.category_id
        ORDER BY p.popularity_score DESC
        LIMIT {limit} OFFSET {offset}
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/top")
def get_top_produits(limit: int = 10, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT p.product_id, p.product_name, p.brand, p.price,
               p.rating_avg, p.popularity_score, c.category_name,
               SUM(oi.quantity) as total_vendu,
               SUM(oi.total_price) as revenue_total
        FROM products p
        LEFT JOIN categories c ON p.category_id = c.category_id
        LEFT JOIN order_items oi ON p.product_id = oi.product_id
        GROUP BY p.product_id, p.product_name, p.brand, p.price,
                 p.rating_avg, p.popularity_score, c.category_name
        ORDER BY revenue_total DESC
        LIMIT {limit}
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/{product_id}")
def get_produit(product_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT p.*, c.category_name
        FROM products p
        LEFT JOIN categories c ON p.category_id = c.category_id
        WHERE p.product_id = {product_id}
    """))
    row = result.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Produit non trouvé")
    return dict(row._mapping)

@router.get("/{product_id}/reviews")
def get_produit_reviews(product_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT r.review_id, r.rating, r.review_text, r.review_date,
               r.sentiment_predit, c.first_name
        FROM reviews r
        LEFT JOIN customers c ON r.customer_id = c.customer_id
        WHERE r.product_id = {product_id}
        ORDER BY r.review_date DESC
        LIMIT 50
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]