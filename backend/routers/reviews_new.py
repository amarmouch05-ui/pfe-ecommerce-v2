from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db
from utils.ml_utils import recalcul_automatique

router = APIRouter()

@router.post("/ajouter")
def ajouter_review(body: dict, db: Session = Depends(get_db)):
    customer_id = body.get("customer_id")
    product_id = body.get("product_id")
    order_id = body.get("order_id")
    rating = body.get("rating")
    review_text = body.get("review_text", "")

    # Vérifier que le client a bien commandé ce produit
    commande = db.execute(text(f"""
        SELECT oi.order_item_id
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        WHERE o.customer_id = {customer_id}
        AND oi.product_id = {product_id}
        LIMIT 1
    """)).fetchone()

    if not commande:
        raise HTTPException(status_code=400, detail="Vous devez acheter ce produit avant de le noter")

    # Calculer sentiment simple basé sur le rating
    if rating >= 4:
        sentiment = "positive"
        score = 0.8
    elif rating == 3:
        sentiment = "neutral"
        score = 0.0
    else:
        sentiment = "negative"
        score = -0.8

    # Nettoyer le texte pour éviter les erreurs SQL
    review_text_clean = review_text.replace("'", "''")

    # Insérer la review
    db.execute(text(f"""
        INSERT INTO reviews (customer_id, product_id, order_id, rating,
            review_text, review_date, sentiment_label, sentiment_predit,
            sentiment_score_predit, vader_score, textblob_score)
        VALUES ({customer_id}, {product_id}, {order_id}, {rating},
            '{review_text_clean}', NOW(), '{sentiment}', '{sentiment}',
            {score}, {score}, {score})
    """))
    db.commit()

    # Mettre à jour la note moyenne du produit
    db.execute(text(f"""
        UPDATE products
        SET rating_avg = (
            SELECT AVG(rating) FROM reviews WHERE product_id = {product_id}
        ),
        review_count = (
            SELECT COUNT(*) FROM reviews WHERE product_id = {product_id}
        )
        WHERE product_id = {product_id}
    """))
    db.commit()

    # Logger l'événement
    db.execute(text(f"""
        INSERT INTO events (customer_id, event_type, product_id, details)
        VALUES ({customer_id}, 'review', {product_id},
            'Review {rating} étoiles - {sentiment}')
    """))
    db.commit()

    # Mettre à jour pct_positif / pct_negatif dans clients_ml
    stats = db.execute(text(f"""
        SELECT
            COUNT(*) as total,
            SUM(CASE WHEN sentiment_predit = 'positive' THEN 1 ELSE 0 END) as nb_pos,
            SUM(CASE WHEN sentiment_predit = 'negative' THEN 1 ELSE 0 END) as nb_neg
        FROM reviews
        WHERE customer_id = {customer_id}
    """)).fetchone()

    if stats and stats.total > 0:
        pct_pos = round(float(stats.nb_pos) / float(stats.total) * 100, 1)
        pct_neg = round(float(stats.nb_neg) / float(stats.total) * 100, 1)

        existing = db.execute(text(f"""
            SELECT customer_id FROM clients_ml WHERE customer_id = {customer_id}
        """)).fetchone()

        if existing:
            db.execute(text(f"""
                UPDATE clients_ml SET
                    pct_positif = {pct_pos},
                    pct_negatif = {pct_neg}
                WHERE customer_id = {customer_id}
            """))
            db.commit()

    # Recalcul ML automatique après review
    recalcul_automatique(customer_id, db)

    return {
        "message": "Review ajoutée ✅",
        "sentiment": sentiment,
        "rating": rating
    }

@router.get("/client/{customer_id}")
def get_reviews_client(customer_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT r.review_id, r.product_id, r.rating, r.review_text,
               r.review_date, r.sentiment_predit, p.product_name
        FROM reviews r
        LEFT JOIN products p ON r.product_id = p.product_id
        WHERE r.customer_id = {customer_id}
        ORDER BY r.review_date DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/produit/{product_id}")
def get_reviews_produit(product_id: int, db: Session = Depends(get_db)):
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