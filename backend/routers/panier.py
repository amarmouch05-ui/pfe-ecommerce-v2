from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db
from utils.ml_utils import recalcul_automatique

router = APIRouter()

@router.get("/{customer_id}")
def get_panier(customer_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT c.cart_id, c.product_id, c.quantity, c.added_at,
               p.product_name, p.brand, p.price, p.discount_percentage,
               (p.price * c.quantity) as total_ligne
        FROM cart c
        JOIN products p ON c.product_id = p.product_id
        WHERE c.customer_id = {customer_id}
        ORDER BY c.added_at DESC
    """))
    rows = result.fetchall()
    items = [dict(row._mapping) for row in rows]
    total = sum(float(i['total_ligne']) for i in items)
    return {"items": items, "total": round(total, 2), "nb_items": len(items)}

@router.post("/ajouter")
def ajouter_au_panier(body: dict, db: Session = Depends(get_db)):
    customer_id = body.get("customer_id")
    product_id = body.get("product_id")
    quantity = body.get("quantity", 1)

    existing = db.execute(text(f"""
        SELECT cart_id, quantity FROM cart
        WHERE customer_id = {customer_id} AND product_id = {product_id}
    """)).fetchone()

    if existing:
        db.execute(text(f"""
            UPDATE cart SET quantity = quantity + {quantity}
            WHERE cart_id = {existing.cart_id}
        """))
    else:
        db.execute(text(f"""
            INSERT INTO cart (customer_id, product_id, quantity)
            VALUES ({customer_id}, {product_id}, {quantity})
        """))
    db.commit()

    db.execute(text(f"""
        INSERT INTO events (customer_id, event_type, product_id, details)
        VALUES ({customer_id}, 'add_to_cart', {product_id}, 'Ajout panier')
    """))
    db.commit()

    return {"message": "Produit ajouté au panier ✅"}

@router.delete("/supprimer/{cart_id}")
def supprimer_du_panier(cart_id: int, customer_id: int, db: Session = Depends(get_db)):
    db.execute(text(f"DELETE FROM cart WHERE cart_id = {cart_id}"))
    db.commit()

    db.execute(text(f"""
        INSERT INTO events (customer_id, event_type, details)
        VALUES ({customer_id}, 'remove_from_cart', 'Suppression panier')
    """))
    db.commit()
    return {"message": "Produit supprimé ✅"}

@router.post("/commander")
def passer_commande(body: dict, db: Session = Depends(get_db)):
    customer_id = body.get("customer_id")

    # Récupérer le panier
    panier = db.execute(text(f"""
        SELECT c.product_id, c.quantity, p.price
        FROM cart c JOIN products p ON c.product_id = p.product_id
        WHERE c.customer_id = {customer_id}
    """)).fetchall()

    if not panier:
        raise HTTPException(status_code=400, detail="Panier vide")

    total = sum(float(row.price) * int(row.quantity) for row in panier)

    # Créer la commande
    order_result = db.execute(text(f"""
        INSERT INTO orders (customer_id, order_date, order_status, payment_status,
            total_amount, shipping_cost, discount_amount, delivery_delay_days)
        VALUES ({customer_id}, NOW(), 'pending', 'pending',
            {total}, 9.99, 0, 0)
        RETURNING order_id
    """))
    db.commit()
    order_id = order_result.fetchone()[0]

    # Créer les lignes de commande
    for item in panier:
        db.execute(text(f"""
            INSERT INTO order_items (order_id, product_id, quantity, unit_price, total_price)
            VALUES ({order_id}, {item.product_id}, {item.quantity},
                    {item.price}, {float(item.price) * int(item.quantity)})
        """))
    db.commit()

    # Vider le panier
    db.execute(text(f"DELETE FROM cart WHERE customer_id = {customer_id}"))
    db.commit()

    # Mettre à jour total_spent du client
    db.execute(text(f"""
        UPDATE customers
        SET total_spent = COALESCE(total_spent, 0) + {total}
        WHERE customer_id = {customer_id}
    """))
    db.commit()

    # Logger l'événement
    db.execute(text(f"""
        INSERT INTO events (customer_id, event_type, order_id, montant, details)
        VALUES ({customer_id}, 'achat', {order_id}, {total}, 'Commande passée')
    """))
    db.commit()

    # Recalcul ML automatique après commande
    recalcul_automatique(customer_id, db)

    return {"message": "Commande créée ✅", "order_id": order_id, "total": round(total, 2)}