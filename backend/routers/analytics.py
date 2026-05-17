from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db

router = APIRouter()

@router.get("/kpis")
def get_kpis(db: Session = Depends(get_db)):
    ca = db.execute(text("SELECT SUM(total_amount) FROM orders WHERE order_status != 'cancelled'")).scalar()
    nb_clients = db.execute(text("SELECT COUNT(*) FROM customers")).scalar()
    nb_commandes = db.execute(text("SELECT COUNT(*) FROM orders")).scalar()
    panier_moyen = db.execute(text("SELECT AVG(total_amount) FROM orders WHERE order_status != 'cancelled'")).scalar()
    taux_retour = db.execute(text("SELECT COUNT(*) FROM returns_refunds")).scalar()
    nb_tickets = db.execute(text("SELECT COUNT(*) FROM support_tickets")).scalar()
    return {
        "chiffre_affaires_total": round(float(ca or 0), 2),
        "nb_clients": int(nb_clients or 0),
        "nb_commandes": int(nb_commandes or 0),
        "panier_moyen": round(float(panier_moyen or 0), 2),
        "nb_retours": int(taux_retour or 0),
        "nb_tickets_support": int(nb_tickets or 0)
    }

@router.get("/ca-mensuel")
def get_ca_mensuel(db: Session = Depends(get_db)):
    result = db.execute(text("""
        SELECT TO_CHAR(order_date, 'YYYY-MM') as mois,
               COUNT(*) as nb_commandes,
               SUM(total_amount) as ca
        FROM orders
        WHERE order_status != 'cancelled'
        GROUP BY mois
        ORDER BY mois
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/segments")
def get_segments(db: Session = Depends(get_db)):
    result = db.execute(text("""
        SELECT customer_segment, COUNT(*) as nb_clients,
               AVG(total_spent) as depense_moyenne
        FROM customers
        GROUP BY customer_segment
        ORDER BY nb_clients DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/clusters")
def get_clusters(db: Session = Depends(get_db)):
    result = db.execute(text("""
        SELECT cluster_nom, COUNT(*) as nb_clients,
               AVG(monetary) as monetary_moyen,
               AVG(recency) as recency_moyenne,
               COUNT(CASE WHEN situation = 'Churn_imminent' THEN 1 END) as nb_churn
        FROM clients_ml
        GROUP BY cluster_nom
        ORDER BY nb_clients DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/agents")
def get_agents(db: Session = Depends(get_db)):
    result = db.execute(text("""
        SELECT agent_active, COUNT(*) as nb_clients,
               AVG(monetary) as monetary_moyen,
               SUM(monetary) as revenue_a_risque,
               COUNT(CASE WHEN priorite = 'URGENTE' THEN 1 END) as nb_urgents
        FROM clients_ml
        WHERE agent_active != 'Aucun_agent'
        GROUP BY agent_active
        ORDER BY nb_clients DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/sentiments")
def get_sentiments(db: Session = Depends(get_db)):
    result = db.execute(text("""
        SELECT sentiment_predit, COUNT(*) as nb,
               AVG(rating) as note_moyenne
        FROM reviews
        GROUP BY sentiment_predit
        ORDER BY nb DESC
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]

@router.get("/top-clients")
def get_top_clients(limit: int = 10, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT c.customer_id, c.first_name, c.last_name,
               c.total_spent, c.loyalty_score, c.membership_type,
               m.cluster_nom, m.situation
        FROM customers c
        LEFT JOIN clients_ml m ON c.customer_id = m.customer_id
        ORDER BY c.total_spent DESC
        LIMIT {limit}
    """))
    rows = result.fetchall()
    return [dict(row._mapping) for row in rows]