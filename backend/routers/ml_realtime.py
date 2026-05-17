from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from database import get_db

router = APIRouter()

def calculer_situation(recency, frequency, monetary, nb_abandons, nb_neg_reviews, est_vip):
    score = 0

    if recency > 180:
        score += 40
    elif recency > 90:
        score += 20

    if frequency <= 1:
        score += 20
    elif frequency <= 2:
        score += 10

    if nb_neg_reviews > 0:
        score += 15

    if nb_abandons > 0:
        score += 10

    if recency > 180 and frequency <= 2 and monetary > 10000:
        return "Churn_imminent", "URGENTE", "Agent_relance_churn", min(score + 20, 100)

    if est_vip and recency > 60:
        return "VIP_inactif", "URGENTE", "Agent_VIP_premium", min(score + 15, 100)

    if recency > 90 and frequency <= 2:
        return "Churn_risk", "HAUTE", "Agent_relance_churn", min(score, 100)

    if nb_abandons > 0 and recency <= 30:
        return "Panier_abandonne", "HAUTE", "Agent_panier_abandonne", min(score, 100)

    if nb_neg_reviews >= 2:
        return "Client_insatisfait", "HAUTE", "Agent_support_qualite", min(score, 100)

    if frequency >= 5 and monetary > 20000:
        return "Client_fidele_satisfait", "NORMALE", "Agent_fidelisation", min(score, 100)

    return "Suivi_standard", "NORMALE", "Aucun_agent", min(score, 100)

@router.post("/recalcul/{customer_id}")
def recalcul_client(customer_id: int, db: Session = Depends(get_db)):

    # 1. Calculer RFM
    rfm = db.execute(text(f"""
        SELECT
            EXTRACT(DAY FROM NOW() - MAX(order_date::timestamptz))::INTEGER as recency,
            COUNT(*) as frequency,
            SUM(total_amount) as monetary
        FROM orders
        WHERE customer_id = {customer_id}
        AND order_status != 'cancelled'
    """)).fetchone()

    if not rfm or rfm.frequency == 0:
        return {"message": "Pas assez de données pour recalculer"}

    recency = int(rfm.recency) if rfm.recency is not None else 0
    frequency = int(rfm.frequency or 0)
    monetary  = float(rfm.monetary or 0)

    # 2. Abandons récents
    nb_abandons = db.execute(text(f"""
        SELECT COUNT(*) FROM events
        WHERE customer_id = {customer_id}
        AND event_type = 'abandon_panier'
        AND created_at >= NOW() - INTERVAL '30 days'::interval
    """)).scalar() or 0

    # 3. Reviews négatives récentes
    nb_neg = db.execute(text(f"""
        SELECT COUNT(*) FROM reviews
        WHERE customer_id = {customer_id}
        AND LOWER(sentiment_predit) = 'negative'
        AND review_date::timestamp >= NOW() - INTERVAL '60 days'
        """)).scalar() or 0

        # Reviews positives récentes
    nb_pos = db.execute(text(f"""
        SELECT COUNT(*) FROM reviews
        WHERE customer_id = {customer_id}
        AND LOWER(sentiment_predit) = 'positive'
        AND review_date::timestamp >= NOW() - INTERVAL '60 days'
        """)).scalar() or 0

        # Si plus de positives que négatives → comportement amélioré
    if nb_pos > nb_neg:
        nb_neg = 0

    # 4. VIP ?
    est_vip = db.execute(text(f"""
        SELECT membership_type FROM customers
        WHERE customer_id = {customer_id}
    """)).scalar()
    est_vip_bool = 1 if est_vip in ['gold', 'platinum', 'VIP'] else 0

    # 5. Scores RFM
    r_score = 5 if recency <= 30 else 4 if recency <= 60 else 3 if recency <= 90 else 2 if recency <= 180 else 1
    f_score = 5 if frequency >= 8 else 4 if frequency >= 5 else 3 if frequency >= 3 else 2 if frequency >= 2 else 1
    m_score = 5 if monetary >= 30000 else 4 if monetary >= 15000 else 3 if monetary >= 8000 else 2 if monetary >= 3000 else 1

    rfm_score = round((r_score + f_score + m_score) / 3, 2)

    # 6. Segment RFM
    if r_score >= 4 and f_score >= 4 and m_score >= 4:
        segment_rfm = "Champions"
    elif r_score >= 3 and f_score >= 3 and m_score >= 3:
        segment_rfm = "Loyal"
    elif r_score >= 4 and f_score <= 2:
        segment_rfm = "Nouveau_prometteur"
    elif r_score <= 2 and f_score >= 3:
        segment_rfm = "A_risque"
    elif r_score <= 2 and f_score <= 2:
        segment_rfm = "Perdu"
    elif m_score >= 4 and f_score <= 2:
        segment_rfm = "Gros_acheteur_rare"
    elif r_score >= 3 and m_score <= 2:
        segment_rfm = "Potentiel"
    else:
        segment_rfm = "Hibernant"

    # 7. Cluster
    if monetary >= 25000 and frequency >= 5:
        cluster_nom = "Clients_VIP_fideles"
    elif recency > 180:
        cluster_nom = "Clients_perdus"
    elif frequency >= 3:
        cluster_nom = "Clients_reguliers"
    else:
        cluster_nom = "Clients_occasionnels"

    # 8. Situation
    situation, priorite, agent, score_criticite = calculer_situation(
        recency, frequency, monetary, nb_abandons, nb_neg, est_vip_bool
    )

    # 9. Mettre à jour ou insérer dans clients_ml
    existing = db.execute(text(f"""
        SELECT customer_id FROM clients_ml WHERE customer_id = {customer_id}
    """)).fetchone()

    if existing:
        db.execute(text(f"""
            UPDATE clients_ml SET
                recency = {recency},
                frequency = {frequency},
                monetary = {monetary},
                "RFM_score" = {rfm_score},
                segment_rfm = '{segment_rfm}',
                cluster_nom = '{cluster_nom}',
                situation = '{situation}',
                priorite = '{priorite}',
                agent_active = '{agent}',
                score_criticite = {score_criticite},
                a_abandon_recent = {int(nb_abandons > 0)},
                a_review_neg_recente = {int(nb_neg > 0)},
                est_vip = {est_vip_bool}
            WHERE customer_id = {customer_id}
        """))
    else:
        db.execute(text(f"""
            INSERT INTO clients_ml (customer_id, recency, frequency, monetary,
                "RFM_score", segment_rfm, situation, priorite,
                agent_active, score_criticite, a_abandon_recent,
                a_review_neg_recente, est_vip, est_churn_risk,
                est_fidele, est_discount_hunter, est_acheteur_impulsif,
                pct_positif, pct_negatif)
            VALUES ({customer_id}, {recency}, {frequency}, {monetary},
                {rfm_score}, '{segment_rfm}', '{situation}', '{priorite}',
                '{agent}', {score_criticite},
                {int(nb_abandons > 0)}, {int(nb_neg > 0)}, {est_vip_bool},
                0, 0, 0, 0, 0.0, 0.0)
        """))
    db.commit()

    # 10. Mettre à jour total_spent
    db.execute(text(f"""
        UPDATE customers SET total_spent = {monetary}
        WHERE customer_id = {customer_id}
    """))
    db.commit()

    return {
        "message": "Profil ML recalculé ✅",
        "customer_id": customer_id,
        "recency": recency,
        "frequency": frequency,
        "monetary": round(monetary, 2),
        "rfm_score": rfm_score,
        "segment_rfm": segment_rfm,
        "cluster": cluster_nom,
        "situation": situation,
        "priorite": priorite,
        "agent": agent,
        "score_criticite": score_criticite
    }

@router.get("/profil/{customer_id}")
def get_profil_ml(customer_id: int, db: Session = Depends(get_db)):
    result = db.execute(text(f"""
        SELECT * FROM clients_ml WHERE customer_id = {customer_id}
    """)).fetchone()
    if not result:
        return {"message": "Pas encore de profil ML pour ce client"}
    return dict(result._mapping)