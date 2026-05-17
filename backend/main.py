from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import clients, produits, commandes, analytics, auth, panier, reviews_new, ml_realtime

app = FastAPI(
    title="PFE E-commerce API",
    description="API Backend pour le système d'analyse comportementale e-commerce",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers existants
app.include_router(clients.router,   prefix="/clients",   tags=["Clients"])
app.include_router(produits.router,  prefix="/produits",  tags=["Produits"])
app.include_router(commandes.router, prefix="/commandes", tags=["Commandes"])
app.include_router(analytics.router, prefix="/analytics", tags=["Analytics"])

# Nouveaux routers
app.include_router(auth.router,        prefix="/auth",    tags=["Authentification"])
app.include_router(panier.router,      prefix="/panier",  tags=["Panier"])
app.include_router(reviews_new.router, prefix="/reviews", tags=["Reviews"])
app.include_router(ml_realtime.router, prefix="/ml",      tags=["ML Temps Réel"])

@app.get("/")
def root():
    return {
        "message": "PFE E-commerce API V2 🚀",
        "status": "online",
        "docs": "/docs"
    }

@app.get("/health")
def health():
    return {"status": "ok"}

from apscheduler.schedulers.background import BackgroundScheduler
from database import SessionLocal
from utils.ml_utils import recalcul_automatique

def recalcul_tous_les_clients():
    """Recalcule le profil ML de tous les clients actifs toutes les heures"""
    db = SessionLocal()
    try:
        from sqlalchemy import text
        clients = db.execute(text("""
            SELECT DISTINCT customer_id FROM orders
            WHERE order_date::timestamp >= NOW() - INTERVAL '90 days'
        """)).fetchall()
        for client in clients:
            recalcul_automatique(client.customer_id, db)
        print(f"✅ Recalcul ML terminé pour {len(clients)} clients")
    except Exception as e:
        print(f"❌ Erreur recalcul : {e}")
    finally:
        db.close()

# Lancer le scheduler
scheduler = BackgroundScheduler()
scheduler.add_job(recalcul_tous_les_clients, 'interval', hours=1)
scheduler.start()