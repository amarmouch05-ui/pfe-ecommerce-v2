import pandas as pd
from sqlalchemy import create_engine, text
import os

DB_URL = "postgresql://postgres:root@localhost:5432/pfe_ecommerce"
engine = create_engine(DB_URL)

OUTPUTS = r"C:\Users\amarm\Desktop\PFE\outputs"

def importer(nom_fichier, nom_table):
    chemin = os.path.join(OUTPUTS, nom_fichier)
    print(f"\n📂 Import {nom_fichier} → table '{nom_table}'...")
    try:
        df = pd.read_csv(chemin, low_memory=False)
        # Supprimer la table avec CASCADE avant de la recréer
        with engine.connect() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{nom_table}" CASCADE'))
            conn.commit()
        df.to_sql(nom_table, engine, if_exists="replace", index=False)
        print(f"   ✅ {len(df)} lignes importées")
    except Exception as e:
        print(f"   ❌ Erreur : {e}")

print("=" * 55)
print("   IMPORTATION DES DONNÉES VERS POSTGRESQL")
print("=" * 55)

importer("categories_clean.csv",           "categories")
importer("promotions_clean.csv",           "promotions")
importer("customers_clean.csv",            "customers")
importer("products_clean.csv",             "products")
importer("orders_clean.csv",               "orders")
importer("order_items_clean.csv",          "order_items")
importer("payments_clean.csv",             "payments")
importer("sessions_clean.csv",             "sessions")
importer("cart_events_clean.csv",          "cart_events")
importer("reviews_avec_sentiments.csv",    "reviews")
importer("returns_refunds_clean.csv",      "returns_refunds")
importer("shipping_clean.csv",             "shipping")
importer("support_tickets_clean.csv",      "support_tickets")
importer("wishlist_clean.csv",             "wishlist")
importer("rapport_agents.csv",             "clients_ml")

print("\n" + "=" * 55)
print("   VÉRIFICATION FINALE")
print("=" * 55)

tables = [
    "categories", "promotions", "customers", "products",
    "orders", "order_items", "payments", "sessions",
    "cart_events", "reviews", "returns_refunds", "shipping",
    "support_tickets", "wishlist", "clients_ml"
]

with engine.connect() as conn:
    for table in tables:
        result = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"'))
        count = result.scalar()
        print(f"   📊 {table:<25} → {count:>8} lignes")

print("\n✅ IMPORTATION TERMINÉE !")