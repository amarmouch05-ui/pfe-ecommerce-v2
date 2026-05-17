# ============================================================
#  PROJET PFE — Analyse comportementale E-commerce
#  PHASE 1 : Exploration & Nettoyage des données
# ============================================================
# Ce script fait 3 grandes choses :
#   1. EXPLORER  : comprendre la structure de chaque table
#   2. DÉTECTER  : trouver tous les problèmes de qualité
#   3. NETTOYER  : corriger les problèmes et sauvegarder
# ============================================================

import pandas as pd       # manipulation de données (tableaux)
import numpy as np        # calculs numériques
import os                 # gestion des fichiers et dossiers

# ── Dossiers ────────────────────────────────────────────────
# Mets ici le chemin vers ton dossier contenant les CSV
DATA_DIR    = "data/"           # ← dossier où sont tes CSV
OUTPUT_DIR  = "outputs/"        # ← dossier où on sauvegarde les données nettoyées

os.makedirs(OUTPUT_DIR, exist_ok=True)   # crée le dossier si il n'existe pas


# ============================================================
#  ÉTAPE 1 — CHARGEMENT DE TOUS LES FICHIERS CSV
# ============================================================
# On charge tous les fichiers dans un dictionnaire Python.
# Un dictionnaire, c'est comme une boîte avec des étiquettes :
#   tables["customers"] → le tableau des clients
#   tables["orders"]    → le tableau des commandes

print("=" * 60)
print("ÉTAPE 1 — Chargement des fichiers CSV")
print("=" * 60)

tables = {}   # dictionnaire vide au départ

# Liste de tous les fichiers à charger
fichiers = [
    "customers", "orders", "order_items", "products",
    "categories", "payments", "sessions", "cart_events",
    "reviews", "returns_refunds", "shipping",
    "support_tickets", "wishlist", "promotions"
]

for nom in fichiers:
    chemin = os.path.join(DATA_DIR, f"{nom}.csv")
    tables[nom] = pd.read_csv(chemin)
    print(f"  ✓ {nom:20s} → {tables[nom].shape[0]:>7} lignes × {tables[nom].shape[1]} colonnes")

print()


# ============================================================
#  ÉTAPE 2 — EXPLORATION GÉNÉRALE (Vue d'ensemble)
# ============================================================
# Pour chaque table, on regarde :
#   - Combien de lignes et colonnes
#   - Combien de valeurs manquantes (nulls)
#   - Combien de doublons (lignes identiques)

print("=" * 60)
print("ÉTAPE 2 — Vue d'ensemble de la qualité des données")
print("=" * 60)
print(f"{'Table':<22} {'Lignes':>8} {'Colonnes':>9} {'Nulls':>7} {'Doublons':>10}")
print("-" * 60)

for nom, df in tables.items():
    nb_nulls = df.isnull().sum().sum()        # total de cases vides
    nb_dups  = df.duplicated().sum()          # lignes identiques
    print(f"  {nom:<20} {df.shape[0]:>8,} {df.shape[1]:>9} {nb_nulls:>7} {nb_dups:>10}")

print()


# ============================================================
#  ÉTAPE 3 — EXPLORATION DÉTAILLÉE TABLE PAR TABLE
# ============================================================

# ── 3.1 TABLE CUSTOMERS (clients) ───────────────────────────
print("=" * 60)
print("ÉTAPE 3.1 — Table CUSTOMERS")
print("=" * 60)

df_cust = tables["customers"].copy()

# .dtypes → type de chaque colonne (int, float, object=texte, etc.)
print("\nTypes de colonnes :")
print(df_cust.dtypes)

# .describe() → statistiques de base pour les colonnes numériques
# count=nb valeurs, mean=moyenne, std=écart-type, min, max...
print("\nStatistiques numériques :")
print(df_cust[["age", "loyalty_score", "total_spent",
               "avg_order_value", "churn_risk_score"]].describe().round(2))

# Valeurs uniques pour les colonnes catégorielles
print("\nValeurs uniques :")
for col in ["gender", "customer_segment", "membership_type", "device_type"]:
    print(f"  {col}: {df_cust[col].value_counts().to_dict()}")

print()

# ── 3.2 TABLE ORDERS (commandes) ────────────────────────────
print("=" * 60)
print("ÉTAPE 3.2 — Table ORDERS")
print("=" * 60)

df_ord = tables["orders"].copy()

print("\nNulls par colonne :")
nulls_ord = df_ord.isnull().sum()
print(nulls_ord[nulls_ord > 0])   # affiche seulement les colonnes avec des nulls

print("\nStatuts de commande :")
print(df_ord["order_status"].value_counts())

print("\nStatuts de paiement :")
print(df_ord["payment_status"].value_counts())

print("\nMontants (total_amount) :")
print(df_ord["total_amount"].describe().round(2))

print()

# ── 3.3 VÉRIFICATION DE L'INTÉGRITÉ RÉFÉRENTIELLE ───────────
# "Intégrité référentielle" = vérifier que les liens entre tables sont cohérents
# Exemple : chaque commande doit avoir un customer_id qui existe dans customers

print("=" * 60)
print("ÉTAPE 3.3 — Vérification des liens entre tables")
print("=" * 60)

# IDs clients valides
cust_ids  = set(df_cust["customer_id"])
prod_ids  = set(tables["products"]["product_id"])
order_ids = set(df_ord["order_id"])

# Commandes avec customer_id inconnu
orphans_orders = set(df_ord["customer_id"]) - cust_ids
print(f"  Commandes sans client correspondant  : {len(orphans_orders)}")

# order_items avec order_id inconnu
orphans_items = set(tables["order_items"]["order_id"]) - order_ids
print(f"  Lignes order_items sans commande     : {len(orphans_items)}")

# order_items avec product_id inconnu
orphans_prods = set(tables["order_items"]["product_id"]) - prod_ids
print(f"  Lignes order_items sans produit      : {len(orphans_prods)}")

# reviews avec customer_id inconnu
orphans_rev = set(tables["reviews"]["customer_id"]) - cust_ids
print(f"  Reviews sans client correspondant    : {len(orphans_rev)}")

print()


# ============================================================
#  ÉTAPE 4 — NETTOYAGE
# ============================================================

print("=" * 60)
print("ÉTAPE 4 — Nettoyage des données")
print("=" * 60)

# ── 4.1 CUSTOMERS — conversion des dates ────────────────────
# Les dates sont chargées comme du texte (object), on les convertit
# en vrai format datetime pour pouvoir calculer des durées

df_cust["registration_date"] = pd.to_datetime(df_cust["registration_date"])
df_cust["last_login_at"]     = pd.to_datetime(df_cust["last_login_at"])

# On crée une nouvelle colonne utile : ancienneté du client en jours
# pd.Timestamp.now() = la date d'aujourd'hui
df_cust["days_since_registration"] = (
    pd.Timestamp.now() - df_cust["registration_date"]
).dt.days

# On crée aussi : jours depuis la dernière connexion
df_cust["days_since_last_login"] = (
    pd.Timestamp.now() - df_cust["last_login_at"]
).dt.days

print("  ✓ CUSTOMERS : dates converties, nouvelles colonnes créées")

# ── 4.2 ORDERS — gestion des valeurs manquantes ─────────────
df_ord = tables["orders"].copy()

# promotion_id : NaN = pas de promotion utilisée → on remplace par 0
# fillna() remplace les NaN par la valeur qu'on indique
df_ord["promotion_id"] = df_ord["promotion_id"].fillna(0).astype(int)

# coupon_used : NaN = pas de coupon → on remplace par "NONE"
df_ord["coupon_used"] = df_ord["coupon_used"].fillna("NONE")

# Conversion des dates
for col in ["order_date", "estimated_delivery_date", "actual_delivery_date"]:
    df_ord[col] = pd.to_datetime(df_ord[col])

# Nouvelle colonne utile : délai de livraison réel en jours
df_ord["delivery_delay_days"] = (
    df_ord["actual_delivery_date"] - df_ord["estimated_delivery_date"]
).dt.days
# Si positif → livraison en retard ; si négatif → livraison en avance

print("  ✓ ORDERS : nulls gérés, dates converties, délai livraison calculé")

# ── 4.3 PRODUCTS — calcul de la marge ───────────────────────
df_prod = tables["products"].copy()

# Marge = prix de vente - coût de base
# C'est une information très utile pour l'analyse
df_prod["margin"] = df_prod["price"] - df_prod["base_cost"]
df_prod["margin_pct"] = (df_prod["margin"] / df_prod["price"] * 100).round(2)

# Conversion de la date de lancement
df_prod["launch_date"] = pd.to_datetime(df_prod["launch_date"])

print("  ✓ PRODUCTS : marge calculée, date convertie")

# ── 4.4 REVIEWS — nettoyage du texte ───────────────────────
df_rev = tables["reviews"].copy()

# Supprimer les espaces au début et à la fin du texte
df_rev["review_text"] = df_rev["review_text"].str.strip()

# Convertir la date
df_rev["review_date"] = pd.to_datetime(df_rev["review_date"])

# La colonne sentiment_label a déjà des valeurs → on vérifie leur distribution
print("\n  Distribution des sentiments (reviews) :")
print("  " + str(df_rev["sentiment_label"].value_counts().to_dict()))

print("  ✓ REVIEWS : texte nettoyé, date convertie")

# ── 4.5 SESSIONS & CART_EVENTS — dates ─────────────────────
df_sess = tables["sessions"].copy()
df_sess["start_time"] = pd.to_datetime(df_sess["start_time"])
df_sess["end_time"]   = pd.to_datetime(df_sess["end_time"])
print("  ✓ SESSIONS : dates converties")

df_cart = tables["cart_events"].copy()
df_cart["event_time"] = pd.to_datetime(df_cart["event_time"])
print("  ✓ CART_EVENTS : dates converties")

# ── 4.6 CATEGORIES — gestion des nulls ─────────────────────
df_cat = tables["categories"].copy()
# parent_category_id = NaN veut dire "catégorie principale" → on met 0
df_cat["parent_category_id"] = df_cat["parent_category_id"].fillna(0).astype(int)
print("  ✓ CATEGORIES : parent_category_id rempli (0 = catégorie racine)")

print()


# ============================================================
#  ÉTAPE 5 — RAPPORT FINAL & SAUVEGARDE
# ============================================================

print("=" * 60)
print("ÉTAPE 5 — Rapport final")
print("=" * 60)

# On résume les informations clés du dataset
print(f"""
  Dataset E-commerce — Résumé après nettoyage
  ─────────────────────────────────────────────
  👥 Clients         : {len(df_cust):,}
  📦 Commandes       : {len(df_ord):,}
  🛒 Lignes commande : {len(tables['order_items']):,}
  🏷️  Produits        : {len(df_prod):,}
  ⭐ Reviews         : {len(df_rev):,}
  🖥️  Sessions        : {len(df_sess):,}
  🛍️  Événements panier: {len(df_cart):,}

  Statuts commandes  : {df_ord['order_status'].value_counts().to_dict()}
  Statuts paiements  : {df_ord['payment_status'].value_counts().to_dict()}

  Chiffre d'affaires total : {df_ord['total_amount'].sum():,.2f} €
  Panier moyen             : {df_ord['total_amount'].mean():,.2f} €
  Taux de retour           : {(df_ord['order_status']=='Returned').mean()*100:.1f}%
""")

# ── Sauvegarde des données nettoyées ────────────────────────
print("  Sauvegarde des données nettoyées...")

df_cust.to_csv(os.path.join(OUTPUT_DIR, "customers_clean.csv"), index=False)
df_ord.to_csv(os.path.join(OUTPUT_DIR, "orders_clean.csv"), index=False)
df_prod.to_csv(os.path.join(OUTPUT_DIR, "products_clean.csv"), index=False)
df_rev.to_csv(os.path.join(OUTPUT_DIR, "reviews_clean.csv"), index=False)
df_sess.to_csv(os.path.join(OUTPUT_DIR, "sessions_clean.csv"), index=False)
df_cart.to_csv(os.path.join(OUTPUT_DIR, "cart_events_clean.csv"), index=False)
df_cat.to_csv(os.path.join(OUTPUT_DIR, "categories_clean.csv"), index=False)

# Les tables sans modifications majeures, on les copie telles quelles
for nom in ["order_items", "payments", "returns_refunds", "shipping",
            "support_tickets", "wishlist", "promotions"]:
    tables[nom].to_csv(os.path.join(OUTPUT_DIR, f"{nom}_clean.csv"), index=False)

print()
print("  ✅ Toutes les données nettoyées sont sauvegardées dans outputs/")
print()
print("=" * 60)
print("  PHASE 1 TERMINÉE — Prêt pour la Phase 2 (RFM + Feature Engineering)")
print("=" * 60)
