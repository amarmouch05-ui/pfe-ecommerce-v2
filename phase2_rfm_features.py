# ============================================================
#  PROJET PFE — Analyse comportementale E-commerce
#  PHASE 2 : Analyse RFM + Feature Engineering
# ============================================================
# Ce script fait 3 grandes choses :
#   1. ANALYSE RFM     : calculer Recency, Frequency, Monetary
#                        et attribuer un score 1-5 à chaque client
#   2. FEATURES COMPORTEMENTALES : créer ~15 variables qui décrivent
#                        le comportement de chaque client
#   3. TABLE FINALE    : fusionner tout en une seule table prête
#                        pour le Machine Learning (Phase 3)
# ============================================================

import pandas as pd
import numpy as np
import os

OUTPUT_DIR = "outputs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("PHASE 2 — RFM + Feature Engineering")
print("=" * 60)


# ============================================================
#  ÉTAPE 1 — CHARGEMENT DES DONNÉES NETTOYÉES (Phase 1)
# ============================================================
print("\nChargement des données nettoyées...")

customers   = pd.read_csv("outputs/customers_clean.csv",
                          parse_dates=["registration_date", "last_login_at"])
orders      = pd.read_csv("outputs/orders_clean.csv",
                          parse_dates=["order_date", "estimated_delivery_date",
                                       "actual_delivery_date"])
order_items = pd.read_csv("data/order_items.csv")
cart_events = pd.read_csv("outputs/cart_events_clean.csv",
                          parse_dates=["event_time"])
sessions    = pd.read_csv("outputs/sessions_clean.csv",
                          parse_dates=["start_time", "end_time"])
returns     = pd.read_csv("data/returns_refunds.csv")
reviews     = pd.read_csv("outputs/reviews_clean.csv",
                          parse_dates=["review_date"])
wishlist    = pd.read_csv("data/wishlist.csv")
support     = pd.read_csv("data/support_tickets.csv")

print("  ✓ Toutes les tables chargées")


# ============================================================
#  ÉTAPE 2 — ANALYSE RFM
# ============================================================
# On ne garde que les commandes "réussies" (livrées ou en cours)
# Les commandes annulées ne reflètent pas le vrai comportement d'achat

print("\n" + "=" * 60)
print("ÉTAPE 2 — Calcul du RFM")
print("=" * 60)

# Commandes valides = livrées ou en cours d'expédition
# On exclut : Cancelled (client a changé d'avis), Returned (client insatisfait)
orders_valides = orders[orders["order_status"].isin(["Delivered", "Shipped"])].copy()
print(f"  Commandes valides pour RFM : {len(orders_valides):,}")

# Date de référence = la date la plus récente dans notre dataset
# Toutes les durées (recency) seront calculées par rapport à cette date
reference_date = orders["order_date"].max()
print(f"  Date de référence : {reference_date.date()}")

# ── Calcul RFM ──────────────────────────────────────────────
# groupby("customer_id") → on regroupe toutes les commandes par client
# agg() → on applique une fonction différente à chaque colonne

rfm = orders_valides.groupby("customer_id").agg(
    # RECENCY : nombre de jours depuis la DERNIÈRE commande
    # .max() donne la date la plus récente, puis on calcule la différence
    recency   = ("order_date",    lambda x: (reference_date - x.max()).days),

    # FREQUENCY : nombre total de commandes
    frequency = ("order_id",      "count"),

    # MONETARY : somme totale dépensée
    monetary  = ("total_amount",  "sum")

).reset_index()   # reset_index() remet customer_id comme colonne normale

print(f"\n  Clients avec au moins 1 commande valide : {len(rfm):,}")
print("\n  Statistiques RFM :")
print(rfm[["recency", "frequency", "monetary"]].describe().round(1).to_string())


# ── Scoring RFM (1 à 5) ─────────────────────────────────────
# On divise chaque dimension en 5 groupes égaux (quintiles)
# pd.qcut() coupe automatiquement en 5 tranches avec le même nombre de clients

# RECENCY : score inversé !
#   - Petit recency (commandé récemment) = bon → score 5
#   - Grand recency (commandé il y a longtemps) = mauvais → score 1
#   C'est pourquoi on utilise labels=[5,4,3,2,1] et non [1,2,3,4,5]
rfm["R_score"] = pd.qcut(rfm["recency"],
                          q=5,
                          labels=[5, 4, 3, 2, 1],    # inversé !
                          duplicates="drop").astype(int)

# FREQUENCY : score normal
#   - Haute fréquence = bon → score 5
rfm["F_score"] = pd.qcut(rfm["frequency"],
                          q=5,
                          labels=[1, 2, 3, 4, 5],
                          duplicates="drop").astype(int)

# MONETARY : score normal
#   - Haut montant = bon → score 5
rfm["M_score"] = pd.qcut(rfm["monetary"],
                          q=5,
                          labels=[1, 2, 3, 4, 5],
                          duplicates="drop").astype(int)

# Score RFM combiné : simple moyenne des 3 scores → entre 1.0 et 5.0
rfm["RFM_score"] = (rfm["R_score"] + rfm["F_score"] + rfm["M_score"]) / 3

# Code RFM : concaténation des 3 scores → ex: "5-5-5" = client parfait
rfm["RFM_code"] = (rfm["R_score"].astype(str) + "-" +
                   rfm["F_score"].astype(str) + "-" +
                   rfm["M_score"].astype(str))

print("\n  Exemples de scores RFM :")
print(rfm[["customer_id","recency","frequency","monetary",
           "R_score","F_score","M_score","RFM_score"]].head(8).to_string(index=False))


# ── Segmentation basée sur le score RFM ─────────────────────
# On traduit le score numérique en segment compréhensible

def segmenter_rfm(row):
    """
    Règles de segmentation basées sur le score RFM.
    Ces règles sont des conventions standard en marketing.
    """
    r, f, m = row["R_score"], row["F_score"], row["M_score"]
    score   = row["RFM_score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"          # achète souvent, récemment, beaucoup
    elif r >= 3 and f >= 3 and m >= 3:
        return "Loyal"              # bon profil global
    elif r >= 4 and f <= 2:
        return "Nouveau_prometteur" # vient d'arriver, peu de commandes
    elif r <= 2 and f >= 3 and m >= 3:
        return "A_risque"           # achetait bien mais plus récemment
    elif r == 1 and f == 1:
        return "Perdu"              # n'a commandé qu'une fois, il y a longtemps
    elif m >= 4 and f <= 2:
        return "Gros_acheteur_rare" # dépense beaucoup mais rarement
    elif score >= 3:
        return "Potentiel"          # profil moyen à développer
    else:
        return "Hibernant"          # peu actif

rfm["segment_rfm"] = rfm.apply(segmenter_rfm, axis=1)

print("\n  Distribution des segments RFM :")
seg_counts = rfm["segment_rfm"].value_counts()
for seg, count in seg_counts.items():
    pct = count / len(rfm) * 100
    print(f"    {seg:<25} : {count:>5} clients ({pct:.1f}%)")


# ============================================================
#  ÉTAPE 3 — FEATURE ENGINEERING COMPORTEMENTAL
# ============================================================
# On va créer ~15 variables supplémentaires qui capturent
# des comportements spécifiques impossibles à voir dans le RFM seul
# Chaque variable sera une colonne dans notre table finale

print("\n" + "=" * 60)
print("ÉTAPE 3 — Feature Engineering comportemental")
print("=" * 60)

# On commence avec la base RFM, on va y ajouter des colonnes
features = rfm.copy()


# ── FEATURE 1 : Taux de retour ───────────────────────────────
# Un client qui retourne souvent ses produits = insatisfait
# On joint orders avec returns pour savoir quels orders ont été retournés

orders_avec_retours = orders.merge(
    returns[["order_id"]].assign(a_retourne=1),   # on crée une colonne booléenne
    on="order_id",
    how="left"
)
orders_avec_retours["a_retourne"] = orders_avec_retours["a_retourne"].fillna(0)

taux_retour = orders_avec_retours.groupby("customer_id").agg(
    nb_commandes_total = ("order_id",     "count"),
    nb_retours         = ("a_retourne",   "sum")
).reset_index()
taux_retour["taux_retour"] = (taux_retour["nb_retours"] /
                               taux_retour["nb_commandes_total"]).round(3)

features = features.merge(
    taux_retour[["customer_id", "taux_retour"]],
    on="customer_id", how="left"
)
features["taux_retour"] = features["taux_retour"].fillna(0)
print("  ✓ Feature 1 : taux_retour")


# ── FEATURE 2 : Taux d'utilisation de coupons (discount hunters) ──
# Les "chasseurs de promotions" n'achètent qu'avec des coupons
# Ce comportement est important à détecter pour adapter les offres

coupon_stats = orders.groupby("customer_id").apply(
    lambda x: (x["coupon_used"] != "NONE").sum() / len(x)
).reset_index()
coupon_stats.columns = ["customer_id", "coupon_usage_rate"]

features = features.merge(coupon_stats, on="customer_id", how="left")
features["coupon_usage_rate"] = features["coupon_usage_rate"].fillna(0).round(3)
print("  ✓ Feature 2 : coupon_usage_rate (chasseurs de promos)")


# ── FEATURE 3 : Taux d'abandon de panier ────────────────────
# Un client qui ajoute souvent au panier mais n'achète pas → hésitant

total_add      = cart_events[cart_events["event_type"] == "add_to_cart"]\
                     .groupby("customer_id")["event_id"].count().rename("nb_add")
total_abandon  = cart_events[cart_events["event_type"] == "abandoned"]\
                     .groupby("customer_id")["event_id"].count().rename("nb_abandon")

panier = pd.concat([total_add, total_abandon], axis=1).fillna(0).reset_index()
panier["taux_abandon_panier"] = (
    panier["nb_abandon"] / panier["nb_add"].replace(0, 1)   # évite division par zéro
).round(3)

features = features.merge(
    panier[["customer_id", "taux_abandon_panier"]],
    on="customer_id", how="left"
)
features["taux_abandon_panier"] = features["taux_abandon_panier"].fillna(0)
print("  ✓ Feature 3 : taux_abandon_panier")


# ── FEATURE 4 : Durée moyenne de session ────────────────────
# Un client qui passe beaucoup de temps → très engagé avec le site

session_stats = sessions.groupby("customer_id").agg(
    duree_session_moyenne = ("duration_seconds", "mean"),
    nb_sessions           = ("session_id",       "count"),
    pages_par_session     = ("pages_visited",    "mean")
).reset_index().round(1)

features = features.merge(session_stats, on="customer_id", how="left")
features["duree_session_moyenne"] = features["duree_session_moyenne"].fillna(0)
features["nb_sessions"]           = features["nb_sessions"].fillna(0)
features["pages_par_session"]     = features["pages_par_session"].fillna(0)
print("  ✓ Features 4-6 : duree_session_moyenne, nb_sessions, pages_par_session")


# ── FEATURE 7 : Panier moyen par commande ───────────────────
# Différent de monetary ! Monetary = total dépensé sur toute la vie
# Ici : montant MOYEN par commande → détecte les gros achats ponctuels

panier_moyen = orders_valides.groupby("customer_id")["total_amount"].mean()\
                              .reset_index().rename(columns={"total_amount": "panier_moyen"})
panier_moyen["panier_moyen"] = panier_moyen["panier_moyen"].round(2)

features = features.merge(panier_moyen, on="customer_id", how="left")
print("  ✓ Feature 7 : panier_moyen")


# ── FEATURE 8 : Nombre de produits différents achetés ───────
# Un client qui achète beaucoup de catégories différentes = plus fidèle

diversite = orders_valides.merge(order_items, on="order_id")\
                           .groupby("customer_id")["product_id"]\
                           .nunique().reset_index()\
                           .rename(columns={"product_id": "nb_produits_distincts"})

features = features.merge(diversite, on="customer_id", how="left")
features["nb_produits_distincts"] = features["nb_produits_distincts"].fillna(0)
print("  ✓ Feature 8 : nb_produits_distincts")


# ── FEATURE 9 : Note moyenne donnée dans les reviews ────────
# Un client qui donne de bonnes notes = satisfait

note_moyenne = reviews.groupby("customer_id")["rating"].mean()\
                       .reset_index().rename(columns={"rating": "note_moyenne_donnee"})
note_moyenne["note_moyenne_donnee"] = note_moyenne["note_moyenne_donnee"].round(2)

features = features.merge(note_moyenne, on="customer_id", how="left")
# fillna avec 3 (note neutre) pour les clients sans review
features["note_moyenne_donnee"] = features["note_moyenne_donnee"].fillna(3.0)
print("  ✓ Feature 9 : note_moyenne_donnee")


# ── FEATURE 10 : A contacté le support ? ───────────────────
# Un client qui contacte souvent le support = potentiellement insatisfait

support_stats = support.groupby("customer_id")["ticket_id"].count()\
                        .reset_index().rename(columns={"ticket_id": "nb_tickets_support"})

features = features.merge(support_stats, on="customer_id", how="left")
features["nb_tickets_support"] = features["nb_tickets_support"].fillna(0).astype(int)
print("  ✓ Feature 10 : nb_tickets_support")


# ── FEATURE 11 : Nombre de produits en wishlist ─────────────
# Un client avec beaucoup de wishlist mais peu d'achats = indécis

wishlist_counts = wishlist.groupby("customer_id")["product_id"].count()\
                           .reset_index().rename(columns={"product_id": "nb_wishlist"})

features = features.merge(wishlist_counts, on="customer_id", how="left")
features["nb_wishlist"] = features["nb_wishlist"].fillna(0).astype(int)
print("  ✓ Feature 11 : nb_wishlist")


# ── FEATURE 12 : Nombre de jours depuis inscription ─────────
# Ancienneté du client — les anciens clients fidèles sont différents
# des nouveaux clients avec le même score RFM

features = features.merge(
    customers[["customer_id", "days_since_registration", "days_since_last_login",
               "loyalty_score", "churn_risk_score", "age", "membership_type",
               "customer_segment", "device_type"]],
    on="customer_id", how="left"
)
print("  ✓ Features 12-19 : ancienneté, loyalty_score, churn_risk, age, etc.")


# ── FEATURE 20 : Ratio wishlist/achats ─────────────────────
# Si un client a 20 produits en wishlist mais n'achète jamais → potentiel non converti

features["ratio_wishlist_achats"] = (
    features["nb_wishlist"] / features["frequency"].replace(0, 1)
).round(2)
print("  ✓ Feature 20 : ratio_wishlist_achats")


# ── FEATURE 21 : Délai moyen de livraison (expérience reçue) ─
# Un client qui reçoit souvent ses colis en retard peut churner

delai_moyen = orders_valides.groupby("customer_id")["delivery_delay_days"]\
                              .mean().reset_index()\
                              .rename(columns={"delivery_delay_days": "delai_livraison_moyen"})
delai_moyen["delai_livraison_moyen"] = delai_moyen["delai_livraison_moyen"].round(1)

features = features.merge(delai_moyen, on="customer_id", how="left")
features["delai_livraison_moyen"] = features["delai_livraison_moyen"].fillna(0)
print("  ✓ Feature 21 : delai_livraison_moyen")


# ============================================================
#  ÉTAPE 4 — DÉTECTION DES PROFILS COMPORTEMENTAUX
# ============================================================
# On va créer des étiquettes booléennes (Vrai/Faux) pour
# des comportements spécifiques qu'on veut détecter

print("\n" + "=" * 60)
print("ÉTAPE 4 — Détection des profils comportementaux")
print("=" * 60)

# Client VIP : gros dépenseur + fidèle
features["est_vip"] = (
    (features["monetary"] > features["monetary"].quantile(0.80)) &
    (features["frequency"] >= 4)
).astype(int)

# Client inactif : n'a pas commandé depuis longtemps
features["est_inactif"] = (
    features["recency"] > 180    # plus de 6 mois sans commande
).astype(int)

# Risque de churn : inactif + score RFM faible + loyalty faible
features["est_churn_risk"] = (
    (features["recency"] > 90) &
    (features["RFM_score"] < 2.5) &
    (features["loyalty_score"] < 300)
).astype(int)

# Acheteur impulsif : panier élevé + fréquence faible
# → achète rarement mais dépense beaucoup quand il le fait
features["est_acheteur_impulsif"] = (
    (features["panier_moyen"] > features["panier_moyen"].quantile(0.75)) &
    (features["frequency"] <= 2)
).astype(int)

# Chasseur de promos : utilise des coupons dans plus de 60% des commandes
features["est_discount_hunter"] = (
    features["coupon_usage_rate"] > 0.60
).astype(int)

# Client fidèle : commande régulièrement depuis longtemps
features["est_fidele"] = (
    (features["frequency"] >= 5) &
    (features["days_since_registration"] > 180) &
    (features["recency"] < 60)
).astype(int)

# Résumé des profils détectés
print("\n  Profils détectés :")
profils = ["est_vip", "est_inactif", "est_churn_risk",
           "est_acheteur_impulsif", "est_discount_hunter", "est_fidele"]
for p in profils:
    n = features[p].sum()
    pct = n / len(features) * 100
    print(f"    {p:<25} : {n:>5} clients ({pct:.1f}%)")


# ============================================================
#  ÉTAPE 5 — RÉSUMÉ & SAUVEGARDE
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 5 — Table finale et sauvegarde")
print("=" * 60)

# Afficher les colonnes finales
print(f"\n  Nombre total de features créées : {len(features.columns)}")
print("\n  Colonnes disponibles :")
for i, col in enumerate(features.columns, 1):
    print(f"    {i:>2}. {col}")

# Quelques statistiques finales utiles
print(f"\n  Clients analysés     : {len(features):,}")
print(f"  Clients VIP          : {features['est_vip'].sum():,}")
print(f"  Clients à risque     : {features['est_churn_risk'].sum():,}")
print(f"  Discount hunters     : {features['est_discount_hunter'].sum():,}")
print(f"  RFM score moyen      : {features['RFM_score'].mean():.2f} / 5")

# Sauvegarde
output_path = os.path.join(OUTPUT_DIR, "features_comportementales.csv")
features.to_csv(output_path, index=False)
print(f"\n  ✅ Table sauvegardée → {output_path}")

print("\n" + "=" * 60)
print("  PHASE 2 TERMINÉE — Prêt pour la Phase 3 (Clustering ML)")
print("=" * 60)
