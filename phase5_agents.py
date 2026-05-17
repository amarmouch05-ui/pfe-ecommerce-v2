# ============================================================
#  PROJET PFE — Analyse comportementale E-commerce
#  PHASE 5 : Détection de situations & Activation des Agents IA
# ============================================================
# Ce script est le CERVEAU du projet. Il combine tout ce qu'on
# a calculé dans les phases 1-4 pour :
#
#   1. DÉTECTER   : identifier la situation de chaque client
#                   parmi 7 situations critiques
#   2. PRIORISER  : attribuer une priorité (Urgente/Haute/Normale)
#   3. ACTIVER    : choisir le bon agent IA pour chaque situation
#   4. GÉNÉRER    : créer un message personnalisé pour chaque client
#   5. RÉSUMER    : produire un rapport complet pour le dashboard
#
# LOGIQUE GÉNÉRALE :
#   Pour chaque client → on évalue des règles → si une règle
#   est vraie → on active l'agent correspondant → on génère une action
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "outputs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
#  ÉTAPE 1 — CHARGEMENT DE TOUTES LES DONNÉES
# ============================================================
print("=" * 60)
print("PHASE 5 — Détection & Activation des Agents IA")
print("=" * 60)

# Table principale : clients enrichis (Phase 4)
# Contient : RFM + features comportementales + clusters + sentiments NLP
df = pd.read_csv("outputs/clients_enrichis_nlp.csv")

# Données brutes supplémentaires pour la détection
customers   = pd.read_csv("outputs/customers_clean.csv")
cart_events = pd.read_csv("outputs/cart_events_clean.csv",
                           parse_dates=["event_time"])
orders      = pd.read_csv("outputs/orders_clean.csv",
                           parse_dates=["order_date"])
reviews     = pd.read_csv("outputs/reviews_avec_sentiments.csv")

print(f"\n  Clients à analyser : {len(df):,}")
print(f"  Colonnes disponibles : {len(df.columns)}")


# ============================================================
#  ÉTAPE 2 — PRÉPARATION DES SIGNAUX COMPLÉMENTAIRES
# ============================================================
# On enrichit notre table avec des signaux qu'on ne peut calculer
# qu'avec les données brutes (pas dans les features de la Phase 2)

print("\n" + "=" * 60)
print("ÉTAPE 2 — Enrichissement des signaux")
print("=" * 60)

# ── Signal 1 : abandon de panier RÉCENT ─────────────────────
# "Récent" = dans les 30 derniers jours par rapport à la date max du dataset
date_max = cart_events["event_time"].max()
date_cutoff_panier = date_max - pd.Timedelta(days=30)

abandons_recents = (
    cart_events[
        (cart_events["event_type"] == "abandoned") &
        (cart_events["event_time"] >= date_cutoff_panier)
    ]
    .groupby("customer_id")["event_id"].count()
    .reset_index()
    .rename(columns={"event_id": "nb_abandons_recents"})
)

df = df.merge(abandons_recents, on="customer_id", how="left")
df["nb_abandons_recents"] = df["nb_abandons_recents"].fillna(0).astype(int)
df["a_abandon_recent"] = (df["nb_abandons_recents"] > 0).astype(int)

print(f"  ✓ Clients avec abandon panier récent (30j) : "
      f"{df['a_abandon_recent'].sum():,}")

# ── Signal 2 : dernière review négative récente ─────────────
date_cutoff_review = date_max - pd.Timedelta(days=60)
revs = pd.to_datetime(reviews["review_date"])
reviews_recentes_negatives = (
    reviews[
        (revs >= date_cutoff_review) &
        (reviews["sentiment_predit"] == "Negative") &
        (reviews["rating"] <= 2)
    ]
    .groupby("customer_id")["review_id"].count()
    .reset_index()
    .rename(columns={"review_id": "nb_reviews_neg_recentes"})
)

df = df.merge(reviews_recentes_negatives, on="customer_id", how="left")
df["nb_reviews_neg_recentes"] = df["nb_reviews_neg_recentes"].fillna(0).astype(int)
df["a_review_neg_recente"] = (df["nb_reviews_neg_recentes"] > 0).astype(int)

print(f"  ✓ Clients avec review négative récente (60j) : "
      f"{df['a_review_neg_recente'].sum():,}")

# ── Signal 3 : infos clients (prénom, email) ────────────────
df = df.merge(
    customers[["customer_id", "first_name", "email",
               "membership_type", "preferred_category_id"]],
    on="customer_id", how="left"
)
print("  ✓ Infos clients ajoutées (prénom, email, membership)")


# ============================================================
#  ÉTAPE 3 — MOTEUR DE DÉTECTION DES SITUATIONS
# ============================================================
# On va créer une fonction qui, pour chaque client, détermine :
#   - sa situation principale (la plus prioritaire)
#   - la priorité de l'action
#   - l'agent à activer
#   - un score de criticité (pour trier les clients)

print("\n" + "=" * 60)
print("ÉTAPE 3 — Moteur de détection")
print("=" * 60)

def detecter_situation(row):
    """
    Analyse un client et retourne sa situation, priorité et agent.

    LOGIQUE : on évalue les situations dans l'ordre de priorité.
    Dès qu'une situation est détectée, on s'arrête (une situation par client).
    L'ordre est important : les situations urgentes passent en premier.

    Paramètres d'entrée (colonnes de notre dataframe) :
    - est_churn_risk      : 1 si risque de churn détecté (Phase 2)
    - a_review_neg_recente: 1 si review négative récente (Phase 5)
    - est_vip             : 1 si client VIP
    - recency             : jours depuis dernière commande
    - a_abandon_recent    : 1 si panier abandonné dans les 30j
    - est_inactif         : 1 si inactif (>180j)
    - est_fidele          : 1 si client fidèle
    - est_discount_hunter : 1 si utilise souvent des coupons
    - est_acheteur_impulsif: 1 si achète rarement mais beaucoup
    - pct_negatif         : % de reviews négatives (0 à 1)
    - RFM_score           : score RFM global (1 à 5)

    Retourne : dictionnaire avec situation, priorité, agent, score
    """

    # ── SITUATION 1 : CHURN RISK URGENT ────────────────────
    # Client qui va partir + sentiment négatif = double signal critique
    # C'est la situation la plus urgente → priorité maximale
    if row["est_churn_risk"] == 1 and row["a_review_neg_recente"] == 1:
        return {
            "situation"   : "Churn_imminent",
            "priorite"    : "Urgente",
            "agent"       : "Agent_relance_churn",
            "score_criticite": 100,
            "description" : f"Client inactif depuis {row['recency']:.0f}j avec review très négative récente"
        }

    # ── SITUATION 2 : VIP INACTIF ───────────────────────────
    # Un client VIP qui ne commande plus = perte de revenus importante
    # On le traite avant même le churn normal car sa valeur est élevée
    if row["est_vip"] == 1 and row["recency"] > 60:
        return {
            "situation"   : "VIP_inactif",
            "priorite"    : "Urgente",
            "agent"       : "Agent_VIP_premium",
            "score_criticite": 95,
            "description" : f"Client VIP sans commande depuis {row['recency']:.0f}j (monetary={row['monetary']:,.0f}€)"
        }

    # ── SITUATION 3 : CHURN RISK (sans signal NLP) ─────────
    # Risque de départ détecté par les patterns comportementaux seuls
    if row["est_churn_risk"] == 1:
        return {
            "situation"   : "Churn_risk",
            "priorite"    : "Haute",
            "agent"       : "Agent_relance_churn",
            "score_criticite": 85,
            "description" : f"Score RFM={row['RFM_score']:.1f}, inactif {row['recency']:.0f}j, loyalty={row['loyalty_score']:.0f}"
        }

    # ── SITUATION 4 : PANIER ABANDONNÉ RÉCENT ──────────────
    # Le client a failli acheter mais s'est arrêté
    # Fenêtre d'opportunité courte → action rapide nécessaire
    if row["a_abandon_recent"] == 1:
        return {
            "situation"   : "Panier_abandonne",
            "priorite"    : "Haute",
            "agent"       : "Agent_panier_abandonne",
            "score_criticite": 80,
            "description" : f"{row['nb_abandons_recents']:.0f} panier(s) abandonné(s) dans les 30 derniers jours"
        }

    # ── SITUATION 5 : CLIENT INSATISFAIT ───────────────────
    # Sentiment très négatif = risque de mauvais bouche-à-oreille
    if row["a_review_neg_recente"] == 1 and row["pct_negatif"] > 0.5:
        return {
            "situation"   : "Client_insatisfait",
            "priorite"    : "Haute",
            "agent"       : "Agent_support_qualite",
            "score_criticite": 75,
            "description" : f"{row['pct_negatif']*100:.0f}% de reviews négatives, note moyenne récente très basse"
        }

    # ── SITUATION 6 : CLIENT FIDÈLE À RÉCOMPENSER ──────────
    # Les clients fidèles satisfaits doivent être récompensés
    # pour renforcer leur attachement à la marque
    if row["est_fidele"] == 1 and row["pct_positif"] > 0.5:
        return {
            "situation"   : "Client_fidele_satisfait",
            "priorite"    : "Normale",
            "agent"       : "Agent_fidelisation",
            "score_criticite": 60,
            "description" : f"{row['frequency']:.0f} commandes, {row['pct_positif']*100:.0f}% reviews positives"
        }

    # ── SITUATION 7 : DISCOUNT HUNTER ──────────────────────
    # Client qui n'achète qu'avec des promos
    # → lui proposer une offre adaptée avant qu'il parte chez un concurrent
    if row["est_discount_hunter"] == 1 and row["recency"] < 90:
        return {
            "situation"   : "Discount_hunter_actif",
            "priorite"    : "Normale",
            "agent"       : "Agent_promotion_ciblee",
            "score_criticite": 50,
            "description" : f"Coupon usage={row['coupon_usage_rate']*100:.0f}%, encore actif"
        }

    # ── SITUATION 8 : ACHETEUR IMPULSIF ────────────────────
    # Gros panier mais rare → l'inciter à revenir
    if row["est_acheteur_impulsif"] == 1:
        return {
            "situation"   : "Acheteur_impulsif",
            "priorite"    : "Normale",
            "agent"       : "Agent_promotion_ciblee",
            "score_criticite": 45,
            "description" : f"Panier moyen={row['panier_moyen']:,.0f}€ mais seulement {row['frequency']:.0f} commandes"
        }

    # ── SITUATION DEFAULT : Pas de situation critique ───────
    return {
        "situation"      : "Suivi_standard",
        "priorite"       : "Normale",
        "agent"          : "Aucun_agent",
        "score_criticite": 10,
        "description"    : "Comportement normal, pas d'action immédiate nécessaire"
    }


# Appliquer la détection sur tous les clients
print("\n  Application du moteur de détection...")
resultats = df.apply(detecter_situation, axis=1)

# Extraire les 4 colonnes du dictionnaire retourné
df["situation"]       = [r["situation"]       for r in resultats]
df["priorite"]        = [r["priorite"]        for r in resultats]
df["agent_active"]    = [r["agent"]           for r in resultats]
df["score_criticite"] = [r["score_criticite"] for r in resultats]
df["description"]     = [r["description"]     for r in resultats]

print("  ✓ Détection terminée pour tous les clients")


# ============================================================
#  ÉTAPE 4 — GÉNÉRATION DES MESSAGES PERSONNALISÉS
# ============================================================
# Pour chaque client, on génère un message d'action adapté
# à sa situation et à son profil. C'est ce que l'agent enverrait.

print("\n" + "=" * 60)
print("ÉTAPE 4 — Génération des messages personnalisés")
print("=" * 60)

def generer_message(row):
    """
    Génère un message d'action personnalisé selon la situation du client.
    En production, ce message serait envoyé par l'agent via email/SMS/notification.
    """
    prenom = str(row.get("first_name", "Client"))
    sit    = row["situation"]

    # Choisir le bon membership pour l'offre
    membership = str(row.get("membership_type", "Basic"))
    if membership == "Basic":
        upgrade = "Silver"
    elif membership == "Silver":
        upgrade = "Gold"
    elif membership == "Gold":
        upgrade = "Platinum"
    else:
        upgrade = "Premium"

    # Montant de la remise selon la valeur du client
    if row["monetary"] > 30000:
        remise = "20%"
    elif row["monetary"] > 15000:
        remise = "15%"
    else:
        remise = "10%"

    if sit == "Churn_imminent":
        return (f"Bonjour {prenom}, vous nous manquez ! "
                f"Votre dernière commande date de {row['recency']:.0f} jours. "
                f"En tant que client fidèle, nous vous offrons {remise} sur votre "
                f"prochaine commande — offre valable 7 jours uniquement.")

    elif sit == "VIP_inactif":
        return (f"Cher(e) {prenom}, client {membership} privilégié, "
                f"nous avons des nouveautés exclusives qui vous correspondent. "
                f"Bénéficiez d'un accès prioritaire et de {remise} de remise "
                f"sur votre prochaine commande. Votre conseiller personnel vous attend.")

    elif sit == "Churn_risk":
        return (f"Bonjour {prenom}, cela fait {row['recency']:.0f} jours "
                f"que vous n'avez pas commandé. Nous avons de nouvelles offres "
                f"pour vous — revenez découvrir {remise} de remise sur vos catégories préférées.")

    elif sit == "Panier_abandonne":
        return (f"Bonjour {prenom}, vous avez oublié des articles dans votre panier ! "
                f"Ils sont toujours disponibles. Finalisez votre commande maintenant "
                f"et bénéficiez de la livraison gratuite offerte.")

    elif sit == "Client_insatisfait":
        return (f"Bonjour {prenom}, votre satisfaction est notre priorité. "
                f"Suite à votre retour récent, notre équipe souhaite vous contacter "
                f"pour comprendre votre expérience et vous proposer une solution adaptée.")

    elif sit == "Client_fidele_satisfait":
        return (f"Merci {prenom} pour votre fidélité exceptionnelle ! "
                f"Avec {row['frequency']:.0f} commandes chez nous, vous méritez "
                f"un statut {upgrade}. Profitez de vos nouveaux avantages exclusifs dès aujourd'hui.")

    elif sit == "Discount_hunter_actif":
        return (f"Bonne nouvelle {prenom} ! Offre personnalisée pour vous : "
                f"{remise} de remise sur votre sélection préférée, "
                f"valable ce week-end seulement. Ne la manquez pas !")

    elif sit == "Acheteur_impulsif":
        return (f"Bonjour {prenom}, nous avons sélectionné des produits "
                f"correspondant à vos achats précédents. "
                f"Des offres limitées vous attendent — découvrez-les maintenant.")

    else:
        return "Suivi standard — aucune action immédiate nécessaire."

df["message_agent"] = df.apply(generer_message, axis=1)
print("  ✓ Messages personnalisés générés pour tous les clients")


# ============================================================
#  ÉTAPE 5 — STATISTIQUES ET RÉSUMÉ
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 5 — Résumé des situations détectées")
print("=" * 60)

# Distribution des situations
print("\n  Situations détectées :")
sit_counts = df["situation"].value_counts()
for sit, count in sit_counts.items():
    pct   = count / len(df) * 100
    agent = df[df["situation"] == sit]["agent_active"].iloc[0]
    print(f"  {sit:<35} : {count:>5} clients ({pct:>4.1f}%) → {agent}")

# Distribution par priorité
print("\n  Répartition par priorité :")
for prio in ["Urgente", "Haute", "Normale"]:
    n   = (df["priorite"] == prio).sum()
    pct = n / len(df) * 100
    bar = "█" * int(pct / 2)
    print(f"  {prio:<10} : {n:>5} clients ({pct:>4.1f}%)  {bar}")

# Agents activés
print("\n  Agents activés :")
agent_counts = df["agent_active"].value_counts()
for agent, count in agent_counts.items():
    print(f"  {agent:<35} : {count:>5} clients")

# Revenue à risque (clients churn × monetary moyen)
churn_clients = df[df["situation"].isin(["Churn_imminent", "Churn_risk", "VIP_inactif"])]
revenue_risque = churn_clients["monetary"].sum()
print(f"\n  ⚠️  Revenue à risque (clients churn + VIP inactifs) : {revenue_risque:,.0f} €")

# Opportunité (clients fidèles + discount hunters)
opp_clients = df[df["situation"].isin(["Client_fidele_satisfait", "Discount_hunter_actif"])]
revenue_opp = opp_clients["monetary"].sum()
print(f"  💡 Revenue à développer (fidèles + hunters)       : {revenue_opp:,.0f} €")


# ============================================================
#  ÉTAPE 6 — GRAPHIQUES
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 6 — Graphiques")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# ── Graphique 1 : Situations par nombre de clients ──────────
sit_plot = sit_counts[sit_counts.index != "Suivi_standard"]  # on exclut le standard
couleurs_sit = ["#D85A30","#D85A30","#F2A623","#F2A623","#F2A623","#1D9E75","#1D9E75","#534AB7"]

axes[0].barh(sit_plot.index[::-1], sit_plot.values[::-1],
             color=couleurs_sit[:len(sit_plot)], edgecolor="white")
axes[0].set_title("Situations détectées")
axes[0].set_xlabel("Nombre de clients")
axes[0].axvline(x=0, color="gray", linewidth=0.5)
for i, (val, label) in enumerate(zip(sit_plot.values[::-1], sit_plot.index[::-1])):
    axes[0].text(val + 5, i, str(val), va="center", fontsize=9)

# ── Graphique 2 : Priorités ──────────────────────────────────
prios   = ["Urgente", "Haute", "Normale"]
counts  = [df[df["priorite"] == p].shape[0] for p in prios]
couleurs_prios = ["#D85A30", "#F2A623", "#1D9E75"]

wedges, texts, autotexts = axes[1].pie(
    counts, labels=prios, colors=couleurs_prios,
    autopct="%1.1f%%", startangle=90,
    textprops={"fontsize": 11}
)
axes[1].set_title("Répartition par priorité")

# ── Graphique 3 : Revenue à risque vs opportunité ───────────
categories = ["Revenue\nà risque\n(churn+VIP)", "Revenue\nà développer\n(fidèles+hunters)"]
valeurs    = [revenue_risque / 1e6, revenue_opp / 1e6]
barres     = axes[2].bar(categories, valeurs,
                          color=["#D85A30", "#1D9E75"], edgecolor="white")
axes[2].set_title("Revenue enjeux (millions €)")
axes[2].set_ylabel("Millions €")
for bar, val in zip(barres, valeurs):
    axes[2].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.1,
                 f"{val:.1f}M€", ha="center", fontsize=11, fontweight="bold")

plt.suptitle("Phase 5 — Détection des situations & Activation des agents",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "agents_situations.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Graphique → outputs/agents_situations.png")


# ============================================================
#  ÉTAPE 7 — SAUVEGARDE DU RAPPORT FINAL
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 7 — Sauvegarde")
print("=" * 60)

# ── Rapport complet : tous les clients avec leur situation ───
colonnes_rapport = [
    "customer_id", "first_name", "email",
    "cluster_nom", "segment_rfm",
    "recency", "frequency", "monetary", "RFM_score",
    "membership_type",
    "situation", "priorite", "agent_active",
    "score_criticite", "description", "message_agent",
    "est_vip", "est_churn_risk", "est_fidele",
    "est_discount_hunter", "est_acheteur_impulsif",
    "pct_positif", "pct_negatif",
    "a_abandon_recent", "a_review_neg_recente"
]
# Garder seulement les colonnes qui existent
colonnes_rapport = [c for c in colonnes_rapport if c in df.columns]

rapport = df[colonnes_rapport].sort_values(
    "score_criticite", ascending=False   # les plus urgents en premier
)
rapport.to_csv(os.path.join(OUTPUT_DIR, "rapport_agents.csv"), index=False)
print(f"  ✓ Rapport complet → outputs/rapport_agents.csv")

# ── Top 20 clients urgents ───────────────────────────────────
top_urgents = rapport[rapport["priorite"] == "Urgente"].head(20)
top_urgents.to_csv(os.path.join(OUTPUT_DIR, "top_urgents.csv"), index=False)
print(f"  ✓ Top urgents     → outputs/top_urgents.csv ({len(top_urgents)} clients)")

# ── Résumé par agent ────────────────────────────────────────
resume_agents = df.groupby("agent_active").agg(
    nb_clients      = ("customer_id",    "count"),
    monetary_moyen  = ("monetary",       "mean"),
    monetary_total  = ("monetary",       "sum"),
    recency_moyen   = ("recency",        "mean"),
    prio_urgente    = ("priorite",       lambda x: (x=="Urgente").sum()),
    prio_haute      = ("priorite",       lambda x: (x=="Haute").sum())
).round(0).reset_index()
resume_agents.to_csv(os.path.join(OUTPUT_DIR, "resume_par_agent.csv"), index=False)
print(f"  ✓ Résumé agents   → outputs/resume_par_agent.csv")

# ── Affichage des 5 cas les plus urgents ────────────────────
print("\n  TOP 5 cas urgents (exemples) :")
for _, row in top_urgents.head(5).iterrows():
    print(f"\n  ┌ Client {row['customer_id']} | {row.get('first_name','N/A')}")
    print(f"  │ Situation : {row['situation']} | Priorité : {row['priorite']}")
    print(f"  │ Agent     : {row['agent_active']}")
    print(f"  │ Message   : {str(row['message_agent'])[:80]}...")
    print(f"  └ Monetary  : {row['monetary']:,.0f}€ | Recency : {row['recency']:.0f}j")

# Résumé final
nb_urgents   = (df["priorite"] == "Urgente").sum()
nb_hauts     = (df["priorite"] == "Haute").sum()
nb_avec_agent = (df["agent_active"] != "Aucun_agent").sum()

print(f"""
  ╔══════════════════════════════════════════════╗
  ║  RÉSUMÉ PHASE 5 — Agents IA                 ║
  ╠══════════════════════════════════════════════╣
  ║  Clients analysés         : {len(df):>6,}          ║
  ║  Actions urgentes         : {nb_urgents:>6,}          ║
  ║  Actions haute priorité   : {nb_hauts:>6,}          ║
  ║  Clients avec agent actif : {nb_avec_agent:>6,}          ║
  ║  Revenue à risque         : {revenue_risque/1e6:>5.1f}M €       ║
  ╚══════════════════════════════════════════════╝
""")

print("=" * 60)
print("  PHASE 5 TERMINÉE — Prêt pour la Phase 6 (Dashboard Streamlit)")
print("=" * 60)
