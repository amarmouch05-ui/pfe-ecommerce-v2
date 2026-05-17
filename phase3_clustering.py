# ============================================================
#  PROJET PFE — Analyse comportementale E-commerce
#  PHASE 3 : Clustering KMeans — Segmentation ML
# ============================================================
# Ce script fait 4 choses :
#   1. PRÉPARATION    : sélectionner et normaliser les features
#   2. CHOIX DU K     : méthode du coude pour trouver le bon nombre
#                       de clusters
#   3. CLUSTERING     : entraîner KMeans et assigner chaque client
#   4. INTERPRÉTATION : nommer et profiler chaque cluster
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

from sklearn.preprocessing import StandardScaler   # normalisation
from sklearn.cluster import KMeans                 # l'algorithme principal
from sklearn.decomposition import PCA              # pour visualiser en 2D

OUTPUT_DIR = "outputs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
#  ÉTAPE 1 — CHARGEMENT ET PRÉPARATION
# ============================================================
print("=" * 60)
print("PHASE 3 — Clustering KMeans")
print("=" * 60)

# On charge la table créée à la Phase 2 (37 features par client)
df = pd.read_csv("outputs/features_comportementales.csv")
print(f"\n  Clients chargés : {len(df):,}")

# ── Sélection des features pour le ML ───────────────────────
# On ne garde que les colonnes NUMÉRIQUES utiles pour le clustering.
# On exclut :
#   - customer_id  → c'est un identifiant, pas une mesure
#   - les colonnes texte (segment_rfm, RFM_code, membership_type...)
#   - les colonnes booléennes est_vip, est_fidele... (on les utilisera
#     après pour interpréter, pas pour entraîner)

FEATURES_ML = [
    "recency",               # jours depuis dernière commande
    "frequency",             # nombre de commandes
    "monetary",              # total dépensé
    "taux_retour",           # % de commandes retournées
    "coupon_usage_rate",     # % de commandes avec coupon
    "taux_abandon_panier",   # % de paniers abandonnés
    "duree_session_moyenne", # temps moyen passé sur le site
    "panier_moyen",          # montant moyen par commande
    "nb_produits_distincts", # diversité des achats
    "note_moyenne_donnee",   # satisfaction (notes reviews)
    "nb_tickets_support",    # contacts au support
    "nb_wishlist",           # produits en liste de souhaits
    "loyalty_score",         # score de fidélité du dataset
    "churn_risk_score",      # score de risque de départ
]

# Extraire les colonnes et remplir les valeurs manquantes par 0
X = df[FEATURES_ML].fillna(0)
print(f"  Features utilisées pour le ML : {len(FEATURES_ML)}")


# ── Normalisation (StandardScaler) ──────────────────────────
# POURQUOI normaliser ?
# Le "monetary" peut aller jusqu'à 73 929 €, mais "taux_retour" est entre 0 et 1.
# Sans normalisation, KMeans serait dominé par les grandes valeurs (monetary)
# et ignorerait les petites (taux_retour). On ramène tout à la même échelle :
# moyenne=0, écart-type=1 pour chaque colonne.

scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)   # tableau numpy normalisé
print("  ✓ Normalisation StandardScaler appliquée")


# ============================================================
#  ÉTAPE 2 — MÉTHODE DU COUDE (choisir K)
# ============================================================
# On teste KMeans pour K=2 jusqu'à K=10.
# Pour chaque K, on calcule l'inertie = somme des distances au carré
# de chaque point à son centre de cluster.
# Plus K augmente, plus l'inertie baisse (forcément).
# Le "coude" = là où la réduction ralentit = bon K.

print("\n" + "=" * 60)
print("ÉTAPE 2 — Méthode du coude pour choisir K")
print("=" * 60)

inertias = []
K_range  = range(2, 11)

print("\n  Test de K=2 à K=10 :")
for k in K_range:
    km_test = KMeans(
        n_clusters = k,
        random_state = 42,     # seed pour la reproductibilité
        n_init = 10            # 10 initialisations aléatoires → garde le meilleur
    )
    km_test.fit(X_scaled)
    inertias.append(km_test.inertia_)
    print(f"    K={k:>2} → inertie = {km_test.inertia_:>10,.0f}")

# Calculer la réduction d'inertie entre chaque K
print("\n  Réduction d'inertie par K supplémentaire :")
for i in range(1, len(inertias)):
    reduction = (inertias[i-1] - inertias[i]) / inertias[i-1] * 100
    print(f"    K={i+2}: -{reduction:.1f}%")

# ── Graphique du coude ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(list(K_range), inertias, marker="o", color="#1D9E75",
        linewidth=2, markersize=8, markerfacecolor="white", markeredgewidth=2)
ax.axvline(x=4, color="#D85A30", linestyle="--", alpha=0.7, label="K=4 choisi")
ax.set_xlabel("Nombre de clusters K")
ax.set_ylabel("Inertie")
ax.set_title("Méthode du coude — Choix du K optimal")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "graphique_coude.png"), dpi=150)
plt.close()
print("\n  ✓ Graphique du coude sauvegardé → outputs/graphique_coude.png")


# ============================================================
#  ÉTAPE 3 — ENTRAÎNEMENT KMEANS AVEC K=4
# ============================================================
# On choisit K=4 : bon équilibre entre précision et interprétabilité
# 4 groupes = facile à expliquer et à utiliser pour des actions marketing

print("\n" + "=" * 60)
print("ÉTAPE 3 — KMeans avec K=4")
print("=" * 60)

K_FINAL = 4

kmeans = KMeans(
    n_clusters  = K_FINAL,
    random_state = 42,
    n_init      = 10,
    max_iter    = 300          # max d'itérations avant convergence forcée
)

# fit_predict() = entraîner + assigner chaque client à un cluster
df["cluster"] = kmeans.fit_predict(X_scaled)

print(f"\n  KMeans entraîné avec K={K_FINAL}")
print(f"  Inertie finale : {kmeans.inertia_:,.0f}")
print("\n  Répartition des clusters :")
for c in sorted(df["cluster"].unique()):
    n   = (df["cluster"] == c).sum()
    pct = n / len(df) * 100
    print(f"    Cluster {c} : {n:>5} clients ({pct:.1f}%)")


# ============================================================
#  ÉTAPE 4 — INTERPRÉTATION DES CLUSTERS
# ============================================================
# On regarde les moyennes de chaque feature par cluster
# pour comprendre ce que représente chaque groupe

print("\n" + "=" * 60)
print("ÉTAPE 4 — Profil de chaque cluster")
print("=" * 60)

# Calculer le profil moyen de chaque cluster
profil = df.groupby("cluster")[FEATURES_ML].mean().round(2)

# Nommer les clusters selon leurs caractéristiques
# (basé sur l'analyse des moyennes)
NOMS_CLUSTERS = {
    0: "Clients_perdus",          # recency élevé, peu de commandes, peu de dépenses
    1: "Clients_reguliers",       # profil moyen, actifs mais pas excellents
    2: "Clients_occasionnels",    # similaires aux réguliers mais moins engagés
    3: "Clients_VIP_fideles",     # fréquence élevée, monetary élevé, recency faible
}

# ── Affichage du profil détaillé ────────────────────────────
for c in range(K_FINAL):
    n   = (df["cluster"] == c).sum()
    p   = profil.loc[c]
    nom = NOMS_CLUSTERS[c]

    print(f"\n  ┌─ Cluster {c} : {nom} ({n} clients, {n/len(df)*100:.1f}%) ─")
    print(f"  │  Recency         : {p.recency:.0f} jours depuis dernière commande")
    print(f"  │  Frequency       : {p.frequency:.1f} commandes en moyenne")
    print(f"  │  Monetary        : {p.monetary:,.0f} € total dépensé")
    print(f"  │  Panier moyen    : {p.panier_moyen:,.0f} €")
    print(f"  │  Taux retour     : {p.taux_retour*100:.1f}%")
    print(f"  │  Coupon usage    : {p.coupon_usage_rate*100:.1f}%")
    print(f"  │  Abandon panier  : {p.taux_abandon_panier*100:.1f}%")
    print(f"  │  Note reviews    : {p.note_moyenne_donnee:.1f}/5")
    print(f"  └─ Loyalty score  : {p.loyalty_score:.0f} / 1000")

# Ajouter le nom du cluster dans le dataframe
df["cluster_nom"] = df["cluster"].map(NOMS_CLUSTERS)


# ============================================================
#  ÉTAPE 5 — VISUALISATION EN 2D (PCA)
# ============================================================
# On ne peut pas visualiser 14 dimensions directement.
# PCA (Principal Component Analysis) = technique qui compresse
# les 14 dimensions en 2 dimensions en gardant le maximum d'info.
# Ce n'est pas parfait mais ça donne une bonne idée visuelle.

print("\n" + "=" * 60)
print("ÉTAPE 5 — Visualisation PCA des clusters")
print("=" * 60)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

variance_expliquee = pca.explained_variance_ratio_.sum() * 100
print(f"  Variance expliquée par 2 composantes : {variance_expliquee:.1f}%")

# Couleurs pour les 4 clusters
COULEURS = {0: "#888780", 1: "#1D9E75", 2: "#534AB7", 3: "#D85A30"}

fig, ax = plt.subplots(figsize=(10, 7))

for c in range(K_FINAL):
    mask   = df["cluster"] == c
    nom    = NOMS_CLUSTERS[c]
    couleur = COULEURS[c]
    n      = mask.sum()

    # Points des clients
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=couleur, alpha=0.35, s=15, label=f"Cluster {c} — {nom} (n={n})")

    # Centre du cluster en noir
    centre_x = X_pca[mask, 0].mean()
    centre_y = X_pca[mask, 1].mean()
    ax.scatter(centre_x, centre_y, c=couleur, s=200,
               edgecolors="black", linewidths=1.5, zorder=5)
    ax.annotate(f"C{c}", (centre_x, centre_y),
                textcoords="offset points", xytext=(8, 5), fontsize=11, fontweight="bold")

ax.set_xlabel(f"Composante 1 (PCA)")
ax.set_ylabel(f"Composante 2 (PCA)")
ax.set_title(f"Segmentation KMeans (K=4) — Visualisation PCA\n"
             f"Variance expliquée : {variance_expliquee:.1f}%")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "clustering_pca.png"), dpi=150)
plt.close()
print("  ✓ Graphique PCA sauvegardé → outputs/clustering_pca.png")


# ============================================================
#  ÉTAPE 6 — SAUVEGARDE
# ============================================================
print("\n" + "=" * 60)
print("ÉTAPE 6 — Sauvegarde")
print("=" * 60)

# Sauvegarder le dataset complet avec les clusters
output_path = os.path.join(OUTPUT_DIR, "clients_clusteres.csv")
df.to_csv(output_path, index=False)
print(f"  ✓ Dataset avec clusters → {output_path}")

# Sauvegarder le profil des clusters (pour le rapport)
profil_path = os.path.join(OUTPUT_DIR, "profil_clusters.csv")
profil["cluster_nom"] = profil.index.map(NOMS_CLUSTERS)
profil.to_csv(profil_path)
print(f"  ✓ Profil des clusters   → {profil_path}")

# Résumé final
print("\n" + "=" * 60)
print("  RÉSUMÉ FINAL — Segments découverts")
print("=" * 60)

for c in range(K_FINAL):
    n   = (df["cluster"] == c).sum()
    p   = profil.loc[c]
    nom = NOMS_CLUSTERS[c]
    print(f"\n  [{c}] {nom:30s} → {n:>5} clients")
    print(f"       Recency {p.recency:.0f}j | "
          f"Fréq {p.frequency:.1f} | "
          f"Monetary {p.monetary:,.0f}€")

print("\n" + "=" * 60)
print("  PHASE 3 TERMINÉE — Prêt pour la Phase 4 (Analyse Sentiments NLP)")
print("=" * 60)
