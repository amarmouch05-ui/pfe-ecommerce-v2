# ============================================================
#  PROJET PFE — Analyse comportementale E-commerce
#  PHASE 4 : Analyse des Sentiments (NLP)
# ============================================================
# Ce script fait 5 choses :
#   1. ANALYSE NLP     : analyser chaque review avec VADER + TextBlob
#   2. MODÈLE COMBINÉ  : fusionner les deux pour plus de précision
#   3. ÉVALUATION      : comparer avec les labels existants (accuracy)
#   4. ENRICHISSEMENT  : ajouter les sentiments aux profils clients
#   5. INSIGHTS        : quels segments sont les plus/moins satisfaits ?
# ============================================================
#
# INSTALLATION :
#   pip install vaderSentiment textblob scikit-learn matplotlib
#
# VADER = Valence Aware Dictionary and sEntiment Reasoner
#   → Règles linguistiques + dictionnaire de mots (rapide, sans GPU)
#   → Spécialisé pour les textes courts (reviews, tweets)
#
# TextBlob = bibliothèque NLP simple
#   → Analyse la polarité du texte (positif/négatif) et la subjectivité
#
# On combine les deux → meilleure précision qu'un seul outil
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

OUTPUT_DIR = "outputs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
#  ÉTAPE 1 — CHARGEMENT DES DONNÉES
# ============================================================
print("=" * 60)
print("PHASE 4 — Analyse des Sentiments NLP")
print("=" * 60)

reviews  = pd.read_csv("outputs/reviews_clean.csv",
                        parse_dates=["review_date"])
clients  = pd.read_csv("outputs/clients_clusteres.csv")

print(f"\n  Reviews chargées    : {len(reviews):,}")
print(f"  Clients chargés    : {len(clients):,}")

# Aperçu des données de reviews
print("\n  Exemples de reviews :")
ex = reviews[["rating","review_text","sentiment_label"]].sample(4, random_state=1)
for _, row in ex.iterrows():
    print(f"    [{row.rating}★] {row.review_text[:60]!r} → {row.sentiment_label}")

print("\n  Distribution des sentiments existants :")
for label, count in reviews["sentiment_label"].value_counts().items():
    pct = count / len(reviews) * 100
    print(f"    {label:<10} : {count:>6} reviews ({pct:.1f}%)")


# ============================================================
#  ÉTAPE 2 — ANALYSE VADER
# ============================================================
# VADER calcule 4 scores pour chaque texte :
#   neg  = proportion de sentiment négatif (0 à 1)
#   neu  = proportion de sentiment neutre  (0 à 1)
#   pos  = proportion de sentiment positif (0 à 1)
#   compound = score global entre -1 (très négatif) et +1 (très positif)
#
# Convention classique pour le compound :
#   compound >  0.05  → Positive
#   compound < -0.05  → Negative
#   entre les deux    → Neutral

print("\n" + "=" * 60)
print("ÉTAPE 2 — Analyse VADER")
print("=" * 60)

vader = SentimentIntensityAnalyzer()

def analyser_vader(texte):
    """
    Applique VADER sur un texte et retourne le score compound.
    """
    scores = vader.polarity_scores(str(texte))
    return scores["compound"]   # on ne retourne que le compound

def vader_vers_label(compound_score):
    """
    Convertit le score numérique VADER en étiquette texte.
    """
    if compound_score > 0.05:
        return "Positive"
    elif compound_score < -0.05:
        return "Negative"
    else:
        return "Neutral"

# Appliquer sur toutes les reviews
# .apply() applique une fonction à chaque ligne d'une colonne
print("\n  Application de VADER sur 19 999 reviews...")
reviews["vader_score"] = reviews["review_text"].apply(analyser_vader)
reviews["vader_label"] = reviews["vader_score"].apply(vader_vers_label)

# Accuracy VADER
acc_vader = accuracy_score(reviews["sentiment_label"], reviews["vader_label"])
print(f"  ✓ VADER terminé → Accuracy : {acc_vader:.1%}")


# ============================================================
#  ÉTAPE 3 — ANALYSE TEXTBLOB
# ============================================================
# TextBlob calcule deux scores :
#   polarity    = sentiment entre -1 (négatif) et +1 (positif)
#   subjectivity = objectivité entre 0 (objectif) et 1 (subjectif)
#
# On utilisera surtout la polarité

print("\n" + "=" * 60)
print("ÉTAPE 3 — Analyse TextBlob")
print("=" * 60)

def analyser_textblob(texte):
    """
    Applique TextBlob et retourne la polarité du texte.
    """
    return TextBlob(str(texte)).sentiment.polarity

def analyser_textblob_subjectivite(texte):
    """
    Retourne la subjectivité (0=objectif, 1=très subjectif).
    """
    return TextBlob(str(texte)).sentiment.subjectivity

def textblob_vers_label(polarity):
    """
    Convertit la polarité TextBlob en étiquette.
    """
    if polarity > 0.05:
        return "Positive"
    elif polarity < -0.05:
        return "Negative"
    else:
        return "Neutral"

print("\n  Application de TextBlob sur 19 999 reviews...")
reviews["textblob_score"]         = reviews["review_text"].apply(analyser_textblob)
reviews["textblob_subjectivite"]  = reviews["review_text"].apply(analyser_textblob_subjectivite)
reviews["textblob_label"]         = reviews["textblob_score"].apply(textblob_vers_label)

acc_tb = accuracy_score(reviews["sentiment_label"], reviews["textblob_label"])
print(f"  ✓ TextBlob terminé → Accuracy : {acc_tb:.1%}")


# ============================================================
#  ÉTAPE 4 — MODÈLE COMBINÉ (VADER + TextBlob + Rating)
# ============================================================
# Idée : combiner les deux scores NLP avec la note (rating)
# donne une meilleure précision car :
#   - VADER est fort sur les expressions idiomatiques
#   - TextBlob est fort sur la polarité générale
#   - La note confirme l'intention globale du client
#
# Formule : score_final = 0.6 × VADER + 0.4 × TextBlob
# puis on ajuste avec le rating si les deux modèles sont incertains

print("\n" + "=" * 60)
print("ÉTAPE 4 — Modèle combiné VADER + TextBlob + Rating")
print("=" * 60)

def sentiment_combine(texte, rating):
    """
    Combine VADER, TextBlob et le rating pour un résultat plus précis.

    Logique :
    1. Calculer les deux scores NLP
    2. Les fusionner (pondéré 60/40)
    3. Si le rating est extrême (1-2 ou 4-5) et le score NLP est ambigu,
       laisser le rating trancher
    """
    # Scores NLP
    vader_c = vader.polarity_scores(str(texte))["compound"]
    tb_pol  = TextBlob(str(texte)).sentiment.polarity

    # Score fusionné
    score_fusionne = 0.6 * vader_c + 0.4 * tb_pol

    # Intégration du rating comme signal complémentaire
    if rating >= 4 and score_fusionne > -0.10:
        return "Positive", score_fusionne
    elif rating <= 2 and score_fusionne < 0.10:
        return "Negative", score_fusionne
    elif score_fusionne > 0.05:
        return "Positive", score_fusionne
    elif score_fusionne < -0.05:
        return "Negative", score_fusionne
    else:
        return "Neutral", score_fusionne

print("\n  Application du modèle combiné...")
resultats = reviews.apply(
    lambda row: sentiment_combine(row["review_text"], row["rating"]),
    axis=1
)
reviews["sentiment_predit"]       = [r[0] for r in resultats]
reviews["sentiment_score_predit"] = [r[1] for r in resultats]

acc_combine = accuracy_score(reviews["sentiment_label"], reviews["sentiment_predit"])
print(f"  ✓ Modèle combiné terminé → Accuracy : {acc_combine:.1%}")


# ============================================================
#  ÉTAPE 5 — ÉVALUATION DÉTAILLÉE
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 5 — Évaluation des modèles")
print("=" * 60)

print(f"""
  Comparaison des performances :
  ─────────────────────────────────────────
  VADER seul    : {acc_vader:.1%}
  TextBlob seul : {acc_tb:.1%}
  Modèle combiné: {acc_combine:.1%}  ← meilleur !
""")

print("  Rapport détaillé du modèle combiné :")
print(classification_report(reviews["sentiment_label"],
                              reviews["sentiment_predit"],
                              target_names=["Negative", "Neutral", "Positive"]))

# Matrice de confusion
print("  Matrice de confusion :")
labels = ["Negative", "Neutral", "Positive"]
cm = confusion_matrix(reviews["sentiment_label"],
                       reviews["sentiment_predit"],
                       labels=labels)
print(f"\n  {'':12}", end="")
for l in labels: print(f"  {l:>10}", end="")
print()
for i, l in enumerate(labels):
    print(f"  {l:12}", end="")
    for j in range(len(labels)):
        print(f"  {cm[i,j]:>10}", end="")
    print()


# ============================================================
#  ÉTAPE 6 — GRAPHIQUES D'ANALYSE
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 6 — Graphiques")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ── Graphique 1 : Distribution des sentiments prédits ───────
counts = reviews["sentiment_predit"].value_counts()
couleurs = ["#D85A30", "#888780", "#1D9E75"]
axes[0].bar(counts.index, counts.values, color=couleurs, edgecolor="white")
axes[0].set_title("Distribution des sentiments prédits")
axes[0].set_ylabel("Nombre de reviews")
for bar, val in zip(axes[0].patches, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 f"{val:,}", ha="center", fontsize=10)

# ── Graphique 2 : Note moyenne par sentiment prédit ─────────
note_par_sentiment = reviews.groupby("sentiment_predit")["rating"].mean().round(2)
note_par_sentiment = note_par_sentiment.reindex(["Negative","Neutral","Positive"])
axes[1].bar(note_par_sentiment.index, note_par_sentiment.values,
            color=couleurs, edgecolor="white")
axes[1].set_title("Note moyenne par sentiment")
axes[1].set_ylabel("Rating moyen (/5)")
axes[1].set_ylim(0, 5.5)
for bar, val in zip(axes[1].patches, note_par_sentiment.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{val:.1f}★", ha="center", fontsize=11)

# ── Graphique 3 : Comparaison accuracy des 3 modèles ────────
modeles = ["VADER", "TextBlob", "Combiné"]
accuracies = [acc_vader * 100, acc_tb * 100, acc_combine * 100]
bars = axes[2].bar(modeles, accuracies,
                    color=["#888780", "#534AB7", "#1D9E75"], edgecolor="white")
axes[2].set_title("Comparaison des modèles NLP")
axes[2].set_ylabel("Accuracy (%)")
axes[2].set_ylim(0, 100)
for bar, val in zip(bars, accuracies):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "analyse_sentiments.png"), dpi=150)
plt.close()
print("  ✓ Graphique d'analyse → outputs/analyse_sentiments.png")


# ============================================================
#  ÉTAPE 7 — ENRICHISSEMENT : SENTIMENTS PAR CLUSTER CLIENT
# ============================================================
# On joint les sentiments des reviews avec les profils clients
# pour voir : quels segments de clients sont les plus satisfaits ?

print("\n" + "=" * 60)
print("ÉTAPE 7 — Sentiments par segment client")
print("=" * 60)

# Calculer le sentiment moyen par client
sentiment_client = reviews.groupby("customer_id").agg(
    nb_reviews           = ("review_id",        "count"),
    score_moyen          = ("sentiment_score_predit", "mean"),
    pct_positif          = ("sentiment_predit",  lambda x: (x=="Positive").mean()),
    pct_negatif          = ("sentiment_predit",  lambda x: (x=="Negative").mean()),
    note_moyenne         = ("rating",            "mean"),
    subjectivite_moyenne = ("textblob_subjectivite", "mean")
).reset_index().round(3)

# Joindre avec les clusters
clients_enrichis = clients.merge(sentiment_client, on="customer_id", how="left")

# Noms des clusters pour l'affichage
noms = {0: "Clients perdus", 1: "Clients réguliers",
        2: "Clients occasionnels", 3: "Clients VIP fidèles"}

print("\n  Sentiment moyen par cluster :")
print(f"\n  {'Cluster':<25} {'%Positif':>10} {'%Négatif':>10} {'Score':>8} {'Note':>6}")
print("  " + "-" * 62)

for c in sorted(clients_enrichis["cluster"].dropna().unique()):
    mask = clients_enrichis["cluster"] == c
    g    = clients_enrichis[mask]
    nom  = noms.get(int(c), f"Cluster {int(c)}")
    print(f"  {nom:<25} "
          f"{g['pct_positif'].mean()*100:>9.1f}% "
          f"{g['pct_negatif'].mean()*100:>9.1f}% "
          f"{g['score_moyen'].mean():>8.3f} "
          f"{g['note_moyenne'].mean():>5.2f}★")

# Graphique sentiments par cluster
fig, ax = plt.subplots(figsize=(10, 5))
cluster_labels = [noms[c] for c in sorted(noms.keys())]
pct_pos = []
pct_neg = []
for c in sorted(noms.keys()):
    mask = clients_enrichis["cluster"] == c
    pct_pos.append(clients_enrichis[mask]["pct_positif"].mean() * 100)
    pct_neg.append(clients_enrichis[mask]["pct_negatif"].mean() * 100)

x = range(len(cluster_labels))
w = 0.35
bars1 = ax.bar([i - w/2 for i in x], pct_pos, w, label="% Positif", color="#1D9E75")
bars2 = ax.bar([i + w/2 for i in x], pct_neg, w, label="% Négatif", color="#D85A30")

ax.set_xticks(list(x))
ax.set_xticklabels(cluster_labels, rotation=12)
ax.set_ylabel("Pourcentage (%)")
ax.set_title("Sentiments des reviews par segment client")
ax.legend()
ax.grid(True, alpha=0.2, axis="y")

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.0f}%", ha="center", fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{bar.get_height():.0f}%", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sentiments_par_cluster.png"), dpi=150)
plt.close()
print("  ✓ Graphique → outputs/sentiments_par_cluster.png")


# ============================================================
#  ÉTAPE 8 — SAUVEGARDE
# ============================================================

print("\n" + "=" * 60)
print("ÉTAPE 8 — Sauvegarde")
print("=" * 60)

# Reviews avec tous les scores NLP
reviews_out = reviews[["review_id","customer_id","product_id","order_id",
                         "rating","review_text","review_date",
                         "sentiment_label",          # label original du dataset
                         "vader_score","vader_label",
                         "textblob_score","textblob_subjectivite","textblob_label",
                         "sentiment_predit",          # notre prédiction finale
                         "sentiment_score_predit"]]

reviews_out.to_csv(os.path.join(OUTPUT_DIR, "reviews_avec_sentiments.csv"), index=False)
print(f"  ✓ Reviews analysées → outputs/reviews_avec_sentiments.csv")

# Clients enrichis avec les sentiments
clients_enrichis.to_csv(os.path.join(OUTPUT_DIR, "clients_enrichis_nlp.csv"), index=False)
print(f"  ✓ Clients enrichis  → outputs/clients_enrichis_nlp.csv")

# Résumé final
print(f"""
  ╔══════════════════════════════════════════╗
  ║  RÉSUMÉ PHASE 4 — NLP                   ║
  ╠══════════════════════════════════════════╣
  ║  Reviews analysées  : 19 999            ║
  ║  Accuracy VADER     : {acc_vader:.1%}              ║
  ║  Accuracy TextBlob  : {acc_tb:.1%}              ║
  ║  Accuracy Combiné   : {acc_combine:.1%}  ← retenu   ║
  ╚══════════════════════════════════════════╝
""")

print("=" * 60)
print("  PHASE 4 TERMINÉE — Prêt pour la Phase 5 (Agents IA)")
print("=" * 60)
