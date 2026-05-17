# ============================================================
#  PROJET PFE — Analyse comportementale E-commerce
#  PHASE 6 : Dashboard Streamlit
# ============================================================
# INSTALLATION :
#   pip install streamlit plotly pandas
#
# LANCEMENT :
#   streamlit run phase6_dashboard.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# ── Configuration de la page ────────────────────────────────
st.set_page_config(
    page_title     = "PFE — Analyse Comportementale E-commerce",
    page_icon      = "🛒",
    layout         = "wide",
    initial_sidebar_state = "expanded"
)

# ── Style CSS personnalisé ───────────────────────────────────
st.markdown("""
<style>
    /* Police et couleurs globales */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Header principal */
    .main-header {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid #2a2a5a;
    }
    .main-header h1 {
        font-family: 'Space Mono', monospace;
        color: #00ff88;
        font-size: 1.8rem;
        margin: 0;
        letter-spacing: -1px;
    }
    .main-header p {
        color: #8888cc;
        margin: 0.5rem 0 0 0;
        font-size: 0.95rem;
    }

    /* Cartes KPI */
    .kpi-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .kpi-value {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: #00ff88;
    }
    .kpi-label {
        color: #8888cc;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }
    .kpi-delta {
        font-size: 0.85rem;
        margin-top: 0.2rem;
    }

    /* Badges de priorité */
    .badge-urgente  { background:#ff4444; color:white; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
    .badge-haute    { background:#ff8c00; color:white; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
    .badge-normale  { background:#00aa44; color:white; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }

    /* Sidebar */
    .css-1d391kg { background: #0f0f23; }

    /* Séparateur */
    hr { border-color: #2a2a5a; }

    /* Metric override */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
#  CHARGEMENT DES DONNÉES
# ============================================================
@st.cache_data
def charger_donnees():
    """Cache les données pour éviter de recharger à chaque interaction."""
    base = "outputs/"
    data = {}

    try:
        data["clients"]   = pd.read_csv(base + "clients_clusteres.csv")
        data["features"]  = pd.read_csv(base + "features_comportementales.csv")
        data["rapport"]   = pd.read_csv(base + "rapport_agents.csv")
        data["reviews"]   = pd.read_csv(base + "reviews_avec_sentiments.csv")
        data["orders"]    = pd.read_csv(base + "orders_clean.csv",
                                         parse_dates=["order_date"])
        data["produits"]  = pd.read_csv(base + "products_clean.csv")
    except FileNotFoundError as e:
        st.error(f"Fichier manquant : {e}. Lance d'abord les scripts Phase 1 à 5.")
        st.stop()

    return data

data = charger_donnees()
df_clients  = data["clients"]
df_features = data["features"]
df_rapport  = data["rapport"]
df_reviews  = data["reviews"]
df_orders   = data["orders"]
df_produits = data["produits"]


# ============================================================
#  SIDEBAR — Navigation
# ============================================================
with st.sidebar:
    st.markdown("### 🛒 PFE Dashboard")
    st.markdown("---")

    page = st.selectbox(
        "Navigation",
        [
            "🏠 Vue Générale",
            "📊 Analyse RFM",
            "🤖 Segmentation ML",
            "💬 Analyse Sentiments",
            "🚨 Agents IA",
            "🔍 Profil Client",
        ]
    )

    st.markdown("---")
    st.markdown("**Données chargées :**")
    st.metric("Clients", f"{len(df_clients):,}")
    st.metric("Commandes", f"{len(df_orders):,}")
    st.metric("Reviews NLP", f"{len(df_reviews):,}")

    st.markdown("---")
    st.markdown("**Projet PFE**")
    st.markdown("Analyse comportementale E-commerce")
    st.markdown("*IA · Data Science · NLP · n8n*")


# ============================================================
#  PAGE 1 — VUE GÉNÉRALE
# ============================================================
if page == "🏠 Vue Générale":

    st.markdown("""
    <div class="main-header">
        <h1>🛒 Analyse Comportementale E-commerce</h1>
        <p>Système intelligent d'analyse des comportements clients · Segmentation ML · NLP · Agents IA automatisés</p>
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs principaux ─────────────────────────────────────
    ca_total    = df_orders["total_amount"].sum()
    panier_moy  = df_orders["total_amount"].mean()
    taux_retour = (df_orders["order_status"] == "Returned").mean() * 100
    nb_agents   = (df_rapport["agent_active"] != "Aucun_agent").sum()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("💰 Chiffre d'affaires", f"{ca_total/1e6:.1f}M €")
    with col2:
        st.metric("🛒 Panier moyen", f"{panier_moy:,.0f} €")
    with col3:
        st.metric("↩️ Taux de retour", f"{taux_retour:.1f}%")
    with col4:
        st.metric("🤖 Clients avec agent", f"{nb_agents:,}")

    st.markdown("---")

    # ── Graphiques overview ─────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        # Évolution CA mensuel
        df_orders["mois"] = df_orders["order_date"].dt.to_period("M").astype(str)
        ca_mensuel = df_orders.groupby("mois")["total_amount"].sum().reset_index()
        ca_mensuel.columns = ["Mois", "CA"]

        fig = px.area(
            ca_mensuel, x="Mois", y="CA",
            title="📈 Évolution du chiffre d'affaires mensuel",
            color_discrete_sequence=["#00ff88"]
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23",
            paper_bgcolor="#1a1a2e",
            font_color="#ccccff",
            title_font_size=14
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Distribution des statuts commandes
        statuts = df_orders["order_status"].value_counts().reset_index()
        statuts.columns = ["Statut", "Nombre"]

        fig = px.pie(
            statuts, values="Nombre", names="Statut",
            title="📦 Répartition des statuts de commandes",
            color_discrete_sequence=["#00ff88","#ff4444","#ff8c00","#4488ff"]
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23",
            paper_bgcolor="#1a1a2e",
            font_color="#ccccff",
            title_font_size=14
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Segments RFM ────────────────────────────────────────
    st.subheader("👥 Distribution des segments clients")
    seg_counts = df_features["segment_rfm"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Clients"]

    fig = px.bar(
        seg_counts, x="Segment", y="Clients",
        color="Clients",
        color_continuous_scale=["#1a1a3e","#00ff88"],
        title="Segments RFM — Nombre de clients par segment"
    )
    fig.update_layout(
        plot_bgcolor="#0f0f23",
        paper_bgcolor="#1a1a2e",
        font_color="#ccccff",
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
#  PAGE 2 — ANALYSE RFM
# ============================================================
elif page == "📊 Analyse RFM":

    st.title("📊 Analyse RFM")
    st.markdown("Recency · Frequency · Monetary — les 3 dimensions du comportement client")

    # ── Stats RFM ───────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📅 Recency moyenne", f"{df_features['recency'].mean():.0f} jours")
        st.metric("Score R moyen", f"{df_features['R_score'].mean():.1f} / 5")
    with col2:
        st.metric("🔄 Fréquence moyenne", f"{df_features['frequency'].mean():.1f} commandes")
        st.metric("Score F moyen", f"{df_features['F_score'].mean():.1f} / 5")
    with col3:
        st.metric("💰 Monetary moyen", f"{df_features['monetary'].mean():,.0f} €")
        st.metric("Score M moyen", f"{df_features['M_score'].mean():.1f} / 5")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Distribution RFM score
        fig = px.histogram(
            df_features, x="RFM_score", nbins=20,
            title="Distribution du score RFM global",
            color_discrete_sequence=["#00ff88"]
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Scatter Recency vs Monetary
        fig = px.scatter(
            df_features.sample(1000, random_state=42),
            x="recency", y="monetary",
            color="segment_rfm",
            size="frequency",
            title="Recency vs Monetary (échantillon 1000 clients)",
            opacity=0.7
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff"
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Tableau segments RFM ─────────────────────────────────
    st.subheader("📋 Profil moyen par segment RFM")
    profil_seg = df_features.groupby("segment_rfm").agg(
        Clients    = ("customer_id", "count"),
        Recency    = ("recency",     "mean"),
        Frequency  = ("frequency",   "mean"),
        Monetary   = ("monetary",    "mean"),
        RFM_Score  = ("RFM_score",   "mean")
    ).round(1).reset_index()
    profil_seg.columns = ["Segment","Clients","Recency (j)","Fréquence","Monetary (€)","Score RFM"]
    st.dataframe(profil_seg, use_container_width=True, hide_index=True)


# ============================================================
#  PAGE 3 — SEGMENTATION ML
# ============================================================
elif page == "🤖 Segmentation ML":

    st.title("🤖 Segmentation ML — KMeans")
    st.markdown("4 clusters découverts automatiquement par Machine Learning")

    # ── Profil des clusters ──────────────────────────────────
    noms = {
        "Clients_perdus"      : "🔴 Clients perdus",
        "Clients_reguliers"   : "🟡 Clients réguliers",
        "Clients_occasionnels": "🟠 Clients occasionnels",
        "Clients_VIP_fideles" : "🟢 Clients VIP fidèles"
    }

    profil_clusters = df_clients.groupby("cluster_nom").agg(
        Clients   = ("customer_id", "count"),
        Recency   = ("recency",     "mean"),
        Frequency = ("frequency",   "mean"),
        Monetary  = ("monetary",    "mean"),
        Retour    = ("taux_retour", "mean"),
        Panier    = ("panier_moyen","mean")
    ).round(1).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        # Taille des clusters
        fig = px.pie(
            profil_clusters,
            values="Clients", names="cluster_nom",
            title="Répartition des clients par cluster",
            color_discrete_sequence=["#ff4444","#ffaa00","#ff8800","#00ff88"]
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Monetary par cluster
        fig = px.bar(
            profil_clusters,
            x="cluster_nom", y="Monetary",
            color="cluster_nom",
            title="Revenu total moyen par cluster (€)",
            color_discrete_sequence=["#ff4444","#ffaa00","#ff8800","#00ff88"]
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff", showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Tableau comparatif ───────────────────────────────────
    st.subheader("📊 Comparaison détaillée des clusters")
    profil_clusters.columns = [
        "Cluster","Clients","Recency (j)","Fréquence",
        "Monetary (€)","Taux retour","Panier moyen (€)"
    ]
    st.dataframe(profil_clusters, use_container_width=True, hide_index=True)

    # ── Radar chart ──────────────────────────────────────────
    st.subheader("🕸️ Profil radar des clusters")
    categories = ["Recency","Frequency","Monetary","Taux retour","Panier moyen"]

    fig = go.Figure()
    couleurs_radar = ["#ff4444","#ffaa00","#ff8800","#00ff88"]

    for i, row in profil_clusters.iterrows():
        vals = [
            row["Recency (j)"] / df_clients["recency"].max(),
            row["Fréquence"] / df_clients["frequency"].max(),
            row["Monetary (€)"] / df_clients["monetary"].max(),
            row["Taux retour"] / df_clients["taux_retour"].max() if df_clients["taux_retour"].max() > 0 else 0,
            row["Panier moyen (€)"] / df_clients["panier_moyen"].max()
        ]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=row["Cluster"],
            line_color=couleurs_radar[i],
            opacity=0.6
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="#1a1a2e",
            radialaxis=dict(visible=True, color="#8888cc")
        ),
        paper_bgcolor="#0f0f23",
        font_color="#ccccff",
        showlegend=True
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
#  PAGE 4 — ANALYSE SENTIMENTS
# ============================================================
elif page == "💬 Analyse Sentiments":

    st.title("💬 Analyse des Sentiments NLP")
    st.markdown("VADER + TextBlob + Rating — Modèle combiné avec **84% d'accuracy**")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎯 Accuracy VADER",    "60.1%")
    with col2:
        st.metric("🎯 Accuracy TextBlob", "68.3%")
    with col3:
        st.metric("🎯 Accuracy Combiné",  "84.2%", delta="+16% vs VADER")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Distribution sentiments prédits
        sent_counts = df_reviews["sentiment_predit"].value_counts().reset_index()
        sent_counts.columns = ["Sentiment", "Reviews"]

        fig = px.bar(
            sent_counts, x="Sentiment", y="Reviews",
            color="Sentiment",
            color_discrete_map={
                "Positive":"#00ff88",
                "Neutral" :"#ffaa00",
                "Negative":"#ff4444"
            },
            title="Distribution des sentiments prédits"
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff", showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Note moyenne par sentiment
        note_sent = df_reviews.groupby("sentiment_predit")["rating"].mean().reset_index()
        note_sent.columns = ["Sentiment", "Note moyenne"]

        fig = px.bar(
            note_sent, x="Sentiment", y="Note moyenne",
            color="Sentiment",
            color_discrete_map={
                "Positive":"#00ff88",
                "Neutral" :"#ffaa00",
                "Negative":"#ff4444"
            },
            title="Note moyenne par sentiment prédit"
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff", showlegend=False,
            yaxis=dict(range=[0, 5])
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Exemples de reviews ──────────────────────────────────
    st.subheader("🔍 Exemples de reviews analysées")

    filtre_sent = st.selectbox(
        "Filtrer par sentiment :",
        ["Tous", "Positive", "Neutral", "Negative"]
    )

    df_ex = df_reviews.copy()
    if filtre_sent != "Tous":
        df_ex = df_ex[df_ex["sentiment_predit"] == filtre_sent]

    cols_affichage = ["review_text","rating","sentiment_predit",
                      "vader_score","textblob_score"]
    cols_affichage = [c for c in cols_affichage if c in df_ex.columns]
    st.dataframe(
        df_ex[cols_affichage].sample(min(10, len(df_ex)), random_state=42),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
#  PAGE 5 — AGENTS IA
# ============================================================
elif page == "🚨 Agents IA":

    st.title("🚨 Système Multi-Agents IA")
    st.markdown("Détection automatique des situations critiques · Activation des agents n8n")

    # ── KPIs agents ─────────────────────────────────────────
    nb_urgents  = (df_rapport["priorite"] == "Urgente").sum()
    nb_hauts    = (df_rapport["priorite"] == "Haute").sum()
    nb_agents   = (df_rapport["agent_active"] != "Aucun_agent").sum()
    rev_risque  = df_rapport[
        df_rapport["situation"].isin(["Churn_imminent","Churn_risk","VIP_inactif"])
    ]["monetary"].sum()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🔴 Actions urgentes",   f"{nb_urgents:,}")
    with col2:
        st.metric("🟠 Actions haute prio", f"{nb_hauts:,}")
    with col3:
        st.metric("🤖 Agents activés",     f"{nb_agents:,}")
    with col4:
        st.metric("💸 Revenue à risque",   f"{rev_risque/1e6:.1f}M €")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Situations détectées
        sit = df_rapport[df_rapport["situation"] != "Suivi_standard"]
        sit_counts = sit["situation"].value_counts().reset_index()
        sit_counts.columns = ["Situation", "Clients"]

        fig = px.bar(
            sit_counts, x="Clients", y="Situation",
            orientation="h",
            color="Clients",
            color_continuous_scale=["#1a1a3e","#ff4444"],
            title="Situations critiques détectées"
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff", showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Priorités
        prio_counts = df_rapport["priorite"].value_counts().reset_index()
        prio_counts.columns = ["Priorité", "Clients"]

        fig = px.pie(
            prio_counts, values="Clients", names="Priorité",
            title="Répartition par priorité",
            color="Priorité",
            color_discrete_map={
                "Urgente":"#ff4444",
                "Haute"  :"#ff8c00",
                "Normale":"#00aa44"
            }
        )
        fig.update_layout(
            plot_bgcolor="#0f0f23", paper_bgcolor="#1a1a2e",
            font_color="#ccccff"
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Tableau des cas urgents ──────────────────────────────
    st.subheader("🔴 Top clients urgents — Actions immédiates requises")

    urgents = df_rapport[df_rapport["priorite"] == "Urgente"].sort_values(
        "score_criticite", ascending=False
    ).head(20)

    cols = ["customer_id","first_name","situation","agent_active",
            "monetary","recency","description"]
    cols = [c for c in cols if c in urgents.columns]

    st.dataframe(urgents[cols], use_container_width=True, hide_index=True)

    # ── Filtre par agent ─────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 Filtrer par agent")

    agent_filtre = st.selectbox(
        "Sélectionner un agent :",
        ["Tous"] + sorted(df_rapport["agent_active"].unique().tolist())
    )

    df_filtre = df_rapport.copy()
    if agent_filtre != "Tous":
        df_filtre = df_filtre[df_filtre["agent_active"] == agent_filtre]

    st.write(f"**{len(df_filtre):,} clients** pour cet agent")

    cols_agent = ["customer_id","first_name","email","situation",
                  "priorite","message_agent","monetary"]
    cols_agent = [c for c in cols_agent if c in df_filtre.columns]

    st.dataframe(
        df_filtre[cols_agent].head(50),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
#  PAGE 6 — PROFIL CLIENT
# ============================================================
elif page == "🔍 Profil Client":

    st.title("🔍 Profil Client Individuel")
    st.markdown("Recherche et analyse détaillée d'un client spécifique")

    # Recherche par ID ou prénom
    col1, col2 = st.columns([1, 2])
    with col1:
        search_id = st.number_input(
            "Rechercher par ID client :",
            min_value=1,
            max_value=int(df_rapport["customer_id"].max()),
            value=1
        )

    client = df_rapport[df_rapport["customer_id"] == search_id]

    if len(client) == 0:
        st.warning("Client non trouvé.")
    else:
        c = client.iloc[0]

        # ── Header client ────────────────────────────────────
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            st.markdown(f"### 👤 {c.get('first_name','N/A')}")
            st.markdown(f"📧 {c.get('email','N/A')}")
            st.markdown(f"🎫 {c.get('membership_type','N/A')}")

        with col2:
            # Badge situation
            prio = c.get("priorite","Normale")
            badge_class = f"badge-{prio.lower()}"
            st.markdown(f"""
            <div style="background:#1a1a2e;border:1px solid #0f3460;border-radius:12px;padding:1rem;">
                <b>Situation :</b> {c.get('situation','N/A')}<br>
                <b>Priorité :</b> <span class="{badge_class}">{prio}</span><br>
                <b>Agent activé :</b> {c.get('agent_active','N/A')}<br>
                <b>Score criticité :</b> {c.get('score_criticite',0)}/100
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.metric("💰 Total dépensé", f"{float(c.get('monetary',0)):,.0f} €")
            st.metric("📦 Commandes",     f"{c.get('frequency',0)}")
            st.metric("📅 Recency",       f"{c.get('recency',0)} jours")

        st.markdown("---")

        # ── Message de l'agent ───────────────────────────────
        if c.get("agent_active") != "Aucun_agent":
            st.subheader("📧 Message généré par l'agent IA")
            st.info(c.get("message_agent", "Aucun message"))

        # ── Métriques comportementales ───────────────────────
        st.subheader("📊 Métriques comportementales")

        feat_client = df_features[df_features["customer_id"] == search_id]
        if len(feat_client) > 0:
            f = feat_client.iloc[0]
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Score RFM",      f"{f.get('RFM_score',0):.1f}/5")
                st.metric("Segment RFM",    f.get("segment_rfm","N/A"))
            with col2:
                st.metric("Taux retour",    f"{float(f.get('taux_retour',0))*100:.1f}%")
                st.metric("Coupon usage",   f"{float(f.get('coupon_usage_rate',0))*100:.1f}%")
            with col3:
                st.metric("Abandon panier", f"{float(f.get('taux_abandon_panier',0))*100:.1f}%")
                st.metric("Sessions",       f"{int(f.get('nb_sessions',0))}")
            with col4:
                st.metric("Loyalty score",  f"{int(f.get('loyalty_score',0))}/1000")
                st.metric("Note reviews",   f"{float(f.get('note_moyenne_donnee',3)):.1f}/5")

        # ── Profils détectés ─────────────────────────────────
        st.subheader("🏷️ Profils comportementaux détectés")
        profils = {
            "VIP"              : bool(int(c.get("est_vip",0))),
            "Churn risk"       : bool(int(c.get("est_churn_risk",0))),
            "Fidèle"           : bool(int(c.get("est_fidele",0))),
            "Discount hunter"  : bool(int(c.get("est_discount_hunter",0))),
            "Acheteur impulsif": bool(int(c.get("est_acheteur_impulsif",0))),
        }

        cols = st.columns(5)
        for i, (nom, actif) in enumerate(profils.items()):
            with cols[i]:
                couleur = "#00ff88" if actif else "#333355"
                icone   = "✅" if actif else "❌"
                st.markdown(
                    f'<div style="background:{couleur}22;border:1px solid {couleur};'
                    f'border-radius:8px;padding:0.5rem;text-align:center;">'
                    f'{icone}<br><small>{nom}</small></div>',
                    unsafe_allow_html=True
                )
