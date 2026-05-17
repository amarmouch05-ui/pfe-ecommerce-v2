import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine, text
from datetime import datetime
import ollama

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="PFE E-commerce V2",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #0a0a0a; }
    div[data-testid="stMetricValue"] { color: #00ff88; font-size: 1.8rem; }
    div[data-testid="stMetricLabel"] { color: #aaa; }
    .stDataFrame { background-color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# STYLE GRAPHES UNIFORME
# ============================================================
COLORS = ['#00ff88', '#0088ff', '#ff8800', '#ff4444', '#ffcc00', '#aa00ff', '#00ffff']

def style_fig(fig, title=""):
    fig.update_layout(
        paper_bgcolor='#1a1a2e',
        plot_bgcolor='#0f0f23',
        font_color='#ffffff',
        font_size=13,
        title=dict(text=title, font=dict(color='#00ff88', size=16)),
        legend=dict(
            bgcolor='#1a1a2e',
            bordercolor='#333',
            font=dict(color='#ffffff')
        ),
        xaxis=dict(
            color='#ffffff',
            gridcolor='#2a2a4a',
            tickfont=dict(color='#cccccc'),
            title_font=dict(color='#aaaaaa')
        ),
        yaxis=dict(
            color='#ffffff',
            gridcolor='#2a2a4a',
            tickfont=dict(color='#cccccc'),
            title_font=dict(color='#aaaaaa')
        ),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

# ============================================================
# CONNEXION POSTGRESQL
# ============================================================
@st.cache_resource
def get_engine():
    return create_engine("postgresql://postgres:root@localhost:5432/pfe_ecommerce")

engine = get_engine()

def query(sql):
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🛍️ PFE E-commerce V2")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", [
    "🏠 Vue Générale",
    "📊 Analyse RFM",
    "🤖 Segmentation ML",
    "💬 Sentiments NLP",
    "🚨 Agents IA",
    "👥 Nouveaux Clients",
    "🔍 Profil Client",
    "🧠 Chatbot IA"
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"🕐 **{datetime.now().strftime('%d/%m/%Y %H:%M')}**")

# ============================================================
# PAGE 1 — VUE GÉNÉRALE
# ============================================================
if page == "🏠 Vue Générale":
    st.title("🏠 Vue Générale — Temps Réel")

    kpis = query("""
        SELECT SUM(total_amount) as ca_total,
               COUNT(*) as nb_commandes,
               AVG(total_amount) as panier_moyen
        FROM orders WHERE order_status != 'cancelled'
    """).iloc[0]

    nb_clients  = query("SELECT COUNT(*) as n FROM customers").iloc[0]['n']
    nb_retours  = query("SELECT COUNT(*) as n FROM returns_refunds").iloc[0]['n']
    nb_tickets  = query("SELECT COUNT(*) as n FROM support_tickets").iloc[0]['n']
    nb_nouveaux = query("""
        SELECT COUNT(*) as n FROM customers
        WHERE registration_date::timestamp >= NOW() - INTERVAL '30 days'
    """).iloc[0]['n']

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("💰 Chiffre d'affaires", f"{kpis['ca_total']/1e6:.1f}M €")
    col2.metric("👥 Clients total",       f"{int(nb_clients):,}")
    col3.metric("🛒 Commandes",           f"{int(kpis['nb_commandes']):,}")
    col4.metric("🧺 Panier moyen",        f"{kpis['panier_moyen']:.0f} €")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("↩️ Retours",          f"{int(nb_retours):,}")
    col6.metric("🎫 Tickets support",   f"{int(nb_tickets):,}")
    col7.metric("🆕 Nouveaux (30j)",    f"{int(nb_nouveaux):,}")
    col8.metric("📉 Taux retour",       f"{nb_retours/kpis['nb_commandes']*100:.1f}%")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        ca_mensuel = query("""
            SELECT TO_CHAR(order_date::timestamp, 'YYYY-MM') as mois,
                   SUM(total_amount) as ca
            FROM orders WHERE order_status != 'cancelled'
            GROUP BY mois ORDER BY mois
        """)
        fig = px.area(ca_mensuel, x='mois', y='ca',
                      color_discrete_sequence=['#00ff88'])
        fig.update_traces(fill='tozeroy', fillcolor='rgba(0,255,136,0.1)')
        style_fig(fig, "📈 Chiffre d'affaires mensuel")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        statuts = query("SELECT order_status, COUNT(*) as nb FROM orders GROUP BY order_status")
        fig2 = px.pie(statuts, values='nb', names='order_status',
                      color_discrete_sequence=COLORS, hole=0.4)
        fig2.update_traces(textfont_color='white', textfont_size=13)
        style_fig(fig2, "📊 Statuts des commandes")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("⚡ Événements récents")
    events = query("""
        SELECT e.created_at, e.event_type, e.customer_id,
               c.first_name, e.details
        FROM events e
        LEFT JOIN customers c ON e.customer_id = c.customer_id
        ORDER BY e.created_at DESC LIMIT 20
    """)
    if len(events) > 0:
        st.dataframe(events, use_container_width=True)
    else:
        st.info("Aucun événement enregistré pour le moment")

# ============================================================
# PAGE 2 — ANALYSE RFM
# ============================================================
elif page == "📊 Analyse RFM":
    st.title("📊 Analyse RFM")

    rfm = query("""
        SELECT segment_rfm, COUNT(*) as nb_clients,
               AVG(monetary) as monetary_moyen,
               AVG(recency) as recency_moyenne
        FROM clients_ml
        GROUP BY segment_rfm ORDER BY nb_clients DESC
    """)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(rfm, x='segment_rfm', y='nb_clients',
                     color='segment_rfm',
                     color_discrete_sequence=COLORS,
                     text='nb_clients')
        fig.update_traces(textfont_color='white', textposition='outside')
        style_fig(fig, "👥 Clients par segment RFM")
        fig.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(rfm, x='segment_rfm', y='monetary_moyen',
                      color='segment_rfm',
                      color_discrete_sequence=COLORS,
                      text='monetary_moyen')
        fig2.update_traces(texttemplate='%{text:.0f}€',
                           textposition='outside', textfont_color='white')
        style_fig(fig2, "💰 Monetary moyen par segment")
        fig2.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("📋 Détail segments RFM")
    st.dataframe(rfm, use_container_width=True)

# ============================================================
# PAGE 3 — SEGMENTATION ML
# ============================================================
elif page == "🤖 Segmentation ML":
    st.title("🤖 Segmentation ML — Clusters KMeans")

    clusters = query("""
        SELECT cluster_nom, COUNT(*) as nb_clients,
               AVG(monetary) as monetary_moyen,
               AVG(recency) as recency_moyenne,
               AVG(frequency) as frequency_moyenne
        FROM clients_ml
        GROUP BY cluster_nom ORDER BY monetary_moyen DESC
    """)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(clusters, values='nb_clients', names='cluster_nom',
                     color_discrete_sequence=COLORS, hole=0.4)
        fig.update_traces(textfont_color='white', textfont_size=13)
        style_fig(fig, "🤖 Répartition des clusters")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(clusters,
                          x='recency_moyenne', y='monetary_moyen',
                          size='nb_clients', color='cluster_nom',
                          color_discrete_sequence=COLORS,
                          text='cluster_nom')
        fig2.update_traces(textposition='top center', textfont_color='white')
        style_fig(fig2, "💰 Monetary vs Recency")
        st.plotly_chart(fig2, use_container_width=True)

        # Radar chart
    st.subheader("🕸️ Profil radar des clusters")
    FILL_COLORS = [
        'rgba(0,255,136,0.15)',
        'rgba(0,136,255,0.15)',
        'rgba(255,136,0,0.15)',
        'rgba(255,68,68,0.15)'
    ]
    categories = ['Monetary (k€)', 'Recency (j)', 'Fréquence x10']
    fig3 = go.Figure()
    for i, row in clusters.iterrows():
        vals = [
            float(row['monetary_moyen']) / 1000,
            float(row['recency_moyenne']),
            float(row['frequency_moyenne']) * 10
        ]
        fig3.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            fill='toself',
            name=row['cluster_nom'],
            line_color=COLORS[i % len(COLORS)],
            fillcolor=FILL_COLORS[i % len(FILL_COLORS)]
        ))
    fig3.update_layout(
        polar=dict(
            bgcolor='#0f0f23',
            radialaxis=dict(color='#aaa', gridcolor='#333'),
            angularaxis=dict(color='#fff', gridcolor='#333')
        ),
        paper_bgcolor='#1a1a2e',
        font_color='#fff',
        legend=dict(bgcolor='#1a1a2e', font=dict(color='#fff'))
    )
    st.plotly_chart(fig3, use_container_width=True)

# ============================================================
# PAGE 4 — SENTIMENTS NLP
# ============================================================
elif page == "💬 Sentiments NLP":
    st.title("💬 Analyse des Sentiments NLP")

    sentiments = query("""
        SELECT LOWER(sentiment_predit) as sentiment_predit,
               COUNT(*) as nb,
               AVG(rating) as note_moyenne
        FROM reviews
        GROUP BY LOWER(sentiment_predit)
        ORDER BY nb DESC
    """)

    total = sentiments['nb'].sum()
    col1, col2, col3 = st.columns(3)
    for _, row in sentiments.iterrows():
        s = row['sentiment_predit']
        pct = round(row['nb'] / total * 100, 1)
        emoji = "😊" if s == 'positive' else "😠" if s == 'negative' else "😐"
        if s == 'positive':
            col1.metric(f"{emoji} Positif", f"{int(row['nb']):,}", f"{pct}%")
        elif s == 'negative':
            col2.metric(f"{emoji} Négatif", f"{int(row['nb']):,}", f"{pct}%")
        else:
            col3.metric(f"{emoji} Neutre", f"{int(row['nb']):,}", f"{pct}%")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        fig = px.pie(sentiments, values='nb', names='sentiment_predit',
                     color='sentiment_predit',
                     color_discrete_map={
                         'positive': '#00ff88',
                         'negative': '#ff4444',
                         'neutral':  '#ffcc00'
                     }, hole=0.4)
        fig.update_traces(textfont_color='white', textfont_size=14)
        style_fig(fig, "📊 Répartition des sentiments")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        fig2 = px.bar(sentiments, x='sentiment_predit', y='note_moyenne',
                      color='sentiment_predit',
                      color_discrete_map={
                          'positive': '#00ff88',
                          'negative': '#ff4444',
                          'neutral':  '#ffcc00'
                      }, text='note_moyenne')
        fig2.update_traces(texttemplate='⭐ %{text:.1f}',
                           textposition='outside', textfont_color='white')
        style_fig(fig2, "⭐ Note moyenne par sentiment")
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("💬 Dernières reviews")
    last_reviews = query("""
        SELECT r.review_date, c.first_name, r.rating,
               LOWER(r.sentiment_predit) as sentiment, r.review_text
        FROM reviews r
        LEFT JOIN customers c ON r.customer_id = c.customer_id
        ORDER BY r.review_date::timestamp DESC LIMIT 20
    """)
    for _, r in last_reviews.iterrows():
        s = r['sentiment']
        color  = '#00ff8815' if s == 'positive' else '#ff444415' if s == 'negative' else '#ffcc0015'
        border = '#00ff88'   if s == 'positive' else '#ff4444'   if s == 'negative' else '#ffcc00'
        emoji  = "😊" if s == 'positive' else "😠" if s == 'negative' else "😐"
        st.markdown(f"""
        <div style="background:{color}; border-left:3px solid {border};
                    padding:10px; border-radius:4px; margin-bottom:8px;">
            <b style="color:{border}">{emoji} {s.capitalize()}</b>
            &nbsp;|&nbsp; ⭐ {r['rating']}
            &nbsp;|&nbsp; <span style="color:#aaa">{r['first_name']} — {r['review_date']}</span>
            <br><span style="color:#ddd">{r['review_text']}</span>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# PAGE 5 — AGENTS IA
# ============================================================
elif page == "🚨 Agents IA":
    st.title("🚨 Agents IA — Situations Détectées")

    agents = query("""
        SELECT agent_active, COUNT(*) as nb_clients,
               AVG(monetary) as monetary_moyen,
               SUM(monetary) as revenue_a_risque,
               COUNT(CASE WHEN priorite = 'URGENTE' THEN 1 END) as nb_urgents
        FROM clients_ml
        WHERE agent_active != 'Aucun_agent'
        GROUP BY agent_active ORDER BY nb_clients DESC
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("🤖 Agents actifs",   len(agents))
    col2.metric("👥 Clients ciblés",  f"{int(agents['nb_clients'].sum()):,}")
    col3.metric("💰 Revenue à risque",f"{agents['revenue_a_risque'].sum()/1e6:.1f}M €")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        fig = px.bar(agents, x='agent_active', y='nb_clients',
                     color='agent_active',
                     color_discrete_sequence=COLORS,
                     text='nb_clients')
        fig.update_traces(textfont_color='white', textposition='outside')
        style_fig(fig, "👥 Clients par agent")
        fig.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        fig2 = px.bar(agents, x='agent_active', y='revenue_a_risque',
                      color='agent_active',
                      color_discrete_sequence=COLORS,
                      text='revenue_a_risque')
        fig2.update_traces(texttemplate='%{text:.0f}€',
                           textposition='outside', textfont_color='white')
        style_fig(fig2, "💰 Revenue à risque par agent")
        fig2.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("🔴 Top clients urgents")
    urgents = query("""
        SELECT m.customer_id, c.first_name, c.email,
               m.situation, m.priorite, m.agent_active,
               m.score_criticite, m.monetary, m.recency
        FROM clients_ml m
        LEFT JOIN customers c ON m.customer_id = c.customer_id
        WHERE m.priorite = 'URGENTE'
        ORDER BY m.score_criticite DESC LIMIT 20
    """)
    st.dataframe(urgents, use_container_width=True)

# ============================================================
# PAGE 6 — NOUVEAUX CLIENTS
# ============================================================
elif page == "👥 Nouveaux Clients":
    st.title("👥 Nouveaux Clients — Inscrits via le site")

    nouveaux = query("""
        SELECT c.customer_id, c.first_name, c.last_name, c.email,
               c.registration_date, c.total_spent, c.membership_type,
               m.situation, m.agent_active, m.cluster_nom
        FROM customers c
        LEFT JOIN clients_ml m ON c.customer_id = m.customer_id
        WHERE c.customer_id > 10000
        ORDER BY c.registration_date::timestamp DESC
    """)

    st.metric("🆕 Nouveaux inscrits", len(nouveaux))

    if len(nouveaux) > 0:
        st.subheader("📋 Liste des nouveaux clients")
        st.dataframe(nouveaux, use_container_width=True)

        ids = ','.join(str(i) for i in nouveaux['customer_id'].tolist())
        st.subheader("⚡ Leurs événements")
        events = query(f"""
            SELECT e.created_at, e.event_type, e.customer_id,
                   c.first_name, e.details, e.montant
            FROM events e
            LEFT JOIN customers c ON e.customer_id = c.customer_id
            WHERE e.customer_id IN ({ids})
            ORDER BY e.created_at DESC
        """)
        st.dataframe(events, use_container_width=True)
    else:
        st.info("Aucun nouveau client inscrit via le site pour le moment")

# ============================================================
# PAGE 7 — PROFIL CLIENT
# ============================================================
elif page == "🔍 Profil Client":
    st.title("🔍 Recherche Profil Client")

    customer_id = st.number_input("Entrez l'ID client", min_value=1, value=1)

    if st.button("🔍 Rechercher", type="primary"):
        client = query(f"""
            SELECT c.*, m.cluster_nom, m.situation, m.priorite,
                   m.agent_active, m.score_criticite,
                   m.recency, m.frequency, m.monetary as monetary_rfm,
                   m.pct_positif, m.pct_negatif
            FROM customers c
            LEFT JOIN clients_ml m ON c.customer_id = m.customer_id
            WHERE c.customer_id = {customer_id}
        """)

        if len(client) == 0:
            st.error("❌ Client non trouvé")
        else:
            c = client.iloc[0]

            # Infos principales
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("👤 Nom",        f"{c['first_name']} {c['last_name']}")
            col2.metric("💰 Total dépensé", f"{c['total_spent']:,.0f} €")
            col3.metric("🤖 Cluster",    str(c['cluster_nom']))
            col4.metric("🚨 Situation",  str(c['situation']))

            col5, col6, col7, col8 = st.columns(4)
            col5.metric("⚡ Priorité",   str(c['priorite']))
            col6.metric("🤖 Agent",      str(c['agent_active']))
            col7.metric("📅 Recency",    f"{c['recency']} jours")
            col8.metric("🛒 Fréquence",  f"{c['frequency']} cmd")

            st.markdown("---")
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader("🛒 Dernières commandes")
                commandes = query(f"""
                    SELECT order_id, order_date, order_status,
                           total_amount, payment_status
                    FROM orders WHERE customer_id = {customer_id}
                    ORDER BY order_date::timestamp DESC LIMIT 10
                """)
                st.dataframe(commandes, use_container_width=True)

            with col_right:
                st.subheader("💬 Dernières reviews")
                reviews = query(f"""
                    SELECT review_date, rating,
                           LOWER(sentiment_predit) as sentiment,
                           review_text
                    FROM reviews WHERE customer_id = {customer_id}
                    ORDER BY review_date::timestamp DESC LIMIT 10
                """)
                st.dataframe(reviews, use_container_width=True)

            # Graphe dépenses
            if len(commandes) > 0:
                st.subheader("📈 Évolution des dépenses")
                fig = px.line(commandes, x='order_date', y='total_amount',
                              color_discrete_sequence=['#00ff88'],
                              markers=True)
                style_fig(fig, "Dépenses par commande")
                st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 8 — CHATBOT IA
# ============================================================
elif page == "🧠 Chatbot IA":
    st.title("🧠 Chatbot Business Intelligence")
    st.markdown(
        "<p style='color:#aaa; font-size:16px;'>"
        "Posez vos questions sur les données e-commerce en langage naturel</p>",
        unsafe_allow_html=True
    )

    # Fonction contexte
    def get_chatbot_context():
        try:
            kpis = query("""
                SELECT COUNT(DISTINCT customer_id) as nb_clients,
                       COUNT(*) as nb_commandes,
                       ROUND(SUM(total_amount)::numeric, 0) as ca_total,
                       ROUND(AVG(total_amount)::numeric, 0) as panier_moyen
                FROM orders WHERE order_status != 'cancelled'
            """)
            ca     = f"{float(kpis['ca_total'].iloc[0])/1e6:.1f}M €"
            nb_cmd = f"{int(kpis['nb_commandes'].iloc[0]):,}"
            nb_cli = f"{int(kpis['nb_clients'].iloc[0]):,}"
            panier = f"{float(kpis['panier_moyen'].iloc[0]):.0f} €"
        except:
            ca = nb_cmd = nb_cli = panier = "N/A"

        try:
            agents = query("""
                SELECT agent_active, COUNT(*) as nb_clients,
                       ROUND(SUM(monetary)::numeric, 0) as revenue_a_risque
                FROM clients_ml WHERE agent_active != 'Aucun_agent'
                GROUP BY agent_active ORDER BY nb_clients DESC
            """)
            agents_str = agents.to_string(index=False) if len(agents) > 0 else "Aucun"
        except:
            agents_str = "N/A"

        try:
            clusters = query("""
                SELECT cluster_nom, COUNT(*) as nb_clients,
                       ROUND(AVG(monetary)::numeric, 0) as monetary_moyen,
                       ROUND(AVG(recency)::numeric, 0) as recency_moyenne
                FROM clients_ml
                GROUP BY cluster_nom ORDER BY nb_clients DESC
            """)
            clusters_str = clusters.to_string(index=False) if len(clusters) > 0 else "N/A"
        except:
            clusters_str = "N/A"

        try:
            sentiments = query("""
                SELECT LOWER(sentiment_predit) as sentiment,
                       COUNT(*) as nb,
                       ROUND(AVG(rating)::numeric, 1) as note_moyenne
                FROM reviews GROUP BY LOWER(sentiment_predit)
            """)
            sentiments_str = sentiments.to_string(index=False) if len(sentiments) > 0 else "N/A"
        except:
            sentiments_str = "N/A"

        try:
            top_produits = query("""
                SELECT p.product_name, p.brand,
                       ROUND(p.rating_avg::numeric, 1) as note,
                       SUM(oi.quantity) as total_vendu
                FROM products p
                JOIN order_items oi ON p.product_id = oi.product_id
                GROUP BY p.product_id, p.product_name, p.brand, p.rating_avg
                ORDER BY total_vendu DESC LIMIT 5
            """)
            produits_str = top_produits.to_string(index=False) if len(top_produits) > 0 else "N/A"
        except:
            produits_str = "N/A"

        try:
            nouveaux = query("SELECT COUNT(*) as nb FROM customers WHERE customer_id > 10000")
            nb_nouveaux = int(nouveaux['nb'].iloc[0]) if len(nouveaux) > 0 else 0
        except:
            nb_nouveaux = 0

        return f"""Tu es un assistant Business Intelligence expert en e-commerce.
Tu analyses les données réelles d'une boutique en ligne.
Réponds TOUJOURS en français, avec des emojis et une mise en forme claire.

📊 KPIs PRINCIPAUX :
- Chiffre d'affaires total : {ca}
- Nombre de clients : {nb_cli}
- Nombre de commandes : {nb_cmd}
- Panier moyen : {panier}
- Nouveaux clients via site : {nb_nouveaux}

🤖 AGENTS IA ACTIFS :
{agents_str}

👥 CLUSTERS ML :
{clusters_str}

💬 SENTIMENTS :
{sentiments_str}

🏆 TOP 5 PRODUITS :
{produits_str}

Utilise UNIQUEMENT ces données pour répondre. Sois précis et professionnel."""

    # Exemples
    with st.expander("💡 Exemples de questions"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            - 📊 Quel est le chiffre d'affaires total ?
            - 👥 Combien de clients sont à risque ?
            - 🤖 Quels agents IA sont actifs ?
            - 💬 Comment sont les sentiments ?
            """)
        with col2:
            st.markdown("""
            - 🏆 Quels sont les meilleurs produits ?
            - 💡 Comment fidéliser les clients VIP ?
            - 📉 Comment réduire le taux de retour ?
            - 🎯 Quelle stratégie pour les Champions ?
            """)

    st.markdown("---")

    # Initialiser session chatbot
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "chat_context" not in st.session_state:
        with st.spinner("📊 Chargement des données..."):
            st.session_state.chat_context = get_chatbot_context()

    # Bouton reset
    col1, col2 = st.columns([8, 1])
    with col2:
        if st.button("🗑️ Reset"):
            st.session_state.chat_messages = []
            st.session_state.chat_context = get_chatbot_context()
            st.rerun()

    # Message de bienvenue
    if len(st.session_state.chat_messages) == 0:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("""
            👋 **Bonjour ! Je suis votre assistant BI e-commerce.**

            Je suis connecté à votre base PostgreSQL en temps réel.
            Posez-moi n'importe quelle question sur vos données !
            """)

    # Historique
    for msg in st.session_state.chat_messages:
        avatar = "🧑" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # Input
    if prompt := st.chat_input("💬 Posez votre question sur les données..."):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤔 Analyse en cours..."):
                try:
                    messages_ollama = [
                        {"role": "system", "content": st.session_state.chat_context}
                    ]
                    for msg in st.session_state.chat_messages[:-1]:
                        messages_ollama.append({
                            "role": msg["role"],
                            "content": msg["content"]
                        })
                    messages_ollama.append({
                        "role": "user",
                        "content": prompt
                    })
                    response = ollama.chat(
                        model="mistral",
                        messages=messages_ollama
                    )
                    answer = response['message']['content']
                    st.markdown(answer)
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                except Exception as e:
                    st.error(f"❌ Erreur Ollama : {e}")
                    st.info("💡 Vérifiez qu'Ollama tourne : `ollama serve`")