import streamlit as st
from sqlalchemy import create_engine, text
import pandas as pd
import ollama

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Chatbot IA — PFE E-commerce",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    /* Fond général */
    .stApp { background-color: #0a0a0a; }
    .main { background-color: #0a0a0a; }

    /* Titre */
    h1 { color: #00ff88 !important; font-family: 'DM Sans', sans-serif; }
    h2, h3 { color: #ffffff !important; }

    /* Messages chat */
    .stChatMessage {
        background-color: #1a1a2e !important;
        border-radius: 12px !important;
        border: 1px solid #2a2a4a !important;
        padding: 12px !important;
        margin-bottom: 8px !important;
    }

    /* Texte dans les messages */
    .stChatMessage p {
        color: #e0e0e0 !important;
        font-size: 15px !important;
        line-height: 1.7 !important;
    }

    /* Input chat */
    .stChatInput textarea {
        background-color: #1a1a2e !important;
        color: #ffffff !important;
        border: 1px solid #00ff88 !important;
        border-radius: 12px !important;
        font-size: 15px !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a1a2e !important;
        border-right: 1px solid #00ff88 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1a1a2e !important;
        color: #00ff88 !important;
        border: 1px solid #333 !important;
        border-radius: 8px !important;
    }
    .streamlit-expanderContent {
        background-color: #0f0f23 !important;
        color: #cccccc !important;
    }

    /* Bouton reset */
    .stButton button {
        background-color: #ff4444 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
    }

    /* Spinner */
    .stSpinner { color: #00ff88 !important; }

    /* Métriques sidebar */
    div[data-testid="stMetricValue"] { color: #00ff88 !important; font-size: 1.4rem !important; }
    div[data-testid="stMetricLabel"] { color: #aaaaaa !important; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONNEXION POSTGRESQL
# ============================================================
@st.cache_resource
def get_engine():
    return create_engine(
        "postgresql://postgres:root@localhost:5432/pfe_ecommerce",
        connect_args={"client_encoding": "utf8"}
    )

engine = get_engine()

def query(sql):
    try:
        with engine.connect() as conn:
            return pd.read_sql(text(sql), conn)
    except Exception as e:
        return pd.DataFrame()

# ============================================================
# RÉCUPÉRER LE CONTEXTE
# ============================================================
def get_context():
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
    except Exception as e:
        ca = nb_cmd = nb_cli = panier = "N/A"

    try:
        agents = query("""
            SELECT agent_active,
                   COUNT(*) as nb_clients,
                   ROUND(SUM(monetary)::numeric, 0) as revenue_a_risque
            FROM clients_ml
            WHERE agent_active != 'Aucun_agent'
            GROUP BY agent_active ORDER BY nb_clients DESC
        """)
        agents_str = agents.to_string(index=False) if len(agents) > 0 else "Aucun"
    except:
        agents_str = "N/A"

    try:
        clusters = query("""
            SELECT cluster_nom,
                   COUNT(*) as nb_clients,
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
        retours = query("""
            SELECT return_reason, COUNT(*) as nb
            FROM returns_refunds
            GROUP BY return_reason ORDER BY nb DESC LIMIT 5
        """)
        retours_str = retours.to_string(index=False) if len(retours) > 0 else "N/A"
    except:
        retours_str = "N/A"

    try:
        nouveaux = query("SELECT COUNT(*) as nb FROM customers WHERE customer_id > 10000")
        nb_nouveaux = int(nouveaux['nb'].iloc[0]) if len(nouveaux) > 0 else 0
    except:
        nb_nouveaux = 0

    try:
        rfm = query("""
            SELECT segment_rfm, COUNT(*) as nb
            FROM clients_ml
            GROUP BY segment_rfm ORDER BY nb DESC LIMIT 5
        """)
        rfm_str = rfm.to_string(index=False) if len(rfm) > 0 else "N/A"
    except:
        rfm_str = "N/A"

    context = f"""Tu es un assistant Business Intelligence expert en e-commerce.
Tu analyses les données réelles d'une boutique en ligne.
Réponds TOUJOURS en français, avec des emojis et une mise en forme claire.
Voici les données actuelles de la boutique :

📊 KPIs PRINCIPAUX :
- Chiffre d'affaires total : {ca}
- Nombre de clients total : {nb_cli}
- Nombre de commandes : {nb_cmd}
- Panier moyen : {panier}
- Nouveaux clients inscrits via le site web : {nb_nouveaux}

🤖 AGENTS IA ACTIFS (clients ciblés par situation) :
{agents_str}

👥 CLUSTERS ML (segmentation comportementale) :
{clusters_str}

📊 SEGMENTS RFM :
{rfm_str}

💬 SENTIMENTS DES REVIEWS CLIENTS :
{sentiments_str}

🏆 TOP 5 PRODUITS LES PLUS VENDUS :
{produits_str}

↩️ TOP RAISONS DE RETOUR PRODUIT :
{retours_str}

IMPORTANT : Utilise UNIQUEMENT ces données pour répondre.
Si tu ne sais pas, dis-le clairement.
Sois précis, concis et professionnel."""

    return context

# ============================================================
# SIDEBAR — KPIs rapides
# ============================================================
with st.sidebar:
    st.markdown("## 🛍️ PFE E-commerce")
    st.markdown("---")

    try:
        kpis = query("""
            SELECT ROUND(SUM(total_amount)::numeric/1000000, 1) as ca,
                   COUNT(DISTINCT customer_id) as nb_clients,
                   COUNT(*) as nb_commandes
            FROM orders WHERE order_status != 'cancelled'
        """)
        st.metric("💰 CA Total", f"{float(kpis['ca'].iloc[0])}M €")
        st.metric("👥 Clients", f"{int(kpis['nb_clients'].iloc[0]):,}")
        st.metric("🛒 Commandes", f"{int(kpis['nb_commandes'].iloc[0]):,}")
    except:
        st.warning("Connexion DB...")

    st.markdown("---")

    try:
        urgents = query("""
            SELECT COUNT(*) as nb FROM clients_ml WHERE priorite = 'URGENTE'
        """)
        st.metric("🔴 Urgents", f"{int(urgents['nb'].iloc[0]):,}")
    except:
        pass

    try:
        nouveaux = query("SELECT COUNT(*) as nb FROM customers WHERE customer_id > 10000")
        st.metric("🆕 Nouveaux", f"{int(nouveaux['nb'].iloc[0])}")
    except:
        pass

    st.markdown("---")
    st.markdown("**🤖 Modèle :** Mistral 7B")
    st.markdown("**🗄️ DB :** PostgreSQL")
    st.markdown("**⚡ Mode :** Local (Ollama)")

# ============================================================
# INTERFACE PRINCIPALE
# ============================================================
st.title("🤖 Chatbot Business Intelligence")
st.markdown(
    "<p style='color:#aaa; font-size:16px;'>"
    "Posez vos questions sur les données e-commerce en langage naturel</p>",
    unsafe_allow_html=True
)

# Exemples
with st.expander("💡 Exemples de questions — cliquez pour voir"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **📊 Analytique :**
        - Quel est le chiffre d'affaires total ?
        - Combien de clients sont à risque de churn ?
        - Quels segments RFM sont les plus importants ?

        **🤖 Agents IA :**
        - Quels agents IA sont les plus actifs ?
        - Combien de revenue est à risque ?
        - Qui sont les clients VIP inactifs ?
        """)
    with col2:
        st.markdown("""
        **💬 Qualité :**
        - Comment sont les sentiments des clients ?
        - Quelles sont les raisons de retour principales ?
        - Quels produits ont les meilleures notes ?

        **💡 Stratégie :**
        - Comment fidéliser les clients perdus ?
        - Que recommandes-tu pour améliorer les ventes ?
        - Comment réduire le taux de retour ?
        """)

st.markdown("---")

# Initialiser session
if "messages" not in st.session_state:
    st.session_state.messages = []
if "context" not in st.session_state:
    with st.spinner("📊 Chargement des données depuis PostgreSQL..."):
        st.session_state.context = get_context()
    st.success("✅ Données chargées !")

# Bouton reset
col_title, col_btn = st.columns([8, 1])
with col_btn:
    if st.button("🗑️ Reset"):
        st.session_state.messages = []
        st.session_state.context = get_context()
        st.rerun()

# Afficher historique
for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# Message de bienvenue
if len(st.session_state.messages) == 0:
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown("""
        👋 **Bonjour ! Je suis votre assistant BI e-commerce.**

        Je suis connecté à votre base de données PostgreSQL en temps réel.
        Je peux répondre à toutes vos questions sur :

        - 📊 Les KPIs et le chiffre d'affaires
        - 👥 La segmentation clients (RFM + ML)
        - 🚨 Les situations critiques et agents IA
        - 💬 Les sentiments et avis clients
        - 🏆 Les performances produits

        **Comment puis-je vous aider ?**
        """)

# Input
if prompt := st.chat_input("💬 Posez votre question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🤔 Analyse en cours..."):
            try:
                messages_ollama = [
                    {"role": "system", "content": st.session_state.context}
                ]
                for msg in st.session_state.messages[:-1]:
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
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"❌ Erreur : {e}")
                st.info("💡 Vérifiez qu'Ollama tourne avec : `ollama serve`")