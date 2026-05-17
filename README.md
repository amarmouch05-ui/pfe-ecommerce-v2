# 🛍️ PFE E-commerce V2 — Système Intelligent d'Analyse Comportementale

## 📋 Description
Système complet d'analyse comportementale e-commerce avec ML, NLP et agents IA automatisés.

## 🏗️ Stack Technique
- **Backend** : FastAPI + PostgreSQL
- **Frontend** : React + Material UI
- **Dashboard** : Streamlit
- **Chatbot** : Ollama (Mistral 7B)
- **Agents IA** : n8n
- **ML** : KMeans, RFM, NLP (VADER + TextBlob)

## 🚀 Lancement

### Prérequis
- Python 3.x
- Node.js v18+
- PostgreSQL 16+
- Ollama
- n8n

### Installation

#### Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

#### Frontend
```bash
cd frontend
npm install
npm start
```

#### Dashboard
```bash
streamlit run phase6_dashboard_v2.py
```

#### Chatbot
```bash
ollama serve
streamlit run chatbot_ollama.py --server.port 8502
```

## 🌍 URLs
| Service | URL |
|---------|-----|
| Site React | http://localhost:3000 |
| API FastAPI | http://localhost:8000 |
| Dashboard | http://localhost:8501 |
| Chatbot | http://localhost:8502 |
| n8n | http://localhost:5678 |

## 👤 Auteur
**Zakariya Amarmouch** — PFE 2026