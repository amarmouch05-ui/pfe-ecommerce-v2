from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from jose import jwt
from datetime import datetime, timedelta
import hashlib
import secrets
from database import get_db
from utils.ml_utils import recalcul_automatique

router = APIRouter()

SECRET_KEY = "pfe2024secretkey"
ALGORITHM = "HS256"

def hash_password(password: str):
    """Hash simple avec SHA256 + salt"""
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256(f"{salt}{password}".encode()).hexdigest()
    return f"{salt}:{hashed}"

def verify_password(plain: str, stored: str):
    """Vérifier le mot de passe"""
    try:
        salt, hashed = stored.split(":")
        return hashlib.sha256(f"{salt}{plain}".encode()).hexdigest() == hashed
    except:
        return False

def create_token(data: dict):
    to_encode = data.copy()
    to_encode["exp"] = datetime.utcnow() + timedelta(days=7)
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

@router.post("/register")
def register(body: dict, db: Session = Depends(get_db)):
    email = body.get("email")
    password = body.get("password")
    first_name = body.get("first_name", "Nouveau")
    last_name = body.get("last_name", "Client")

    # Vérifier si email existe déjà
    existing = db.execute(text(
        f"SELECT user_id FROM users WHERE email = '{email}'"
    )).fetchone()
    if existing:
        raise HTTPException(status_code=400, detail="Email déjà utilisé")

    # Créer le client dans customers
    result = db.execute(text(f"""
        INSERT INTO customers (first_name, last_name, email, gender, age,
            country, city, registration_date, customer_segment, loyalty_score,
            total_spent, avg_order_value, churn_risk_score, device_type,
            membership_type, days_since_registration, days_since_last_login)
        VALUES ('{first_name}', '{last_name}', '{email}', 'Unknown', 25,
            'Morocco', 'Rabat', NOW(), 'Nouveau', 0, 0, 0, 0.5,
            'desktop', 'standard', 0, 0)
        RETURNING customer_id
    """))
    db.commit()
    customer_id = result.fetchone()[0]

    # Créer le compte user
    hashed = hash_password(password)
    db.execute(text(f"""
        INSERT INTO users (customer_id, email, hashed_password)
        VALUES ({customer_id}, '{email}', '{hashed}')
    """))
    db.commit()

    # Logger l'événement
    db.execute(text(f"""
        INSERT INTO events (customer_id, event_type, details)
        VALUES ({customer_id}, 'inscription', 'Nouveau client inscrit')
    """))
    db.commit()

    token = create_token({"customer_id": customer_id, "email": email})
    return {
        "token": token,
        "customer_id": customer_id,
        "first_name": first_name,
        "email": email
    }

@router.post("/login")
def login(body: dict, db: Session = Depends(get_db)):
    email = body.get("email")
    password = body.get("password")

    user = db.execute(text(f"""
        SELECT u.user_id, u.hashed_password, u.customer_id, c.first_name
        FROM users u
        JOIN customers c ON u.customer_id = c.customer_id
        WHERE u.email = '{email}'
    """)).fetchone()

    if not user or not verify_password(password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Email ou mot de passe incorrect")

    # Logger l'événement
    db.execute(text(f"""
        INSERT INTO events (customer_id, event_type, details)
        VALUES ({user.customer_id}, 'login', 'Connexion client')
    """))
    db.commit()

    # Recalcul ML automatique à chaque connexion
    recalcul_automatique(user.customer_id, db)

    token = create_token({"customer_id": user.customer_id, "email": email})
    return {
        "token": token,
        "customer_id": user.customer_id,
        "first_name": user.first_name,
        "email": email
    }