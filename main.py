"""
🎯 API de Segmentación de Clientes — K-Means
Marketing Analytics: Precios y Promociones
Profesor: MCSE Julio Marchena Ramírez

Stack: FastAPI + Joblib + Railway
Consumidor: Microsoft Copilot Studio

Endpoints:
  POST /predict    → Predice el cluster de un cliente
  GET  /segments   → Devuelve info de todos los segmentos
  GET  /health     → Health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

# ============================================================
# CONFIGURACIÓN
# ============================================================

app = FastAPI(
    title="API Segmentación de Clientes",
    description="K-Means Clustering para Marketing Analytics — CENTRUM PUCP",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# CARGAR MODELO
# ============================================================

MODEL_PATH = os.getenv("MODEL_PATH", "kmeans_customers.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Modelo cargado: {MODEL_PATH}")
    print(f"   Clusters: {model.n_clusters}")
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    model = None

# ============================================================
# DEFINICIÓN DE SEGMENTOS (interpretación de negocio)
# ============================================================

SEGMENT_INFO = {
    0: {
        "cluster": 1,
        "nombre": "Cuidadosos",
        "perfil": "Ingreso alto, gasto bajo",
        "descripcion": "Clientes con buen poder adquisitivo pero conservadores en sus compras. Buscan valor y calidad antes de gastar.",
        "estrategia_pricing": "Ofertas de valor percibido, bundles premium, cashback por fidelidad",
        "estrategia_promocion": "Email marketing con contenido educativo, comparativas de valor, garantías extendidas",
        "color": "#E53935"
    },
    1: {
        "cluster": 2,
        "nombre": "Estándar",
        "perfil": "Ingreso medio, gasto medio",
        "descripcion": "El grueso del mercado. Clientes con comportamiento de compra regular y predecible.",
        "estrategia_pricing": "Precios competitivos de mercado, descuentos progresivos por volumen",
        "estrategia_promocion": "Programas de puntos, upselling gradual, cross-selling de categorías complementarias",
        "color": "#1E88E5"
    },
    2: {
        "cluster": 3,
        "nombre": "Target Ideal",
        "perfil": "Ingreso alto, gasto alto",
        "descripcion": "Los clientes más valiosos. Alto poder adquisitivo y alta disposición a gastar. Prioridad máxima para fidelización.",
        "estrategia_pricing": "Precios premium justificados con experiencia exclusiva, acceso VIP, lanzamientos anticipados",
        "estrategia_promocion": "Programa de fidelización premium, eventos exclusivos, atención personalizada, experiencias",
        "color": "#43A047"
    },
    3: {
        "cluster": 4,
        "nombre": "Sensibles al precio",
        "perfil": "Ingreso bajo, gasto bajo",
        "descripcion": "Clientes con recursos limitados y gasto conservador. Muy sensibles al precio y buscan las mejores ofertas.",
        "estrategia_pricing": "Productos entry-level, financiamiento sin intereses, precios de penetración",
        "estrategia_promocion": "Descuentos por temporada, cupones, ofertas flash de fin de mes, combos económicos",
        "color": "#00ACC1"
    },
    4: {
        "cluster": 5,
        "nombre": "Impulsivos",
        "perfil": "Ingreso bajo, gasto alto",
        "descripcion": "Clientes que gastan más de lo que su ingreso sugeriría. Compras emocionales e impulsivas. Alto riesgo de churn.",
        "estrategia_pricing": "Promociones flash por tiempo limitado, descuentos de impulso, ofertas del día",
        "estrategia_promocion": "Push notifications, urgencia (últimas unidades), Social proof, FOMO marketing",
        "color": "#8E24AA"
    }
}

# ============================================================
# SCHEMAS
# ============================================================

class CustomerInput(BaseModel):
    annual_income: float = Field(..., ge=0, le=200, description="Ingreso anual en miles de dólares (k$)")
    spending_score: float = Field(..., ge=1, le=100, description="Spending Score (1-100)")

class PredictionResponse(BaseModel):
    cluster: int
    nombre: str
    perfil: str
    descripcion: str
    estrategia_pricing: str
    estrategia_promocion: str
    annual_income: float
    spending_score: float

class SegmentSummary(BaseModel):
    cluster: int
    nombre: str
    perfil: str
    descripcion: str
    estrategia_pricing: str
    estrategia_promocion: str
    centroide_income: float
    centroide_score: float

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "api": "Segmentación de Clientes — K-Means",
        "version": "1.0.0",
        "curso": "Marketing Analytics: Precios y Promociones",
        "endpoints": ["/predict", "/segments", "/health"]
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "clusters": model.n_clusters if model else 0
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_cluster(customer: CustomerInput):
    """
    Predice a qué segmento pertenece un cliente según su ingreso y spending score.

    Ejemplo de uso desde Copilot Studio:
    "¿A qué segmento pertenece un cliente que gana 70k y tiene un spending score de 85?"
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")

    # Preparar input y predecir
    X_input = np.array([[customer.annual_income, customer.spending_score]])
    cluster_id = int(model.predict(X_input)[0])

    # Obtener info del segmento
    info = SEGMENT_INFO[cluster_id]

    return PredictionResponse(
        cluster=info["cluster"],
        nombre=info["nombre"],
        perfil=info["perfil"],
        descripcion=info["descripcion"],
        estrategia_pricing=info["estrategia_pricing"],
        estrategia_promocion=info["estrategia_promocion"],
        annual_income=customer.annual_income,
        spending_score=customer.spending_score
    )

@app.get("/segments", response_model=list[SegmentSummary])
def get_all_segments():
    """
    Devuelve información de todos los segmentos con sus centroides.

    Ejemplo de uso desde Copilot Studio:
    "¿Cuáles son los segmentos de clientes?" / "Descríbeme todos los clusters"
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")

    results = []
    for cluster_id in range(model.n_clusters):
        info = SEGMENT_INFO[cluster_id]
        centroid = model.cluster_centers_[cluster_id]
        results.append(SegmentSummary(
            cluster=info["cluster"],
            nombre=info["nombre"],
            perfil=info["perfil"],
            descripcion=info["descripcion"],
            estrategia_pricing=info["estrategia_pricing"],
            estrategia_promocion=info["estrategia_promocion"],
            centroide_income=round(float(centroid[0]), 1),
            centroide_score=round(float(centroid[1]), 1)
        ))

    return results

# ============================================================
# PARA DESARROLLO LOCAL
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
