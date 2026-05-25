"""
API de Reconhecimento de Imagens - CIFAR-10
Prof. Dr. André Luiz da Silva - Inteligência Artificial I - UNIARA

Endpoints:
  POST /predict        → Recebe uma imagem e retorna a classe prevista
  POST /predict/batch  → Recebe múltiplas imagens e retorna as classes
  GET  /classes        → Lista todas as classes disponíveis
  GET  /health         → Verifica o status da API e do modelo
  GET  /               → Interface web para testes
"""

import io
import os
import time
import logging
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from typing import List
from pydantic import BaseModel

# ──────────────────────────────────────────────
# Configuração de logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Inicialização da aplicação
# ──────────────────────────────────────────────
app = FastAPI(
    title="CIFAR-10 Image Recognition API",
    description=(
        "API para reconhecimento de imagens usando CNN treinada com o dataset CIFAR-10. "
        "Desenvolvida para a disciplina de Inteligência Artificial I - UNIARA."
    ),
    version="1.0.0",
    contact={
        "name": "Prof. Dr. André Luiz da Silva",
    },
)

# CORS — permite acesso de qualquer origem (ajuste em produção)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Constantes do modelo
# ──────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "modelo_cifar10.h5")
IMAGE_SIZE = (32, 32)           # Tamanho esperado pelo modelo
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
MAX_FILE_SIZE_MB = 5

CLASS_NAMES = [
    "avião",
    "automóvel",
    "pássaro",
    "gato",
    "cervo",
    "cachorro",
    "sapo",
    "cavalo",
    "navio",
    "caminhão",
]

# ──────────────────────────────────────────────
# Carregamento do modelo (lazy — só na 1ª requisição)
# ──────────────────────────────────────────────
_model = None


def get_model():
    """Retorna o modelo carregado, inicializando-o na primeira chamada."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Modelo '{MODEL_PATH}' não encontrado. "
                "Execute o notebook de treinamento primeiro e coloque o arquivo .h5 "
                "no mesmo diretório desta API."
            )
        logger.info(f"Carregando modelo: {MODEL_PATH}")
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        logger.info("Modelo carregado com sucesso.")
    return _model


# ──────────────────────────────────────────────
# Utilitários de pré-processamento
# ──────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Converte bytes de imagem para o array esperado pelo modelo:
      - Redimensiona para 32×32
      - Converte para RGB
      - Normaliza para [0, 1]
      - Adiciona dimensão de batch
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # (1, 32, 32, 3)
    return img_array


def validate_image(file: UploadFile) -> None:
    """Valida tipo e tamanho do arquivo."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Tipo de arquivo não suportado: '{file.content_type}'. "
                f"Aceitos: {', '.join(ALLOWED_TYPES)}"
            ),
        )


def build_prediction_result(prediction: np.ndarray, filename: str = None) -> dict:
    """Monta o dicionário de resposta com classe, confiança e ranking completo."""
    predicted_idx = int(np.argmax(prediction))
    confidence = float(prediction[predicted_idx])

    ranking = [
        {"classe": CLASS_NAMES[i], "confianca": round(float(prediction[i]), 4)}
        for i in np.argsort(prediction)[::-1]
    ]

    result = {
        "classe_prevista": CLASS_NAMES[predicted_idx],
        "indice_classe": predicted_idx,
        "confianca": round(confidence, 4),
        "confianca_pct": f"{confidence * 100:.2f}%",
        "ranking": ranking,
    }
    if filename:
        result["arquivo"] = filename
    return result


# ──────────────────────────────────────────────
# Schemas de resposta
# ──────────────────────────────────────────────
class PredictionResponse(BaseModel):
    classe_prevista: str
    indice_classe: int
    confianca: float
    confianca_pct: str
    ranking: list
    arquivo: str = None
    tempo_inferencia_ms: float = None


class HealthResponse(BaseModel):
    status: str
    modelo_carregado: bool
    modelo_path: str
    classes: list


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Utilitários"])
def health_check():
    """Verifica se a API e o modelo estão funcionando corretamente."""
    modelo_ok = _model is not None
    return {
        "status": "ok" if modelo_ok else "modelo não carregado (será carregado na primeira predição)",
        "modelo_carregado": modelo_ok,
        "modelo_path": MODEL_PATH,
        "classes": CLASS_NAMES,
    }


@app.get("/classes", tags=["Utilitários"])
def list_classes():
    """Retorna a lista de todas as classes reconhecidas pelo modelo."""
    return {
        "total": len(CLASS_NAMES),
        "classes": [
            {"indice": i, "nome": nome} for i, nome in enumerate(CLASS_NAMES)
        ],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predição"])
async def predict(file: UploadFile = File(..., description="Imagem JPG ou PNG para classificar")):
    """
    Recebe uma imagem e retorna a classe CIFAR-10 prevista pelo modelo CNN.

    - A imagem será redimensionada automaticamente para 32×32 pixels.
    - A resposta inclui a classe prevista, confiança e o ranking completo das 10 classes.
    """
    validate_image(file)

    image_bytes = await file.read()

    # Limite de tamanho
    if len(image_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Arquivo muito grande. Limite: {MAX_FILE_SIZE_MB}MB."
        )

    try:
        img_array = preprocess_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao processar imagem: {str(e)}")

    model = get_model()

    t0 = time.perf_counter()
    prediction = model.predict(img_array, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    result = build_prediction_result(prediction, filename=file.filename)
    result["tempo_inferencia_ms"] = round(elapsed_ms, 2)

    logger.info(
        f"[PREDICT] arquivo={file.filename} | "
        f"classe={result['classe_prevista']} | "
        f"confianca={result['confianca_pct']} | "
        f"tempo={elapsed_ms:.1f}ms"
    )
    return result


@app.post("/predict/batch", tags=["Predição"])
async def predict_batch(
    files: List[UploadFile] = File(..., description="Lista de imagens para classificar")
):
    """
    Recebe múltiplas imagens e retorna as previsões para cada uma.

    - Máximo de 10 imagens por requisição.
    - Cada imagem é processada individualmente.
    """
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Máximo de 10 imagens por requisição.")

    model = get_model()
    results = []

    for file in files:
        try:
            validate_image(file)
            image_bytes = await file.read()
            img_array = preprocess_image(image_bytes)

            t0 = time.perf_counter()
            prediction = model.predict(img_array, verbose=0)[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000

            result = build_prediction_result(prediction, filename=file.filename)
            result["tempo_inferencia_ms"] = round(elapsed_ms, 2)
            result["erro"] = None
        except HTTPException as e:
            result = {"arquivo": file.filename, "erro": e.detail}
        except Exception as e:
            result = {"arquivo": file.filename, "erro": str(e)}

        results.append(result)

    return {"total": len(results), "resultados": results}


# ──────────────────────────────────────────────
# Interface Web (para testes rápidos)
# ──────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["Interface"])
def index():
    """Interface web para testar o modelo diretamente no navegador."""
    html = """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>CIFAR-10 Reconhecimento de Imagens</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', sans-serif;
      background: #0f1117;
      color: #e0e0e0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 40px 16px;
    }
    h1 {
      font-size: 2rem;
      color: #7dd3fc;
      margin-bottom: 6px;
      letter-spacing: -0.5px;
    }
    .subtitle { color: #94a3b8; font-size: 0.9rem; margin-bottom: 36px; }
    .card {
      background: #1e2130;
      border: 1px solid #2d3348;
      border-radius: 16px;
      padding: 32px;
      width: 100%;
      max-width: 560px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .drop-zone {
      border: 2px dashed #3b4a6b;
      border-radius: 12px;
      padding: 40px;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s;
      margin-bottom: 20px;
    }
    .drop-zone:hover, .drop-zone.drag-over {
      border-color: #7dd3fc;
      background: #1a2744;
    }
    .drop-zone input { display: none; }
    .drop-zone svg { margin-bottom: 12px; opacity: 0.5; }
    .drop-zone p { color: #94a3b8; font-size: 0.9rem; }
    #preview {
      width: 100%;
      max-height: 200px;
      object-fit: contain;
      border-radius: 8px;
      display: none;
      margin-bottom: 16px;
    }
    button {
      width: 100%;
      padding: 14px;
      background: #2563eb;
      color: white;
      border: none;
      border-radius: 10px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }
    button:hover:not(:disabled) { background: #1d4ed8; }
    button:disabled { background: #374151; cursor: not-allowed; }
    #result {
      margin-top: 24px;
      display: none;
    }
    .result-header {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }
    .result-class {
      font-size: 1.6rem;
      font-weight: 700;
      color: #7dd3fc;
      text-transform: capitalize;
    }
    .result-conf {
      font-size: 0.85rem;
      background: #1a3a2a;
      color: #4ade80;
      padding: 4px 10px;
      border-radius: 20px;
    }
    .bar-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.8rem;
      color: #94a3b8;
      margin-bottom: 4px;
      text-transform: capitalize;
    }
    .bar-bg {
      background: #2d3348;
      border-radius: 6px;
      height: 8px;
      margin-bottom: 10px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 6px;
      background: #2563eb;
      transition: width 0.5s ease;
    }
    .bar-fill.top { background: #7dd3fc; }
    .info { font-size: 0.75rem; color: #64748b; margin-top: 16px; text-align: center; }
    .spinner {
      display: none;
      width: 24px; height: 24px;
      border: 3px solid #2d3348;
      border-top-color: #7dd3fc;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
      margin: 0 auto 12px;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error { color: #f87171; background: #2d1a1a; border-radius: 8px; padding: 12px; margin-top: 16px; font-size: 0.9rem; }
    .ms-badge { font-size: 0.75rem; color: #64748b; margin-left: auto; }
  </style>
</head>
<body>
  <h1>🧠 CIFAR-10 Classifier</h1>
  <p class="subtitle">CNN — Inteligência Artificial I &nbsp;·&nbsp; UNIARA</p>

  <div class="card">
    <div class="drop-zone" id="dropZone">
      <input type="file" id="fileInput" accept="image/*" />
      <svg width="40" height="40" fill="none" stroke="#7dd3fc" stroke-width="1.5" viewBox="0 0 24 24">
        <path d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14M14 8h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"/>
      </svg>
      <p>Clique ou arraste uma imagem aqui</p>
      <p style="margin-top:6px;font-size:0.78rem">JPG, PNG, WEBP · máx. 5MB</p>
    </div>

    <img id="preview" src="" alt="Preview" />
    <div class="spinner" id="spinner"></div>

    <button id="btnPredict" disabled>Classificar Imagem</button>

    <div id="result">
      <div class="result-header">
        <div class="result-class" id="resultClass">—</div>
        <div class="result-conf" id="resultConf">—</div>
        <div class="ms-badge" id="resultMs"></div>
      </div>
      <div id="bars"></div>
      <div class="info">O modelo foi treinado com imagens 32×32px do dataset CIFAR-10.</div>
    </div>

    <div class="error" id="error" style="display:none"></div>
  </div>

  <script>
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const preview = document.getElementById('preview');
    const btn = document.getElementById('btnPredict');
    const spinner = document.getElementById('spinner');
    const result = document.getElementById('result');
    const errorDiv = document.getElementById('error');
    let selectedFile = null;

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', e => {
      e.preventDefault();
      dropZone.classList.remove('drag-over');
      handleFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));

    function handleFile(file) {
      if (!file) return;
      selectedFile = file;
      preview.src = URL.createObjectURL(file);
      preview.style.display = 'block';
      btn.disabled = false;
      result.style.display = 'none';
      errorDiv.style.display = 'none';
    }

    btn.addEventListener('click', async () => {
      if (!selectedFile) return;
      btn.disabled = true;
      spinner.style.display = 'block';
      result.style.display = 'none';
      errorDiv.style.display = 'none';

      const formData = new FormData();
      formData.append('file', selectedFile);

      try {
        const res = await fetch('/predict', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Erro desconhecido');

        document.getElementById('resultClass').textContent = data.classe_prevista;
        document.getElementById('resultConf').textContent = data.confianca_pct;
        document.getElementById('resultMs').textContent = data.tempo_inferencia_ms + ' ms';

        const bars = document.getElementById('bars');
        bars.innerHTML = '';
        data.ranking.forEach((item, i) => {
          const pct = (item.confianca * 100).toFixed(1);
          bars.innerHTML += `
            <div class="bar-label"><span>${item.classe}</span><span>${pct}%</span></div>
            <div class="bar-bg"><div class="bar-fill ${i===0?'top':''}" style="width:${pct}%"></div></div>
          `;
        });

        result.style.display = 'block';
      } catch (err) {
        errorDiv.textContent = '⚠️ ' + err.message;
        errorDiv.style.display = 'block';
      } finally {
        spinner.style.display = 'none';
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)
