"""
test_api.py — Testes funcionais da API CIFAR-10

Uso:
  1. Suba a API:   uvicorn main:app --reload
  2. Execute:      python test_api.py

Requer:
  pip install requests pillow numpy
"""

import io
import sys
import json
import numpy as np
import requests
from PIL import Image

BASE_URL = "http://127.0.0.1:8000"


def gerar_imagem_fake(cor: tuple = (255, 0, 0)) -> bytes:
    """Gera uma imagem RGB sintética de 64×64 pixels para testes."""
    img = Image.fromarray(np.full((64, 64, 3), cor, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


def printar(titulo: str, dados: dict):
    print(f"\n{'─'*50}")
    print(f"  {titulo}")
    print(f"{'─'*50}")
    print(json.dumps(dados, indent=2, ensure_ascii=False))


def testar_health():
    r = requests.get(f"{BASE_URL}/health")
    printar("GET /health", r.json())
    assert r.status_code == 200, "Health check falhou!"
    print("  ✅ Passou")


def testar_classes():
    r = requests.get(f"{BASE_URL}/classes")
    data = r.json()
    printar("GET /classes", data)
    assert r.status_code == 200
    assert data["total"] == 10, "Deve ter 10 classes"
    print("  ✅ Passou — 10 classes encontradas")


def testar_predict_simples():
    imagem = gerar_imagem_fake((120, 50, 200))
    r = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("teste.jpg", imagem, "image/jpeg")},
    )
    data = r.json()
    printar("POST /predict (imagem sintética)", data)
    assert r.status_code == 200
    assert "classe_prevista" in data
    assert "confianca" in data
    assert len(data["ranking"]) == 10
    print(f"  ✅ Passou — Classe: {data['classe_prevista']} ({data['confianca_pct']})")


def testar_predict_arquivo_real(caminho: str):
    """Testa com uma imagem real do disco."""
    with open(caminho, "rb") as f:
        imagem = f.read()
    nome = caminho.split("/")[-1]
    content_type = "image/jpeg" if caminho.lower().endswith((".jpg", ".jpeg")) else "image/png"

    r = requests.post(
        f"{BASE_URL}/predict",
        files={"file": (nome, imagem, content_type)},
    )
    data = r.json()
    printar(f"POST /predict ({nome})", data)
    assert r.status_code == 200
    print(f"  ✅ Passou — Classe: {data['classe_prevista']} ({data['confianca_pct']})")


def testar_predict_batch():
    imagens = [
        ("img1.jpg", gerar_imagem_fake((255, 100, 0)), "image/jpeg"),
        ("img2.jpg", gerar_imagem_fake((0, 200, 100)), "image/jpeg"),
        ("img3.jpg", gerar_imagem_fake((50, 50, 255)), "image/jpeg"),
    ]
    files = [("files", img) for img in imagens]

    r = requests.post(f"{BASE_URL}/predict/batch", files=files)
    data = r.json()
    printar("POST /predict/batch (3 imagens)", {"total": data["total"],
        "resultados": [{"arquivo": x["arquivo"], "classe_prevista": x.get("classe_prevista"), "confianca_pct": x.get("confianca_pct")} for x in data["resultados"]]})
    assert r.status_code == 200
    assert data["total"] == 3
    print(f"  ✅ Passou — {data['total']} imagens classificadas")


def testar_tipo_invalido():
    r = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("arquivo.txt", b"isso nao e imagem", "text/plain")},
    )
    assert r.status_code == 415, f"Esperava 415, recebeu {r.status_code}"
    print("\n  ✅ Passou — tipo inválido rejeitado corretamente (415)")


if __name__ == "__main__":
    print("\n🧪 Iniciando testes da API CIFAR-10...")

    try:
        testar_health()
        testar_classes()
        testar_predict_simples()
        testar_predict_batch()
        testar_tipo_invalido()

        # Se passar um caminho de imagem real como argumento:
        if len(sys.argv) > 1:
            testar_predict_arquivo_real(sys.argv[1])

        print("\n" + "═"*50)
        print("  ✅ TODOS OS TESTES PASSARAM")
        print("═"*50 + "\n")

    except AssertionError as e:
        print(f"\n❌ Teste falhou: {e}")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print("\n❌ Não foi possível conectar à API.")
        print("   Certifique-se que ela está rodando: uvicorn main:app --reload")
        sys.exit(1)
