# CIFAR-10 Image Recognition API

API REST para classificação de imagens utilizando uma CNN treinada com o dataset CIFAR-10. Este projeto oferece um serviço leve e preparado para uso local, construído com **FastAPI** e voltado para demonstração de reconhecimento de imagens em aplicações web.


---

## 🚀 Visão Geral

Este repositório contém uma API que recebe imagens via upload e retorna a classe CIFAR-10 prevista, o score de confiança e o ranking das classes. A aplicação foi projetada para ser:

- modular e de fácil execução;
- compatível com imagens JPG, PNG e WEBP;
- capaz de processar previsões individuais e em lote;
- documentada automaticamente via Swagger e ReDoc.

---

## 📁 Estrutura do Projeto

```
cifar10_api/
├── main.py                                  # Aplicação FastAPI principal
├── requirements.txt                         # Dependências Python
├── test_api.py                              # Script de testes funcionais
├── README.md                                # Documentação do projeto
├── cifar10_imagens_reconhecimento.ipynb     # Notebook de treinamento do modelo
└── modelo_cifar10.h5                        # Modelo pré-treinado CIFAR-10
```

> O modelo `modelo_cifar10.h5` é gerado pelo notebook `cifar10_imagens_reconhecimento.ipynb`.
> É necessário executar o notebook antes de iniciar a API ou fornecer o modelo manualmente.

---

## ⚙️ Pré-requisitos

- Python **3.12**
- `pip` instalado
- Arquivo de modelo treinado: `modelo_cifar10.h5`

Recomenda-se usar um ambiente virtual (`venv`) para isolar as dependências:

```bash
python -m venv .venv
.venv\Scripts\activate
```

---

## 📦 Instalação

1. Ative o ambiente virtual (opcional, mas recomendado):

```bash
.venv\Scripts\activate
```

2. Instale as dependências do projeto:

```bash
pip install -r requirements.txt
```

3. Verifique se o arquivo `modelo_cifar10.h5` está presente na raiz do projeto.

---

## 🧠 Preparação do Modelo

O modelo é gerado pelo notebook `cifar10_imagens_reconhecimento.ipynb` usando o dataset CIFAR-10. Se ainda não tiver o arquivo, execute o notebook em um ambiente compatível (por exemplo, Google Colab) e faça o download do modelo:

```python
from google.colab import files
files.download('modelo_cifar10.h5')
```

Em seguida, copie o arquivo para a pasta do projeto.

---

## ▶️ Executando a API

Inicie a aplicação com o Uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

A API ficará disponível em:

- http://localhost:8000
- Documentação Swagger: http://localhost:8000/docs
- Documentação ReDoc: http://localhost:8000/redoc

---

## 🌐 Endpoints Disponíveis

| Método | Rota              | Descrição                                      |
|--------|-------------------|------------------------------------------------|
| GET    | `/`               | Página inicial com formulário de teste simples |
| GET    | `/health`         | Verifica estado da API e do modelo carregado   |
| GET    | `/classes`        | Retorna lista das 10 classes CIFAR-10          |
| POST   | `/predict`        | Classifica uma imagem única                    |
| POST   | `/predict/batch`  | Classifica até 10 imagens em lote              |
| GET    | `/docs`           | Documentação interativa em Swagger UI          |
| GET    | `/redoc`          | Documentação alternativa em ReDoc              |

### Descrição dos endpoints principais

- `/predict`: aceita upload de um arquivo de imagem e retorna a classe mais provável, confiança e ranking.
- `/predict/batch`: processa múltiplos uploads em uma única requisição e retorna resultados para cada imagem.
- `/classes`: lista as classes suportadas pelo modelo, auxiliando o frontend ou integrações.

---

## 💡 Exemplos de Uso

### Usando `curl`

```bash
curl -X POST "http://localhost:8000/predict" \
     -F "file=@C:\caminho\para\sua\imagem.jpg"
```

### Usando Python com `requests`

```python
import requests

with open("gato.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": ("gato.jpg", f, "image/jpeg")}
    )

resultado = response.json()
print("Classe prevista:", resultado["classe_prevista"])
print("Confiança:", resultado["confianca_pct"])
```

### Exemplo de payload retornado pelo endpoint `/predict`

```json
{
  "classe_prevista": "gato",
  "indice_classe": 3,
  "confianca": 0.9214,
  "confianca_pct": "92.14%",
  "ranking": [
    {"classe": "gato",     "confianca": 0.9214},
    {"classe": "cachorro", "confianca": 0.0421},
    {"classe": "cervo",    "confianca": 0.0183}
  ],
  "arquivo": "gato.jpg",
  "tempo_inferencia_ms": 12.34
}
```

---

## 🗂️ Classes Reconhecidas

O modelo trabalha com o conjunto de classes CIFAR-10 padrão:

| Índice | Classe     |
|--------|------------|
| 0      | avião      |
| 1      | automóvel  |
| 2      | pássaro    |
| 3      | gato       |
| 4      | cervo      |
| 5      | cachorro   |
| 6      | sapo       |
| 7      | cavalo     |
| 8      | navio      |
| 9      | caminhão   |

---

## 🧪 Testes Funcionais

Execute os testes após iniciar a API em outro terminal:

```bash
python test_api.py
```

Para testar com uma imagem personalizada:

```bash
python test_api.py C:\caminho\para\imagem.jpg
```

---

## ⚠️ Observações Importantes

- As imagens são redimensionadas automaticamente para **32×32 pixels**.
- Formatos aceitos: **JPG, PNG, WEBP**.
- Tamanho máximo por arquivo: **5 MB**.
- O endpoint `/predict/batch` aceita até **10 imagens** por requisição.
- O caminho do modelo pode ser alterado usando a variável de ambiente `MODEL_PATH`:

```bash
set MODEL_PATH=C:\outro\caminho\modelo.h5
uvicorn main:app --reload
```

---

## 🧩 Sugestões de Melhoria

Se desejar evoluir o projeto, considere:

- adicionar suporte a preprocessamento de imagens mais avançado;
- incluir autenticação básica na API;
- gerar métricas de acurácia, matriz de confusão e relatório de inferência;
- criar um frontend simples para upload e visualização de resultados.

---

## 📚 Referências

- Dataset CIFAR-10
- FastAPI
- Uvicorn
- TensorFlow / Keras
