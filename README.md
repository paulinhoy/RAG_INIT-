# RAG_INIT — Projeto de Estudo de RAG com Roteamento entre PDFs (Fanuc)

Projeto de estudo estruturado para demonstrar, de forma prática e didática, como construir um pipeline **RAG (Retrieval-Augmented Generation)** completo em Python que:

1. **Extrai e indexa** dois manuais técnicos em PDF (`mecanica.pdf` e `Falhas.pdf`) com estratégias de *chunking* adaptadas à estrutura de cada documento.
2. **Roteia automaticamente** a pergunta do usuário para decidir em qual PDF fazer a busca semântica.
3. **Seleciona os melhores trechos** usando embeddings multilíngues locais (sem necessidade de chave de API paga) + *boost* de código exato (`SRVO-NNN`).
4. **Constrói um prompt personalizado** pronto para enviar a qualquer LLM (ChatGPT, Gemini, Claude, Ollama, etc.), adaptado ao tipo de manual consultado e ancorado exclusivamente nos trechos recuperados.

---

## Estrutura do Projeto

```text
.
├── Falhas.pdf              # Manual Fanuc de códigos de erro (SRVO-NNN)
├── mecanica.pdf            # Manual de treinamento Fanuc (mecânica, operação e manutenção)
├── main.py                 # Interface CLI (consulta única ou modo interativo)
├── requirements.txt        # Dependências do ambiente virtual
└── src/
    ├── config.py           # Configurações de caminhos, modelo de embedding e limiares
    ├── models.py           # Estruturas de dados (Chunk, SearchResult, RouteDecision, RAGOutput)
    ├── pdf_loader.py       # Extração, limpeza e chunking especializado por PDF
    ├── vector_store.py     # Embeddings locais (FastEmbed) + índice vetorial + similaridade de cosseno
    ├── router.py           # Roteador em 2 camadas (regra SRVO-NNN + roteamento semântico)
    ├── prompt_builder.py   # Construtor de prompt personalizado por tipo de documento
    └── pipeline.py         # Orquestrador completo do fluxo RAG
```

---

## Como funciona o fluxo do RAG

```text
Pergunta do usuário
       │
       ▼
[1. Roteador (src/router.py)]
   ├─ Contém código SRVO-NNN / SYST-NNN? ──▶ Falhas.pdf (regra determinística + boost exato)
   └─ Não contém código? ──▶ Compara embedding da pergunta com o perfil + top trechos de cada PDF
                              ├─ Afinidade clara com 1 PDF ──▶ mecanica.pdf OU Falhas.pdf
                              └─ Afinidade próxima nos dois ──▶ Consulta ambos os PDFs
       │
       ▼
[2. Busca Semântica (src/vector_store.py)]
   └─ Similaridade de cosseno nos vetores normalizados do(s) PDF(s) escolhido(s)
       │
       ▼
[3. Construtor de Prompt (src/prompt_builder.py)]
   └─ Seleciona persona, formato de resposta e insere apenas os melhores trechos com fonte e página
```

---

## Como executar

### 1. Criar e ativar o ambiente virtual (`.venv`)

No Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Executar consultas

**Consulta direta pela linha de comando:**

```powershell
# Exemplo 1: Código de erro explícito (roteia por regra para Falhas.pdf)
python main.py "O que significa o erro SRVO-136 e como resolver?"

# Exemplo 2: Procedimento mecânico (roteia semanticamente para mecanica.pdf)
python main.py "Como fazer a troca de graxa dos eixos J1, J2 e J3?"

# Exemplo 3: Sintoma de falha sem código explícito (roteia semanticamente para Falhas.pdf)
python main.py "O robô apresentou alarme de cerca aberta, o que verificar?"

# Salvar o prompt gerado em um arquivo .txt
python main.py "Como resetar alarme de encoder?" --save-prompt prompt_gerado.txt
```

**Modo interativo:**

```powershell
python main.py
```

> Na primeira execução, o modelo multilíngue `paraphrase-multilingual-MiniLM-L12-v2` (~220 MB) será baixado automaticamente e os índices vetoriais dos PDFs serão salvos em `.rag_index/` para reutilização instantânea nas próximas consultas.

### 3. Uso programático (em outro script Python)

```python
from src.pipeline import FanucRAGPipeline

rag = FanucRAGPipeline()
rag.setup()

resultado = rag.run("Qual a causa do erro SRVO-001?")
print("PDF escolhido:", resultado.route.target_docs)
print("Prompt pronto:\n", resultado.prompt)
```
