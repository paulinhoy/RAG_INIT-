"""Configurações centralizadas do pipeline RAG."""

from pathlib import Path

# Diretório raiz do projeto
BASE_DIR = Path(__file__).resolve().parent.parent

# Caminhos dos PDFs de conhecimento
PDF_SOURCES = {
    "mecanica": {
        "path": BASE_DIR / "mecanica.pdf",
        "title": "Manual de Treinamento Fanuc — Mecânica e Manutenção",
        "description": (
            "Manual técnico de mecânica, operação e manutenção de robôs Fanuc: "
            "segurança, painel de operação, teach pendant, teclado, modos automático e manual, "
            "habilitar servomotores, manipulação, inspeção diária e periódica, troca de bateria, "
            "troca de graxa e óleo dos eixos J1 a J6, substituição de motores, redutores e punho, "
            "backup de dados, calibração, masterização e reset de alarme de encoder (RES PCA)."
        ),
    },
    "falhas": {
        "path": BASE_DIR / "Falhas.pdf",
        "title": "Manual de Manutenção Fanuc — Localização de Defeitos e Códigos de Erro (SRVO)",
        "description": (
            "Relação de códigos de erro e alarmes de máquinas e robôs Fanuc do tipo SRVO-NNN "
            "(como SRVO-001, SRVO-062, SRVO-136) e SYST-NNN: diagnóstico de falhas, "
            "explicação de alarmes, parada de emergência, cerca aberta, overtravel, hand broken, "
            "falha de servo-amplificador, baixa voltagem, fusível queimado, alarme de ventilador, "
            "encoder, freio, corrente elétrica e ações corretivas para resolver defeitos."
        ),
    },
}

# Diretório onde o índice vetorial será salvo em cache
INDEX_DIR = BASE_DIR / ".rag_index"

# Modelo multilíngue leve (ONNX via FastEmbed, 384 dimensões, ótimo para português)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Parâmetros de chunking para o manual de mecânica
MECANICA_CHUNK_SIZE = 900
MECANICA_CHUNK_OVERLAP = 150

# Parâmetro de tamanho máximo de chunk para erros muito longos em Falhas.pdf
FALHAS_MAX_CHUNK_SIZE = 1600

# Parâmetros de recuperação (Retrieval)
DEFAULT_TOP_K = 4
MIN_SIMILARITY_SCORE = 0.25

# Margem mínima de confiança para o roteador escolher apenas 1 PDF em vez de consultar ambos
ROUTER_MARGIN_THRESHOLD = 0.04
