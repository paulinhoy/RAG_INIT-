"""Estruturas de dados utilizadas em todo o pipeline RAG."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Chunk:
    """Representa um trecho (chunk) extraído de um PDF."""

    chunk_id: str
    doc_key: str  # "mecanica" ou "falhas"
    source_file: str
    page_start: int
    page_end: int
    text: str
    section: Optional[str] = None
    error_code: Optional[str] = None  # Ex: "SRVO-001"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_key": self.doc_key,
            "source_file": self.source_file,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "text": self.text,
            "section": self.section,
            "error_code": self.error_code,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


@dataclass
class SearchResult:
    """Resultado de busca semântica com pontuação de relevância."""

    chunk: Chunk
    score: float
    exact_match_boost: bool = False


@dataclass
class RouteDecision:
    """Decisão do roteador indicando em qual(is) PDF(s) buscar."""

    target_docs: List[str]  # ["mecanica"], ["falhas"] ou ["falhas", "mecanica"]
    strategy: str  # "regra_codigo_erro", "roteamento_semantico" ou "hibrido_ambos"
    reason: str
    scores: Dict[str, float] = field(default_factory=dict)
    detected_error_codes: List[str] = field(default_factory=list)


@dataclass
class RAGOutput:
    """Saída completa do pipeline RAG: roteamento, trechos e prompt pronto."""

    query: str
    route: RouteDecision
    results: List[SearchResult]
    prompt: str
