"""Roteador inteligente de perguntas para escolha do PDF ideal no RAG.

Estratégia em duas camadas:
1. Regra determinística: detecta códigos de erro Fanuc (ex: SRVO-001, SRVO 62, SYST-067)
   e direciona diretamente para `Falhas.pdf`, preservando o código para boost exato.
2. Roteamento semântico (embeddings): combina a similaridade da pergunta com o perfil
   de cada manual + a similaridade média dos melhores trechos reais de cada índice.
"""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np

from src.config import PDF_SOURCES, ROUTER_MARGIN_THRESHOLD
from src.models import RouteDecision
from src.vector_store import LocalVectorStore

# Detecta padrões como "SRVO-001", "SRVO 62", "srvo136", "SYST-067"
_ERROR_CODE_RE = re.compile(r"\b(SRVO|SYST)\s*-?\s*(\d{1,3})\b", re.IGNORECASE)


def extract_error_codes(query: str) -> List[str]:
    """Extrai e normaliza códigos de erro Fanuc para o formato `PREFIXO-NNN`."""
    codes: List[str] = []
    for prefix, number in _ERROR_CODE_RE.findall(query):
        normalized = f"{prefix.upper()}-{int(number):03d}"
        if normalized not in codes:
            codes.append(normalized)
    return codes


class DocumentRouter:
    """Decide em qual(is) PDF(s) a busca semântica deve ser executada."""

    def __init__(
        self,
        vector_store: LocalVectorStore,
        margin_threshold: float = ROUTER_MARGIN_THRESHOLD,
    ) -> None:
        self.vector_store = vector_store
        self.margin_threshold = margin_threshold
        self._profile_vectors: Dict[str, np.ndarray] = {}

    def _ensure_profile_vectors(self) -> None:
        if self._profile_vectors:
            return
        keys = list(PDF_SOURCES.keys())
        descriptions = [PDF_SOURCES[k]["description"] for k in keys]
        vectors = self.vector_store.embed_texts(descriptions)
        for key, vec in zip(keys, vectors):
            self._profile_vectors[key] = vec

    def route(self, query: str, query_vector: np.ndarray | None = None) -> RouteDecision:
        """Retorna a decisão de roteamento explicável para a pergunta."""
        # Camada 1: detecção explícita de código de erro Fanuc (SRVO-NNN / SYST-NNN)
        detected_codes = extract_error_codes(query)
        if detected_codes:
            return RouteDecision(
                target_docs=["falhas"],
                strategy="regra_codigo_erro",
                reason=(
                    f"Código(s) de erro Fanuc detectado(s) na pergunta: "
                    f"{', '.join(detected_codes)}. Direcionando para Falhas.pdf."
                ),
                scores={"falhas": 1.0, "mecanica": 0.0},
                detected_error_codes=detected_codes,
            )

        # Camada 2: roteamento semântico (perfil do manual + top trechos do índice)
        self._ensure_profile_vectors()
        q_vec = query_vector if query_vector is not None else self.vector_store.embed_query(query)

        index_scores = self.vector_store.max_similarity_per_doc(query, q_vec, top_n=2)
        combined_scores: Dict[str, float] = {}
        for doc_key, profile_vec in self._profile_vectors.items():
            profile_sim = float(np.dot(profile_vec, q_vec))
            idx_sim = index_scores.get(doc_key, 0.0)
            # Evidência real nos chunks (70%) + intenção geral do perfil do manual (30%)
            combined_scores[doc_key] = round(0.30 * profile_sim + 0.70 * idx_sim, 4)

        ranked = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)
        best_doc, best_score = ranked[0]
        second_doc, second_score = ranked[1]
        margin = best_score - second_score

        if margin >= self.margin_threshold:
            pdf_name = PDF_SOURCES[best_doc]["path"].name
            return RouteDecision(
                target_docs=[best_doc],
                strategy="roteamento_semantico",
                reason=(
                    f"Maior afinidade semântica com {pdf_name} "
                    f"(score={best_score:.3f} vs {second_score:.3f}, margem={margin:.3f})."
                ),
                scores=combined_scores,
                detected_error_codes=[],
            )

        return RouteDecision(
            target_docs=[best_doc, second_doc],
            strategy="hibrido_ambos",
            reason=(
                f"Pergunta com afinidade próxima nos dois manuais "
                f"({best_doc}={best_score:.3f}, {second_doc}={second_score:.3f}). "
                f"Consultando ambos os PDFs para maior precisão."
            ),
            scores=combined_scores,
            detected_error_codes=[],
        )
