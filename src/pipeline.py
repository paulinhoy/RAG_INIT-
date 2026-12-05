"""Orquestrador principal do pipeline RAG para os manuais Fanuc."""

from __future__ import annotations

from typing import Dict, Optional

from src.config import DEFAULT_TOP_K, MIN_SIMILARITY_SCORE
from src.models import RAGOutput
from src.prompt_builder import build_custom_prompt
from src.router import DocumentRouter
from src.vector_store import LocalVectorStore


class FanucRAGPipeline:
    """Executa ingestão, roteamento entre PDFs, busca semântica e montagem do prompt."""

    def __init__(self) -> None:
        self.vector_store = LocalVectorStore()
        self.router = DocumentRouter(self.vector_store)
        self._ready = False

    def setup(self, force_rebuild: bool = False) -> Dict[str, int]:
        """Garante que os índices vetoriais dos PDFs estejam carregados."""
        stats = self.vector_store.ensure_indexed(force_rebuild=force_rebuild)
        self._ready = True
        return stats

    def run(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = MIN_SIMILARITY_SCORE,
        force_doc: Optional[str] = None,
    ) -> RAGOutput:
        """Processa uma pergunta do usuário e retorna roteamento, trechos e prompt pronto."""
        if not self._ready:
            self.setup()

        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("A pergunta não pode estar vazia.")

        # Gera o embedding da pergunta uma única vez para roteamento + busca
        query_vector = self.vector_store.embed_query(cleaned_query)

        route_decision = self.router.route(cleaned_query, query_vector=query_vector)
        if force_doc in {"mecanica", "falhas"}:
            route_decision.target_docs = [force_doc]
            route_decision.strategy = "manual_forcado"
            route_decision.reason = f"Documento selecionado manualmente pelo usuário: {force_doc}."

        results = self.vector_store.search(
            query=cleaned_query,
            doc_keys=route_decision.target_docs,
            top_k=top_k,
            min_score=min_score,
            boost_error_codes=route_decision.detected_error_codes,
            query_vector=query_vector,
        )

        prompt = build_custom_prompt(
            query=cleaned_query,
            route=route_decision,
            results=results,
        )

        return RAGOutput(
            query=cleaned_query,
            route=route_decision,
            results=results,
            prompt=prompt,
        )
