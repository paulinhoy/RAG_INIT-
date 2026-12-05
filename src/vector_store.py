"""Índice vetorial local com busca híbrida (Embeddings Semânticos + Léxica).

Cada PDF possui seu próprio índice independente salvo em `.rag_index/`,
permitindo que o roteador escolha em qual base pesquisar.
A pontuação combina:
- 70% similaridade de cosseno (embeddings multilíngues locais via FastEmbed)
- 30% sobreposição léxica ponderada por IDF (excelente para termos técnicos
  como 'cerca aberta', 'RES PCA', 'J1', 'J2', 'J3' e códigos 'SRVO-NNN').
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from fastembed import TextEmbedding

from src.config import EMBEDDING_MODEL, INDEX_DIR, MIN_SIMILARITY_SCORE, PDF_SOURCES
from src.models import Chunk, SearchResult
from src.pdf_loader import load_pdf_chunks

_STOPWORDS_PT: Set[str] = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "sob", "sobre",
    "que", "qual", "quais", "como", "quando", "onde", "porque", "se", "ao", "aos",
    "e", "ou", "mas", "mais", "menos", "muito", "muita", "ja", "nao", "sim", "ser",
    "esta", "estao", "foi", "sao", "tem", "ter", "deve", "devo", "fazer", "faco",
    "meu", "minha", "seu", "sua", "esse", "essa", "este", "esta", "isso", "isto",
    "ele", "ela", "eles", "elas", "nos", "voce", "robo", "maquina", "fanuc", "deu",
}


def _tokenize(text: str) -> List[str]:
    """Normaliza acentos, converte para minúsculas e extrai tokens técnicos relevantes."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", ascii_text)
    return [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS_PT]


class LocalVectorStore:
    """Gerencia embeddings, estatísticas lexicais e busca híbrida por documento."""

    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        model_name: str = EMBEDDING_MODEL,
        dense_weight: float = 0.65,
        lexical_weight: float = 0.35,
    ) -> None:
        self.index_dir = index_dir
        self.model_name = model_name
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight
        self._embedder: Optional[TextEmbedding] = None
        self._chunks: Dict[str, List[Chunk]] = {}
        self._embeddings: Dict[str, np.ndarray] = {}
        self._chunk_tokens: Dict[str, List[Set[str]]] = {}
        self._title_tokens: Dict[str, List[Set[str]]] = {}
        self._idf: Dict[str, float] = {}

    @property
    def embedder(self) -> TextEmbedding:
        """Carrega o modelo de embeddings sob demanda (lazy loading)."""
        if self._embedder is None:
            self._embedder = TextEmbedding(model_name=self.model_name)
        return self._embedder

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        """Gera vetores normalizados (norma L2 = 1) para cálculo direto de cosseno."""
        vectors = list(self.embedder.embed(list(texts)))
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return matrix / norms

    def embed_query(self, query: str) -> np.ndarray:
        """Gera o vetor normalizado de uma consulta."""
        return self.embed_texts([query])[0]

    def _doc_paths(self, doc_key: str) -> Tuple[Path, Path, Path]:
        return (
            self.index_dir / f"{doc_key}_chunks.json",
            self.index_dir / f"{doc_key}_embeddings.npy",
            self.index_dir / f"{doc_key}_meta.json",
        )

    def _pdf_fingerprint(self, pdf_path: Path) -> dict:
        stat = pdf_path.stat()
        return {
            "model_name": self.model_name,
            "file_name": pdf_path.name,
            "file_size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    def _is_cache_valid(self, doc_key: str, pdf_path: Path) -> bool:
        chunks_path, emb_path, meta_path = self._doc_paths(doc_key)
        if not (chunks_path.exists() and emb_path.exists() and meta_path.exists()):
            return False
        try:
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return saved_meta == self._pdf_fingerprint(pdf_path)

    def _build_lexical_stats(self) -> None:
        """Pré-computa tokens de corpo/título e IDF global entre todos os chunks carregados."""
        df: Counter[str] = Counter()
        total_chunks = 0
        self._chunk_tokens = {}
        self._title_tokens = {}

        for doc_key, chunks in self._chunks.items():
            doc_token_sets: List[Set[str]] = []
            title_token_sets: List[Set[str]] = []
            for chunk in chunks:
                title_str = f"{chunk.section or ''} {chunk.error_code or ''}"
                title_set = set(_tokenize(title_str))
                tok_set = set(_tokenize(f"{title_str} {chunk.text}"))
                title_token_sets.append(title_set)
                doc_token_sets.append(tok_set)
                for tok in tok_set:
                    df[tok] += 1
                total_chunks += 1
            self._chunk_tokens[doc_key] = doc_token_sets
            self._title_tokens[doc_key] = title_token_sets

        self._idf = {
            tok: math.log((total_chunks + 1) / (count + 1)) + 1.0
            for tok, count in df.items()
        }

    def _lexical_scores(self, query: str, doc_key: str) -> Tuple[np.ndarray, np.ndarray]:
        """Calcula cobertura léxica ponderada por IDF no corpo e no título/seção em [0, 1]."""
        token_sets = self._chunk_tokens.get(doc_key, [])
        title_sets = self._title_tokens.get(doc_key, [])
        if not token_sets:
            empty = np.array([], dtype=np.float32)
            return empty, empty

        q_tokens = set(_tokenize(query))
        if not q_tokens:
            zeros = np.zeros(len(token_sets), dtype=np.float32)
            return zeros, zeros

        max_idf = sum(self._idf.get(t, 1.0) for t in q_tokens)
        if max_idf == 0:
            zeros = np.zeros(len(token_sets), dtype=np.float32)
            return zeros, zeros

        body_scores = np.zeros(len(token_sets), dtype=np.float32)
        title_scores = np.zeros(len(token_sets), dtype=np.float32)
        for idx, (c_tokens, t_tokens) in enumerate(zip(token_sets, title_sets)):
            matched = q_tokens & c_tokens
            if matched:
                body_scores[idx] = sum(self._idf.get(t, 1.0) for t in matched) / max_idf
            t_matched = q_tokens & t_tokens
            if t_matched:
                title_scores[idx] = sum(self._idf.get(t, 1.0) for t in t_matched) / max_idf
        return body_scores, title_scores

    def ensure_indexed(self, force_rebuild: bool = False) -> Dict[str, int]:
        """Garante que todos os PDFs estejam indexados (usa cache quando válido)."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        stats: Dict[str, int] = {}

        for doc_key, info in PDF_SOURCES.items():
            pdf_path = info["path"]
            chunks_path, emb_path, meta_path = self._doc_paths(doc_key)

            if not force_rebuild and self._is_cache_valid(doc_key, pdf_path):
                raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                self._chunks[doc_key] = [Chunk.from_dict(item) for item in raw_chunks]
                self._embeddings[doc_key] = np.load(emb_path)
            else:
                chunks = load_pdf_chunks(doc_key, pdf_path)
                texts = [c.text for c in chunks]
                embeddings = self.embed_texts(texts)

                chunks_path.write_text(
                    json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                np.save(emb_path, embeddings)
                meta_path.write_text(
                    json.dumps(self._pdf_fingerprint(pdf_path), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                self._chunks[doc_key] = chunks
                self._embeddings[doc_key] = embeddings

            stats[doc_key] = len(self._chunks[doc_key])

        self._build_lexical_stats()
        return stats

    def _hybrid_doc_scores(
        self,
        query: str,
        query_vector: np.ndarray,
        doc_key: str,
    ) -> np.ndarray:
        """Retorna vetor de scores híbridos (semântico + léxico) para um documento."""
        matrix = self._embeddings.get(doc_key)
        if matrix is None or len(matrix) == 0:
            return np.array([], dtype=np.float32)

        dense = np.clip(matrix @ query_vector, 0.0, 1.0)
        body_lex, title_lex = self._lexical_scores(query, doc_key)
        lexical = 0.65 * body_lex + 0.35 * title_lex
        return self.dense_weight * dense + self.lexical_weight * lexical

    def search(
        self,
        query: str,
        doc_keys: List[str],
        top_k: int = 4,
        min_score: float = MIN_SIMILARITY_SCORE,
        boost_error_codes: Optional[List[str]] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[SearchResult]:
        """Executa busca semântica híbrida nos documentos selecionados."""
        q_vec = query_vector if query_vector is not None else self.embed_query(query)
        boost_set = {code.upper() for code in (boost_error_codes or [])}

        candidates: List[SearchResult] = []
        for doc_key in doc_keys:
            chunks = self._chunks.get(doc_key, [])
            scores = self._hybrid_doc_scores(query, q_vec, doc_key)
            if not chunks or len(scores) == 0:
                continue

            for idx, raw_score in enumerate(scores):
                chunk = chunks[idx]
                score = float(raw_score)
                exact_boost = False

                if boost_set and chunk.error_code and chunk.error_code.upper() in boost_set:
                    score = min(1.0, max(score, 0.70) + 0.30)
                    exact_boost = True

                if score >= min_score or exact_boost:
                    candidates.append(
                        SearchResult(
                            chunk=chunk,
                            score=score,
                            exact_match_boost=exact_boost,
                        )
                    )

        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:top_k]

    def max_similarity_per_doc(
        self,
        query: str,
        query_vector: np.ndarray,
        top_n: int = 2,
    ) -> Dict[str, float]:
        """Calcula a média dos `top_n` maiores scores híbridos em cada PDF para roteamento."""
        summary: Dict[str, float] = {}
        for doc_key in self._embeddings:
            scores = self._hybrid_doc_scores(query, query_vector, doc_key)
            if len(scores) == 0:
                summary[doc_key] = 0.0
                continue
            k = min(top_n, len(scores))
            top_scores = np.partition(scores, -k)[-k:]
            summary[doc_key] = float(np.mean(top_scores))
        return summary
