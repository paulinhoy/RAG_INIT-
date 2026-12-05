"""Extração de texto e chunking especializado para os PDFs da Fanuc.

Cada PDF tem uma estrutura própria:
- `Falhas.pdf`: estruturado por códigos de erro numerados `(N) SRVO-NNN ...`,
  então cada chunk preserva a explicação e as ações corretivas de um código.
- `mecanica.pdf`: manual técnico contínuo com seções numeradas, dividido em
  blocos semânticos com sobreposição (overlap) e rastreamento de seção/página.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import pymupdf

from src.config import FALHAS_MAX_CHUNK_SIZE, MECANICA_CHUNK_OVERLAP, MECANICA_CHUNK_SIZE
from src.models import Chunk

# Padrões de ruído recorrentes nos cabeçalhos/rodapés de Falhas.pdf
_FALHAS_NOISE_PATTERNS = [
    re.compile(r"^\s*B-81505EN/05\s*$", re.MULTILINE),
    re.compile(r"^\s*MANUTENÇÃO\s*$", re.MULTILINE),
    re.compile(r"^\s*3\.\s*LOCALIZAÇÃO DE DEFEITOS\s*$", re.MULTILINE),
    re.compile(r"^\s*—\s*\d+\s*—\s*$", re.MULTILINE),
    re.compile(r"^\s*For Evaluation Only\.\s*$", re.MULTILINE),
    re.compile(r"^\s*Copyright \(c\) by Foxit Software Company, 2004\s*$", re.MULTILINE),
    re.compile(r"^\s*Edited by Foxit PDF Editor\s*$", re.MULTILINE),
]

# Cabeçalho de entrada de erro em Falhas.pdf: ex. "(1) SRVO-001 Parada de emergência..."
_ERROR_ENTRY_RE = re.compile(
    r"^\((\d+)\)\s+(SRVO-\d{3})\s+([^\n]+)", re.MULTILINE
)

# Cabeçalho de seção em mecanica.pdf:
# - Subseções com ponto: ex. "11.2.1 Procedimento Troca de Graxa..." ou "14.2 Resetar alarme..."
# - Capítulos principais em caixa alta: ex. "11 MANUTENÇÃO PERIÓDICA"
_MECANICA_SUBSECTION_RE = re.compile(r"^\s*(\d+\.\d+(?:\.\d+)*)\s+([A-ZÀ-Ú][^\n]{2,90})$")
_MECANICA_CHAPTER_RE = re.compile(r"^\s*(\d{1,2})\s+([A-ZÀ-Ú][A-ZÀ-Ú0-9\s/()\-]{3,70})$")


def _clean_common_text(text: str) -> str:
    """Limpa hifenizações de quebra de linha e normaliza espaços em branco."""
    # Junta palavras quebradas por hífen no fim da linha (ex: "controla-\ndor" -> "controlador")
    text = re.sub(r"([A-Za-zÀ-ú])-\s*\n\s*([a-zà-ú])", r"\1\2", text)
    # Remove espaços excedentes por linha
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    # Reduz sequências longas de quebras de linha
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _clean_falhas_page(text: str) -> str:
    """Remove cabeçalhos, rodapés e marca d'água do Foxit em Falhas.pdf."""
    for pattern in _FALHAS_NOISE_PATTERNS:
        text = pattern.sub("", text)
    return _clean_common_text(text)


def _split_long_error_text(header: str, body: str, max_size: int) -> List[str]:
    """Divide um erro muito extenso preservando o cabeçalho SRVO-NNN em cada parte."""
    full_text = f"{header}\n{body}".strip()
    if len(full_text) <= max_size:
        return [full_text]

    # Tenta dividir por blocos lógicos como "(Ação 1)", "(Ação 2)" ou parágrafos
    segments = re.split(r"(?=\(Ação\s*\d+\)|\n\n)", body)
    chunks: List[str] = []
    current = header

    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        candidate = f"{current}\n\n{seg}" if current != header else f"{header}\n{seg}"
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current != header:
                chunks.append(current.strip())
            # Se o segmento individual ainda for maior que max_size, fatia por tamanho
            if len(header) + len(seg) + 2 > max_size:
                step = max(200, max_size - len(header) - 20)
                for i in range(0, len(seg), step):
                    part = seg[i : i + step].strip()
                    if part:
                        chunks.append(f"{header}\n{part}")
                current = header
            else:
                current = f"{header}\n{seg}"

    if current != header:
        chunks.append(current.strip())

    return chunks or [full_text[:max_size]]


def load_falhas_pdf(pdf_path: Path) -> List[Chunk]:
    """Carrega `Falhas.pdf` agrupando o conteúdo por código de erro `SRVO-NNN`."""
    doc = pymupdf.open(pdf_path)
    page_texts: List[Tuple[int, str]] = []
    for page_idx, page in enumerate(doc, start=1):
        cleaned = _clean_falhas_page(page.get_text("text"))
        if cleaned:
            page_texts.append((page_idx, cleaned))
    doc.close()

    # Concatena marcando as posições de cada página para mapear page_start / page_end
    combined_parts: List[str] = []
    page_offsets: List[Tuple[int, int]] = []  # (offset_inicio, numero_pagina)
    offset = 0
    for page_num, txt in page_texts:
        page_offsets.append((offset, page_num))
        combined_parts.append(txt)
        offset += len(txt) + 2  # "\n\n"
    full_text = "\n\n".join(combined_parts)

    def offset_to_page(pos: int) -> int:
        page_num = 1
        for start_off, p in page_offsets:
            if start_off <= pos:
                page_num = p
            else:
                break
        return page_num

    matches = list(_ERROR_ENTRY_RE.finditer(full_text))
    chunks: List[Chunk] = []

    for idx, match in enumerate(matches):
        start_pos = match.start()
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)

        entry_text = full_text[start_pos:end_pos].strip()
        # Remove legendas puras de figuras que aparecem sozinhas no fim do bloco
        entry_text = re.sub(
            r"(?m)^\s*Fig\.3\.5\s*\(\d+\).*$", "", entry_text
        ).strip()
        entry_text = re.sub(r"\n{3,}", "\n\n", entry_text)

        if len(entry_text) < 40:
            continue

        error_code = match.group(2).upper()
        title_line = f"{error_code} {match.group(3).strip()}"
        page_start = offset_to_page(start_pos)
        page_end = offset_to_page(max(start_pos, end_pos - 1))

        # Separa cabeçalho da entrada do corpo
        first_nl = entry_text.find("\n")
        if first_nl != -1:
            header = entry_text[:first_nl].strip()
            body = entry_text[first_nl + 1 :].strip()
        else:
            header = entry_text
            body = ""

        sub_texts = _split_long_error_text(header, body, FALHAS_MAX_CHUNK_SIZE)
        for part_idx, sub_text in enumerate(sub_texts, start=1):
            chunk_id = f"falhas_{error_code}_{idx}_{part_idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_key="falhas",
                    source_file=pdf_path.name,
                    page_start=page_start,
                    page_end=page_end,
                    text=sub_text,
                    section=title_line,
                    error_code=error_code,
                )
            )

    return chunks


def load_mecanica_pdf(pdf_path: Path) -> List[Chunk]:
    """Carrega `mecanica.pdf` em chunks semânticos com overlap e seção ativa."""
    doc = pymupdf.open(pdf_path)
    chunks: List[Chunk] = []
    current_section: Optional[str] = "Introdução"
    chunk_counter = 0

    for page_idx, page in enumerate(doc, start=1):
        # Pula capa (p.1) e sumário (p.2-3) para evitar que o índice polua a busca
        if page_idx <= 3:
            continue

        raw_text = _clean_common_text(page.get_text("text"))
        if not raw_text:
            continue

        # Remove número de página isolado na primeira linha
        lines = raw_text.splitlines()
        if lines and lines[0].strip().isdigit():
            lines = lines[1:]

        # Atualiza a seção ativa quando encontrar título de capítulo ou subseção
        cleaned_lines: List[str] = []
        for line in lines:
            sub_match = _MECANICA_SUBSECTION_RE.match(line)
            chap_match = _MECANICA_CHAPTER_RE.match(line)
            if sub_match and not line.endswith("."):
                current_section = f"{sub_match.group(1)} {sub_match.group(2).strip()}"
            elif chap_match and not line.endswith("."):
                current_section = f"{chap_match.group(1)} {chap_match.group(2).strip()}"
            cleaned_lines.append(line)

        page_text = "\n".join(cleaned_lines).strip()
        if len(page_text) < 40:
            continue

        # Divide a página em chunks com sobreposição respeitando quebras de linha/parágrafo
        start = 0
        text_len = len(page_text)
        while start < text_len:
            end = min(start + MECANICA_CHUNK_SIZE, text_len)
            if end < text_len:
                # Tenta recuar até uma quebra de parágrafo ou frase
                cut = page_text.rfind("\n\n", start + MECANICA_CHUNK_SIZE // 2, end)
                if cut == -1:
                    cut = page_text.rfind("\n", start + MECANICA_CHUNK_SIZE // 2, end)
                if cut == -1:
                    cut = page_text.rfind(". ", start + MECANICA_CHUNK_SIZE // 2, end)
                    if cut != -1:
                        cut += 1
                if cut != -1 and cut > start:
                    end = cut

            piece = page_text[start:end].strip()
            if len(piece) >= 40:
                chunk_counter += 1
                prefix = f"[Seção: {current_section}]\n" if current_section else ""
                chunks.append(
                    Chunk(
                        chunk_id=f"mecanica_p{page_idx}_{chunk_counter}",
                        doc_key="mecanica",
                        source_file=pdf_path.name,
                        page_start=page_idx,
                        page_end=page_idx,
                        text=f"{prefix}{piece}",
                        section=current_section,
                        error_code=None,
                    )
                )

            if end >= text_len:
                break
            start = max(end - MECANICA_CHUNK_OVERLAP, start + 1)

    doc.close()
    return chunks


def load_pdf_chunks(doc_key: str, pdf_path: Path) -> List[Chunk]:
    """Despacha o carregamento para o parser especializado de cada PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")

    if doc_key == "falhas":
        return load_falhas_pdf(pdf_path)
    if doc_key == "mecanica":
        return load_mecanica_pdf(pdf_path)
    raise ValueError(f"Documento desconhecido: {doc_key}")
