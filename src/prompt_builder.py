"""Construtor de prompt personalizado com base no PDF roteado e nos melhores trechos."""

from __future__ import annotations

from typing import List

from src.models import RouteDecision, SearchResult


def _format_context_block(results: List[SearchResult]) -> str:
    """Formata os trechos selecionados com metadados de fonte, página e relevância."""
    if not results:
        return "(Nenhum trecho relevante foi encontrado nos documentos selecionados.)"

    blocks: List[str] = []
    for idx, res in enumerate(results, start=1):
        c = res.chunk
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
        meta_parts = [f"Fonte: {c.source_file}", pages]
        if c.error_code:
            meta_parts.append(f"Código: {c.error_code}")
        elif c.section:
            meta_parts.append(f"Seção: {c.section}")
        boost_tag = " | Match Exato" if res.exact_match_boost else ""
        meta_parts.append(f"Relevância: {res.score:.2f}{boost_tag}")

        header = f"--- TRECHO {idx} [{' | '.join(meta_parts)}] ---"
        blocks.append(f"{header}\n{c.text.strip()}")

    return "\n\n".join(blocks)


def _select_persona_and_instructions(route: RouteDecision) -> tuple[str, str]:
    """Escolhe persona e formato de resposta adequados ao documento consultado."""
    targets = set(route.target_docs)

    if targets == {"falhas"}:
        persona = (
            "Você é um engenheiro especialista em diagnóstico de alarmes e falhas "
            "de robôs e máquinas Fanuc."
        )
        format_guide = (
            "Estruture sua resposta de forma clara e objetiva nos seguintes tópicos:\n"
            "1. **Código e Significado do Alarme**: identifique o código SRVO/SYST e explique a causa.\n"
            "2. **Diagnóstico / Verificações**: liste o que o técnico deve checar primeiro.\n"
            "3. **Ações Corretivas**: passo a passo prático para resolver o problema.\n"
            "4. **Referência**: cite o arquivo e a(s) página(s) do manual consultado."
        )
    elif targets == {"mecanica"}:
        persona = (
            "Você é um instrutor técnico especialista em mecânica, operação e "
            "manutenção preventiva/corretiva de robôs Fanuc."
        )
        format_guide = (
            "Estruture sua resposta de forma didática e prática nos seguintes tópicos:\n"
            "1. **Resumo Técnico**: resposta direta à dúvida do usuário.\n"
            "2. **Cuidados de Segurança**: alertas importantes antes de executar a tarefa (se aplicável).\n"
            "3. **Procedimento Passo a Passo**: etapas claras extraídas do manual.\n"
            "4. **Referência**: cite a seção e a(s) página(s) do manual consultado."
        )
    else:
        persona = (
            "Você é um especialista sênior em manutenção mecânica e diagnóstico "
            "de falhas de robôs Fanuc, integrando procedimentos mecânicos e códigos de alarme."
        )
        format_guide = (
            "Estruture sua resposta integrando as informações dos manuais consultados:\n"
            "1. **Diagnóstico / Contexto**: relacione o sintoma ou alarme com o procedimento técnico.\n"
            "2. **Passo a Passo Recomendado**: ações práticas ordenadas.\n"
            "3. **Referências**: cite explicitamente o nome do PDF e a(s) página(s) de cada informação."
        )

    return persona, format_guide


def build_custom_prompt(
    query: str,
    route: RouteDecision,
    results: List[SearchResult],
) -> str:
    """Monta o prompt final personalizado pronto para envio a qualquer LLM."""
    persona, format_guide = _select_persona_and_instructions(route)
    context_block = _format_context_block(results)

    prompt = f"""### PAPEL DO ASSISTENTE
{persona}

### REGRAS OBRIGATÓRIAS
- Responda em português de forma clara, técnica e objetiva.
- Utilize EXCLUSIVAMENTE as informações presentes na seção "CONTEXTO RECUPERADO" abaixo.
- Não invente códigos de erro, valores de torque, pinagens ou procedimentos que não estejam no contexto.
- Caso o contexto não contenha informação suficiente para responder completamente, informe explicitamente o que faltou.

### FORMATO ESPERADO DA RESPOSTA
{format_guide}

### METADADOS DO ROTEAMENTO RAG
- Estratégia utilizada: {route.strategy}
- Documento(s) consultado(s): {', '.join(route.target_docs)}
- Justificativa: {route.reason}

### CONTEXTO RECUPERADO
{context_block}

### PERGUNTA DO USUÁRIO
{query}

### RESPOSTA:"""

    return prompt
