"""Interface de linha de comando (CLI) para o projeto RAG de estudo do Pedrinho.

Exemplos de uso:
  python main.py "Qual a causa e ação para o erro SRVO-136?"
  python main.py "Como fazer a troca de graxa dos eixos J1, J2 e J3?"
  python main.py --top-k 3 "Como resetar alarme de encoder?"
  python main.py                  # Abre modo interativo
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import DEFAULT_TOP_K, MIN_SIMILARITY_SCORE, PDF_SOURCES
from src.models import RAGOutput
from src.pipeline import FanucRAGPipeline

console = Console()


def render_output(
    output: RAGOutput,
    show_full_prompt: bool = True,
    min_score: float = MIN_SIMILARITY_SCORE,
) -> None:
    """Exibe no terminal o resultado do roteamento, trechos selecionados e prompt."""
    route = output.route
    docs_display = ", ".join(PDF_SOURCES[k]["path"].name for k in route.target_docs)

    scores_str = " | ".join(f"{k}: {v:.3f}" for k, v in route.scores.items())
    route_text = (
        f"[bold cyan]PDF(s) escolhido(s):[/bold cyan] {docs_display}\n"
        f"[bold cyan]Estratégia:[/bold cyan] {route.strategy}\n"
        f"[bold cyan]Justificativa:[/bold cyan] {route.reason}\n"
        f"[bold cyan]Scores de roteamento:[/bold cyan] {scores_str}"
    )
    if route.detected_error_codes:
        route_text += (
            f"\n[bold yellow]Códigos detectados:[/bold yellow] "
            f"{', '.join(route.detected_error_codes)}"
        )

    console.print(Panel(route_text, title="1. Decisão do Roteador RAG", border_style="cyan"))

    if not output.results:
        console.print(
            Panel(
                f"Nenhum trecho atingiu similaridade maior que {min_score:.2f}.",
                title="2. Melhores Trechos Recuperados",
                border_style="yellow",
            )
        )
    else:
        table = Table(title="2. Melhores Trechos Recuperados", show_lines=True)
        table.add_column("#", style="bold", width=3)
        table.add_column("PDF", style="magenta", width=13)
        table.add_column("Pág.", width=8)
        table.add_column("Seção / Código", style="green", width=32)
        table.add_column("Score", justify="right", width=7)
        table.add_column("Prévia do Trecho")

        for idx, res in enumerate(output.results, start=1):
            c = res.chunk
            pages = f"{c.page_start}" if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
            tag = c.error_code or (c.section or "-")
            preview = c.text.replace("\n", " ")[:180].strip()
            if len(c.text) > 180:
                preview += "..."
            score_str = f"{res.score:.2f}" + ("*" if res.exact_match_boost else "")
            table.add_row(str(idx), c.source_file, pages, tag, score_str, preview)

        console.print(table)

    if show_full_prompt:
        console.print(
            Panel(
                output.prompt,
                title="3. Prompt Personalizado Gerado (pronto para LLM)",
                border_style="green",
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG de exemplo com roteamento entre manuais Fanuc (mecanica.pdf e Falhas.pdf)."
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Pergunta inicial para consultar no RAG. Se omitida, abre o modo interativo.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Quantidade máxima de trechos selecionados (padrão: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=MIN_SIMILARITY_SCORE,
        help=f"Limiar mínimo de similaridade para aceitar um trecho (padrão: > {MIN_SIMILARITY_SCORE}).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Força a reindexação completa dos PDFs ignorando o cache local.",
    )
    parser.add_argument(
        "--doc",
        choices=["mecanica", "falhas"],
        default=None,
        help="Opcional: força a busca em um PDF específico, ignorando o roteador.",
    )
    parser.add_argument(
        "--save-prompt",
        type=Path,
        default=None,
        help="Salva o prompt gerado em um arquivo de texto.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = FanucRAGPipeline()

    with console.status("[bold green]Preparando índice vetorial dos PDFs...[/bold green]"):
        stats = pipeline.setup(force_rebuild=args.rebuild)

    console.print(
        f"[dim]Índices prontos — mecanica.pdf: {stats.get('mecanica', 0)} chunks | "
        f"Falhas.pdf: {stats.get('falhas', 0)} chunks[/dim]\n"
    )

    if args.query:
        output = pipeline.run(
            args.query,
            top_k=args.top_k,
            min_score=args.min_score,
            force_doc=args.doc,
        )
        render_output(output, min_score=args.min_score)
        if args.save_prompt:
            args.save_prompt.write_text(output.prompt, encoding="utf-8")
            console.print(f"[bold green]Prompt salvo em:[/bold green] {args.save_prompt}")
        return

    # Modo interativo
    console.print(
        Panel(
            "Digite sua pergunta sobre robôs Fanuc (ex: 'SRVO-001', 'troca de graxa J1', 'cerca aberta').\n"
            "Digite [bold]sair[/bold] para encerrar.",
            title="RAG Fanuc — Modo Interativo",
            border_style="blue",
        )
    )
    while True:
        try:
            query = console.input("\n[bold blue]Pergunta>[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nEncerrando.")
            break

        if not query:
            continue
        if query.lower() in {"sair", "exit", "quit"}:
            console.print("Até mais!")
            break

        output = pipeline.run(
            query,
            top_k=args.top_k,
            min_score=args.min_score,
            force_doc=args.doc,
        )
        render_output(output, min_score=args.min_score)


if __name__ == "__main__":
    main()
