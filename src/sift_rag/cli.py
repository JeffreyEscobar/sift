from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table

from sift_rag.datasets import load_sample, load_scifact
from sift_rag.evaluation import evaluate, markdown_table
from sift_rag.pipeline import RAGPipeline, build_retrievers
from sift_rag.rerankers import Reranker

app = typer.Typer(
    help="sift: hybrid retrieval, reranking and retrieval evaluation.", no_args_is_help=True
)
console = Console()


def _load(dataset: str, data_dir: Path):
    if dataset == "sample":
        return load_sample()
    if dataset == "scifact":
        return load_scifact(data_dir)
    raise typer.BadParameter("dataset must be 'sample' or 'scifact'")


def _reranker(kind: str) -> Reranker | None:
    if kind == "none":
        return None
    if kind == "cross-encoder":
        from sift_rag.rerankers import CrossEncoderReranker

        return CrossEncoderReranker()
    if kind == "claude":
        from sift_rag.llm import ClaudeLLM
        from sift_rag.rerankers import LLMReranker

        return LLMReranker(ClaudeLLM())
    raise typer.BadParameter("reranker must be none | cross-encoder | claude")


@app.command("eval")
def eval_cmd(
    dataset: str = typer.Option("sample", help="sample | scifact"),
    embedder: str = typer.Option("lsa", help="lsa | hashing | neural | st:<hf-model>"),
    reranker: str = typer.Option("none", help="none | cross-encoder | claude"),
    limit: int = typer.Option(0, help="Evaluate only the first N queries (0 = all)"),
    data_dir: Path = typer.Option(Path("data"), help="Where downloaded datasets live"),
    out: Path = typer.Option(None, help="Write the markdown report here"),
) -> None:
    """Compare BM25, dense, hybrid and hybrid+rerank on the same queries."""
    docs, queries = _load(dataset, data_dir)
    if limit:
        queries = queries[:limit]
    console.print(f"[bold]{dataset}[/]: {len(docs)} documents, {len(queries)} queries")
    retrievers = build_retrievers(docs, embedder=embedder, reranker=_reranker(reranker))
    reports = []
    for name, r in retrievers.items():
        with console.status(f"evaluating {name}"):
            reports.append(evaluate(r, queries))
    table = markdown_table(reports)
    console.print(_rich_table(table, title=f"{dataset}: retrieval eval"))
    misses = reports[-1].failures[:3]
    if misses:
        best_name = escape(reports[-1].name)
        console.print(f"\n[bold]Misses for {best_name}[/] (where the next fix comes from):")
        for m in misses:
            console.print(
                f"  [yellow]{m['query']}[/]\n    expected {', '.join(m['expected'])}"
                f"  [dim]got {', '.join(m['got'])}[/]"
            )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            f"# Retrieval eval: {dataset}\n\nEmbedder: `{embedder}`, reranker: "
            f"`{reranker}`, queries: {len(queries)}\n\n{table}\n",
            encoding="utf-8",
        )
        console.print(f"wrote {out}")


def _rich_table(markdown: str, title: str) -> Table:
    """Render the markdown results table for the terminal, best nDCG@10 in green."""
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in markdown.splitlines()]
    head, body = rows[0], rows[2:]
    col = head.index("ndcg@10")
    best = max(float(r[col]) for r in body)
    short = {"nDCG@10 95% CI": "nDCG 95% CI", "p vs first": "p", "p50 ms": "ms"}
    table = Table(title=title)
    for i, name in enumerate(head):
        table.add_column(short.get(name, name), justify="left" if i == 0 else "right", no_wrap=True)
    for r in body:
        cells = [escape(c) for c in r]
        if float(r[col]) == best:
            cells[col] = f"[bold green]{r[col]}[/]"
        table.add_row(*cells)
    return table


@app.command()
def ask(
    question: str,
    dataset: str = typer.Option("sample"),
    embedder: str = typer.Option("lsa"),
    rerank: bool = typer.Option(True, help="Rerank the shortlist with Claude"),
    data_dir: Path = typer.Option(Path("data")),
) -> None:
    """Answer a question with citations (needs Claude credentials)."""
    from sift_rag.llm import ClaudeLLM
    from sift_rag.rerankers import LLMReranker

    llm = ClaudeLLM()
    docs, _ = _load(dataset, data_dir)
    retrievers = build_retrievers(
        docs, embedder=embedder, reranker=LLMReranker(llm) if rerank else None
    )
    retriever = retrievers["hybrid+rerank" if rerank else "hybrid"]
    result = RAGPipeline(retriever, llm).ask(question)
    console.print(Markdown(result.answer))
    if not result.answerable:
        console.print("[yellow]The corpus does not fully answer this question.[/]")
    for i, hit in enumerate(result.sources, start=1):
        console.print(f"  [dim]source {i}: {hit.chunk.title} ({hit.chunk.id})[/]")
    if result.invalid_citations:
        console.print(f"[red]Dropped hallucinated citations: {result.invalid_citations}[/]")
    console.print(
        f"[dim]{llm.usage.calls} calls, {llm.usage.input_tokens} in / "
        f"{llm.usage.output_tokens} out tokens[/]"
    )


if __name__ == "__main__":
    app()
