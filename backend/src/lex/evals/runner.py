"""Running evals: what ``lex-eval retrieval``, ``calibrate`` and ``run`` do, as functions the
experiments and the CI gate call too.

Each run starts from an ``EvalRun`` (its items, config and provenance), builds the
pipeline the API runs, with the eval config injected, and writes its report to
``<reports_dir>/<run_id>/``.
"""

import asyncio
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

from lex.core.models_config import load_models_config
from lex.core.settings import Settings
from lex.db.engine import create_engine
from lex.embeddings.local import LocalEmbedder
from lex.evals.answer_report import AnswerReport
from lex.evals.answer_report import build_report as build_answer_report
from lex.evals.answer_report import write_report as write_answer_report
from lex.evals.answers import AnswerItem, Harness, InjectionRun, run_answers
from lex.evals.budget import RunBudget
from lex.evals.calibrate import (
    CalibrationReport,
    GateSample,
    gate_config,
    gate_sample,
    operating_point,
    write_gate_config,
)
from lex.evals.calibrate import calibrate as calibrate_signal
from lex.evals.calibrate import render_markdown as render_calibration
from lex.evals.concurrency import map_bounded
from lex.evals.config import EvalConfig, load_eval_config
from lex.evals.corpus import frozen_sha256
from lex.evals.dataset import GoldenItem, dataset_sha256, load_dataset
from lex.evals.judges import Judges, Rubrics
from lex.evals.report import RetrievalReport, RunInfo, build_report, git_state, make_run_id
from lex.evals.report import write_report as write_retrieval_report
from lex.evals.retrieval import ItemResult, aggregate, run_retrieval
from lex.generation.gate import Thresholds, load_gate_config
from lex.llm.cache import LLMCache
from lex.llm.client import LLMClient
from lex.llm.factory import build_provider
from lex.llm.types import Message
from lex.retrieval.glossary import Glossary
from lex.retrieval.query import plan_query
from lex.retrieval.rerank import LocalReranker
from lex.retrieval.retriever import RetrievalResult, Retriever
from lex.retrieval.store import PostgresCorpus

type SplitChoice = Literal["test", "dev", "all"]
type Progress = Callable[[int, int], None]


def current_command() -> str:
    return " ".join(["lex-eval", *sys.argv[1:]])


def read_subset(path: Path) -> list[str]:
    """Item IDs, one per line; blank lines and ``#`` comments are ignored."""
    lines = (line.split("#", 1)[0].strip() for line in path.read_text("utf-8").splitlines())
    return [line for line in lines if line]


@dataclass(frozen=True)
class EvalRun:
    """What every eval run starts from: its items, config and provenance."""

    created_at: datetime
    kind: str
    dataset: Path
    split: SplitChoice
    corpus_sha256: str
    items: list[GoldenItem]
    provisional: bool
    eval_config: EvalConfig
    settings: Settings
    concurrency: int
    command: str = field(default_factory=current_command)

    @classmethod
    def start(
        cls,
        data_dir: Path,
        kind: str,
        dataset: Path,
        split: SplitChoice,
        config: Path,
        concurrency: int,
        limit: int | None = None,
        *,
        subset: Sequence[str] | None = None,
        command: str | None = None,
    ) -> "EvalRun":
        """``subset``: only these item IDs (in this order), each of which must be an
        active item of the split."""
        loaded = load_dataset(dataset)
        corpus_sha256 = frozen_sha256(data_dir)
        if loaded.corpus_sha256 != corpus_sha256:
            raise ValueError(f"{dataset} was generated from another corpus; run lex-eval validate")
        items = loaded.select(None if split == "all" else split)
        if subset is not None:
            by_id = {item.id: item for item in items}
            if missing := [i for i in subset if i not in by_id]:
                raise ValueError(
                    f"subset items not active in the {split} split: {', '.join(missing)}"
                )
            items = [by_id[i] for i in subset]
        items = items[:limit]
        return cls(
            created_at=datetime.now(UTC).replace(microsecond=0),
            kind=kind,
            dataset=dataset,
            split=split,
            corpus_sha256=corpus_sha256,
            items=items,
            provisional=any(item.review.status == "unreviewed" for item in items),
            eval_config=load_eval_config(config),
            settings=Settings(),
            concurrency=concurrency,
            command=command or current_command(),
        )

    @property
    def embedding_model(self) -> str:
        return self.eval_config.retrieval.embedding_model or self.settings.embedding_model

    @property
    def reranker_model(self) -> str:
        return self.eval_config.reranker_model or self.settings.reranker_model

    def info(self, models: dict[str, str]) -> RunInfo:
        return RunInfo(
            run_id=make_run_id(self.created_at, self.kind, self.split, self.eval_config.name),
            created_at=self.created_at,
            command=self.command,
            git=git_state(Path.cwd()),
            dataset=str(self.dataset),
            dataset_sha256=dataset_sha256(self.dataset),
            corpus_sha256=self.corpus_sha256,
            split=self.split,
            config_name=self.eval_config.name,
            config=self.eval_config.model_dump(mode="json"),
            models=models,
            concurrency=self.concurrency,
        )


def unique_info(info: RunInfo, reports_dir: Path) -> RunInfo:
    """``info`` with a run ID no report in ``reports_dir`` has yet (``-2``, ``-3``, ... for
    runs that started in the same second)."""
    run_id, n = info.run_id, 1
    while (reports_dir / run_id).exists():
        n += 1
        run_id = f"{info.run_id}-{n}"
    return info.model_copy(update={"run_id": run_id})


type SearchFn = Callable[[str, Sequence[Message]], Awaitable[RetrievalResult]]


@dataclass
class _Parts:
    """The local models and the retriever of a run."""

    models: dict[str, str]
    retriever: Retriever
    engine_dispose: Callable[[], Awaitable[None]]


def _parts(setup: EvalRun) -> _Parts:
    settings = setup.settings
    config = setup.eval_config.retrieval
    models_config = load_models_config(settings.models_config)
    embedding = models_config.embedding(setup.embedding_model)
    reranker = (
        LocalReranker(models_config.reranker(setup.reranker_model), settings.model_cache_dir)
        if config.rerank
        else None
    )
    engine = create_engine(settings.database_url.get_secret_value())
    retriever = Retriever(
        PostgresCorpus(engine, config),
        LocalEmbedder(embedding, settings.model_cache_dir),
        reranker,
        config,
    )
    models = {
        "embedding": f"{embedding.fastembed_model}@{embedding.revision[:12]}",
        "reranker": setup.reranker_model if config.rerank else "off",
    }
    return _Parts(models, retriever, engine.dispose)


@asynccontextmanager
async def search_context(
    setup: EvalRun, max_cost_usd: float, cache: Path
) -> AsyncIterator[tuple[SearchFn, dict[str, str]]]:
    """Query planning and retrieval as a live question gets them, with the eval config;
    and the models that run."""
    settings = setup.settings
    config = setup.eval_config.retrieval
    llm = None
    rewrite = "off"
    if config.rewrite:
        provider = build_provider(settings, load_models_config(settings.models_config).llm)
        rewrite = provider.config.roles["rewrite"].model
        llm = LLMClient(
            provider, ledger=RunBudget(Decimal(str(max_cost_usd))), cache=LLMCache(cache)
        )
    parts = _parts(setup)
    glossary = Glossary.load()

    async def search(question: str, history: Sequence[Message]) -> RetrievalResult:
        plan = await plan_query(question, history, config=config, llm=llm, glossary=glossary)
        return await parts.retriever.retrieve(plan)

    try:
        yield search, {**parts.models, "rewrite": rewrite}
    finally:
        await parts.engine_dispose()
        if llm is not None:
            await llm.aclose()


@asynccontextmanager
async def harness_context(
    setup: EvalRun,
    max_cost_usd: float,
    cache: Path,
    rubrics: Rubrics | None,
    gate: Path | None = None,
) -> AsyncIterator[tuple[Harness, dict[str, str], RunBudget]]:
    """The answer pipeline as the API runs it, with the eval config and the confidence
    gate's thresholds (``gate``, default ``config/gate.yaml``, applied only if calibrated
    for this configuration); the judges; the models that run; the run's spend ledger."""
    settings = setup.settings
    config = setup.eval_config.retrieval
    provider = build_provider(settings, load_models_config(settings.models_config).llm)
    roles = provider.config.roles
    gate_file = load_gate_config(gate or settings.gate_config)
    thresholds = gate_file.thresholds_for(
        reranker_model=setup.reranker_model,
        embedding_model=setup.embedding_model,
        chunk_set=config.chunk_set,
    )
    budget = RunBudget(Decimal(str(max_cost_usd)))
    llm = LLMClient(provider, ledger=budget, cache=LLMCache(cache))
    parts = _parts(setup)
    models = {
        **parts.models,
        "rewrite": roles["rewrite"].model if config.rewrite else "off",
        "generate": roles["generate"].model,
        "judge": roles["judge"].model if rubrics is not None else "off",
        "gate": gate_file.calibrated_by
        if thresholds != Thresholds() and gate_file.calibrated_by
        else "uncalibrated",
    }
    harness = Harness(
        llm=llm,
        retriever=parts.retriever,
        glossary=Glossary.load(),
        config=config,
        thresholds=thresholds,
        judges=Judges(llm, rubrics) if rubrics is not None else None,
    )
    try:
        yield harness, models, budget
    finally:
        await parts.engine_dispose()
        await llm.aclose()


def retrieval_eval(
    setup: EvalRun,
    *,
    max_cost_usd: float,
    cache: Path,
    reports_dir: Path,
    on_done: Progress | None = None,
) -> tuple[RetrievalReport, Path]:
    async def go() -> tuple[list[ItemResult], dict[str, str]]:
        async with search_context(setup, max_cost_usd, cache) as (search, models):
            results = await run_retrieval(
                setup.items, search, concurrency=setup.concurrency, on_done=on_done
            )
        return results, models

    results, models = asyncio.run(go())
    info = unique_info(setup.info(models), reports_dir)
    report = build_report(info, len(setup.items), results, aggregate(results))
    return report, write_retrieval_report(report, reports_dir)


def calibration(
    setup: EvalRun,
    *,
    max_false_refusal: float,
    write: Path | None,
    max_cost_usd: float,
    cache: Path,
    reports_dir: Path,
    on_done: Progress | None = None,
) -> tuple[CalibrationReport, Path]:
    """Calibrate the confidence gate on ``setup``'s items (the dev split)."""

    async def go() -> tuple[list[GateSample], dict[str, str]]:
        async with search_context(setup, max_cost_usd, cache) as (search, models):

            async def sample(item: GoldenItem) -> GateSample:
                history = [Message(role=t.role, content=t.content) for t in item.history]
                return gate_sample(item, await search(item.question, history))

            samples = await map_bounded(
                setup.items, sample, concurrency=setup.concurrency, on_done=on_done
            )
        return samples, models

    samples, models = asyncio.run(go())
    report = CalibrationReport(
        run=unique_info(setup.info(models), reports_dir),
        provisional=setup.provisional,
        max_false_refusal=max_false_refusal,
        uncalibrated=operating_point(samples, "rerank", None),
        rerank=calibrate_signal(samples, "rerank", max_false_refusal),
        vector=calibrate_signal(samples, "vector", max_false_refusal),
        samples=samples,
    )
    directory = reports_dir / report.run.run_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "calibration.json").write_text(report.model_dump_json(indent=2) + "\n")
    (directory / "calibration.md").write_text(render_calibration(report))
    if write is not None:
        write_gate_config(
            write,
            gate_config(
                report,
                reranker_model=setup.reranker_model,
                embedding_model=setup.embedding_model,
                chunk_set=setup.eval_config.retrieval.chunk_set,
            ),
        )
    return report, directory


def answer_eval(
    setup: EvalRun,
    *,
    rubrics: Rubrics | None,
    injection: bool,
    max_cost_usd: float,
    cache: Path,
    reports_dir: Path,
    gate: Path | None = None,
    on_done: Progress | None = None,
) -> tuple[AnswerReport, Path]:
    async def go() -> tuple[list[AnswerItem], list[InjectionRun], dict[str, str], Decimal]:
        async with harness_context(setup, max_cost_usd, cache, rubrics, gate) as (
            harness,
            models,
            budget,
        ):
            items, runs = await run_answers(
                setup.items,
                harness,
                concurrency=setup.concurrency,
                synthetic=injection,
                on_done=on_done,
            )
        return items, runs, models, budget.spent_usd

    items, runs, models, spent = asyncio.run(go())
    report = build_answer_report(
        unique_info(setup.info(models), reports_dir),
        items,
        runs,
        spent_usd=spent,
        judged=rubrics is not None,
    )
    return report, write_answer_report(report, reports_dir)
