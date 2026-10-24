"""End-to-end experiment orchestration.

Each stage reads the previous stage's artefact from disk rather than holding
it in memory. On a Colab session that is the difference between a run that
survives a reconnect and one that does not, and it is also what makes the
per-stage cost accounting possible, since a stage has to start and stop the
clock for its own wall time to be meaningful.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .analysis.compute_cost import StageCost
from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class StageOutputs:
    """Files produced by a run, keyed by stage name."""

    captioning_zero_shot: Path | None = None
    captioning_fine_tuned: Path | None = None
    adapter: Path | None = None
    retrieval: Path | None = None
    caption_metrics: Path | None = None
    failures: Path | None = None
    cost_report: Path | None = None
    extras: dict[str, Path] = field(default_factory=dict)

    def all_paths(self) -> dict[str, Path]:
        payload: dict[str, Path | None] = {
            "captioning_zero_shot": self.captioning_zero_shot,
            "captioning_fine_tuned": self.captioning_fine_tuned,
            "adapter": self.adapter,
            "retrieval": self.retrieval,
            "caption_metrics": self.caption_metrics,
            "failures": self.failures,
            "cost_report": self.cost_report,
        }
        payload.update(self.extras)
        return {k: v for k, v in payload.items() if v is not None}

    def to_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in self.all_paths().items()}

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


class ExperimentPipeline:
    """Drive the caption, retrieval, metric and analysis stages in order."""

    def __init__(self, config: Config) -> None:
        config.validate()
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save(self.output_dir / "config.yaml")
        #: Every stage's measured cost, accumulated across the run.
        self.costs: list[StageCost] = []

    # -- helpers ------------------------------------------------------------
    def _split(self, name: str):
        from .data.clotho import load_split

        return load_split(self.config.data.root, name, require_audio=True)

    def caption_path(self, condition: str, split: str | None = None) -> Path:
        split = split or self.config.retrieval.gallery_split
        return self.output_dir / f"captions_{condition}_{split}.json"

    def caption_checkpoint_path(self, condition: str, split: str | None = None) -> Path:
        """Where a captioning run keeps the captions it has produced so far.

        The checkpoint sits in a directory of its own rather than next to the
        final artefact. The figures stage collects the caption files with a
        glob over the output directory, and a run that is only half done
        must not be mistaken for a finished one.
        """
        split = split or self.config.retrieval.gallery_split
        name = self.caption_path(condition, split).name
        return self.output_dir / "checkpoints" / name

    def _audio_root(self) -> Path:
        return Path(self.config.data.root)

    # -- stages -------------------------------------------------------------
    def caption(self, condition: str = "zero_shot", *, limit: int | None = None) -> Path:
        """Caption the gallery split with the base or the fine-tuned model.

        The two conditions share one caption function, one prompt and one set
        of sampling settings, so any difference in the results is attributable
        to the weights rather than to the decoding configuration.
        """
        from .captioning.generate import caption_split
        from .captioning.model import load_captioner

        model_config = self.config.model
        if condition == "fine_tuned":
            adapter = self.config.model.adapter_path or str(self.config.train.output_dir)
            if not Path(adapter).exists():
                raise FileNotFoundError(
                    f"No LoRA adapter at {adapter}. Run the finetune stage first, or set "
                    "model.adapter_path in the config."
                )
            model_config = replace(self.config.model, adapter_path=adapter)

        split_name = self.config.retrieval.gallery_split
        captioner = load_captioner(model_config)
        split = self._split(split_name)

        run = caption_split(
            captioner,
            split,
            self.config.caption,
            self.config.data,
            condition=condition,
            limit=limit,
            audio_root=self._audio_root(),
            checkpoint_path=self.caption_checkpoint_path(condition, split_name),
        )
        if run.cost:
            self.costs.append(run.cost)
        return run.save(self.caption_path(condition, split_name))

    def retrieve(
        self,
        caption_file: Path,
        *,
        condition: str,
        include_oracle: bool = True,
        include_bm25: bool = True,
        include_clap: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        """Evaluate one caption set against the gallery, with baselines.

        Returns:
            The written results path and a mapping of system name to its
            :class:`RetrievalEvaluation`, so the caller can run failure
            analysis on the dense system without reloading anything.
        """
        from .captioning.generate import CaptionRun
        from .retrieval.encoders import get_audio_text_encoder, get_sentence_encoder
        from .retrieval.evaluate import (
            evaluate_caption_retrieval,
            evaluate_clap,
            evaluate_oracle,
            save_evaluations,
        )
        from .retrieval.index import CaptionIndex

        run = CaptionRun.load(caption_file)
        split = self._split(self.config.retrieval.gallery_split)
        captions = {c.file_name: c.caption for c in run.captions}
        recall_at = self.config.retrieval.recall_at
        map_at = self.config.retrieval.map_at
        file_level = self.config.retrieval.report_file_level

        encoder = get_sentence_encoder(self.config.retrieval)
        evaluations: dict[str, Any] = {}

        bm25_index = (
            CaptionIndex.from_captions(split.file_names, captions, enable_bm25=True)
            if include_bm25
            else None
        )

        dense = evaluate_caption_retrieval(
            split,
            captions,
            system=f"gemma4_e2b_{condition}_dense",
            text_encoder=encoder,
            scoring="dense",
            recall_at=recall_at,
            map_at=map_at,
            report_file_level=file_level,
            bm25_index=bm25_index,
        )
        evaluations[dense.system] = dense

        if bm25_index is not None:
            lexical = evaluate_caption_retrieval(
                split,
                captions,
                system=f"gemma4_e2b_{condition}_bm25",
                scoring="bm25",
                recall_at=recall_at,
                map_at=map_at,
                report_file_level=file_level,
                bm25_index=bm25_index,
            )
            evaluations[lexical.system] = lexical

        if include_oracle:
            oracle = evaluate_oracle(
                split,
                text_encoder=encoder,
                recall_at=recall_at,
                map_at=map_at,
            )
            evaluations[oracle.system] = oracle

        if include_clap:
            clap = evaluate_clap(
                split,
                self._audio_root() / split.name,
                encoder=get_audio_text_encoder(self.config.retrieval),
                recall_at=recall_at,
                map_at=map_at,
            )
            evaluations[clap.system] = clap

        ordered = list(evaluations.values())
        self.costs.extend(e.cost for e in ordered if e.cost is not None)

        path = self.output_dir / f"retrieval_{condition}_{split.name}.json"
        save_evaluations(path, ordered)
        return path, evaluations

    def score_captions(self, caption_file: Path) -> Path:
        """Compute audio captioning metrics for one caption set."""
        from .captioning.generate import CaptionRun
        from .metrics.caption_metrics import compute_caption_metrics, flag_out_of_range

        run = CaptionRun.load(caption_file)
        split = self._split(self.config.retrieval.gallery_split)

        candidates = {c.file_name: c.caption for c in run.captions}
        references = {item.file_name: list(item.captions) for item in split.items}

        metrics = compute_caption_metrics(
            candidates,
            references,
            condition=run.condition,
            split=split.name,
            use_aac_metrics=self.config.metrics.use_aac_metrics,
            spice_java_path=self.config.metrics.spice_java_path,
            bertscore_model=self.config.metrics.bertscore_model,
            bertscore_rescale_with_baseline=self.config.metrics.bertscore_rescale_with_baseline,
            bertscore_batch_size=self.config.metrics.bertscore_batch_size,
            bertscore_lang=self.config.metrics.bertscore_lang,
        )

        flags = flag_out_of_range(metrics.metrics)
        for name, message in flags.items():
            logger.warning("%s: %s", name, message)

        path = self.output_dir / f"caption_metrics_{run.condition}_{split.name}.json"
        path.write_text(
            json.dumps({**metrics.to_dict(), "out_of_range_flags": flags}, indent=2),
            encoding="utf-8",
        )
        return path

    def analyse_failures(
        self,
        evaluations: dict[str, Any],
        captions: dict[str, str],
        *,
        system: str | None = None,
        failure_threshold: int = 10,
        max_examples: int = 25,
    ) -> Path:
        """Categorise every failure beyond ``failure_threshold`` for the dense system."""
        from .analysis.failures import analyse_failures
        from .metrics.retrieval_metrics import ranks_for_queries

        split = self._split(self.config.retrieval.gallery_split)

        if system is None:
            candidates = [name for name in evaluations if name.endswith("_dense")]
            if not candidates:
                raise ValueError("No dense system found; pass system= explicitly.")
            system = candidates[0]

        evaluation = evaluations[system]
        query_embeddings = evaluation.query_embeddings
        if query_embeddings is None:
            raise RuntimeError(
                f"Evaluation {system!r} has no query embeddings; dense scoring is required "
                "for score-margin based failure analysis."
            )

        from .retrieval.encoders import get_sentence_encoder

        encoder = get_sentence_encoder(self.config.retrieval)
        caption_embeddings = encoder.encode([captions[c] for c in split.file_names])
        similarities = query_embeddings @ caption_embeddings.T

        from .retrieval.evaluate import _targets

        query_clips, query_texts, targets = _targets(split)
        ranks = ranks_for_queries(similarities, targets)

        lexical_ranks = None
        lexical_system = f"{system.rsplit('_dense', 1)[0]}_bm25"
        if lexical_system in evaluations:
            lexical_ranks = np.asarray(evaluations[lexical_system].ranks, dtype=int)

        report = analyse_failures(
            ranks,
            query_clip_ids=query_clips,
            query_texts=query_texts,
            target_captions=captions,
            clip_ids=split.file_names,
            system=system,
            similarities=similarities,
            lexical_ranks=lexical_ranks,
            failure_threshold=failure_threshold,
            max_examples=max_examples,
        )
        path = self.output_dir / f"failures_{system}.json"
        report.save(path)
        return path

    def write_cost_report(
        self,
        extra: dict[str, Any] | None = None,
        name: str = "compute_cost.json",
    ) -> Path:
        """Write the accumulated per-stage cost report and return its path.

        Several scripts share one output directory, and each starts a fresh
        pipeline, so a single fixed filename would have each run overwrite the
        previous one's measurements. ``name`` lets a caller write to its own
        file so the costs accumulate across the run instead of colliding.
        """
        from .analysis.compute_cost import save_cost_report

        path = self.output_dir / name
        save_cost_report(path, self.costs, extra=extra)
        return path
