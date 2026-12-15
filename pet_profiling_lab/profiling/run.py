"""Execution entry point. run() is the one function notebooks and jobs call."""
from __future__ import annotations

import logging

from . import utils
from .agent import analyze, next_questions, vision_proposals

log = logging.getLogger("profiling.run")


def run(spark, settings: dict | None = None, dry_run: bool = True) -> dict[str, object]:
    """Run the profiling agent. Returns {table_name: DataFrame}.

    dry_run=True (default) builds both outputs in memory and writes nothing.
    """
    settings = settings or utils.load_settings()
    llm = utils.LLMClient(settings)
    target = utils.target_fqn(settings)

    profiles = analyze(spark, settings)
    outputs = {
        "pet_profile_completeness": next_questions(spark, settings, llm, profiles),
        "profile_enrichment_proposals": vision_proposals(spark, settings, llm, profiles),
    }
    if dry_run:
        log.info("Dry run - outputs kept in memory, nothing written.")
    else:
        outputs = {name: utils.save_table(spark, target, df, name) for name, df in outputs.items()}
    return outputs
