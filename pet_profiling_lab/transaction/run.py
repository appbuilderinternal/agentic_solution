"""Execution entry point for the transaction-pattern agent. run() is what notebooks and jobs call."""
from __future__ import annotations

import logging

from profiling import utils

from .agent import alerts, analyze, insights

log = logging.getLogger("transaction.run")


def run(spark, settings: dict | None = None, dry_run: bool = True) -> dict[str, object]:
    """Build customer_behavior and customer_alerts. Returns {table_name: DataFrame}.

    dry_run=True (default) keeps both outputs in memory and writes nothing.
    """
    settings = settings or utils.load_settings()
    llm = utils.LLMClient(settings)
    target = utils.target_fqn(settings)

    behavior = analyze(spark, settings).cache()
    outputs = {
        "customer_behavior": insights(spark, settings, llm, behavior),
        "customer_alerts": alerts(spark, settings, behavior),
    }
    if dry_run:
        log.info("Dry run - outputs kept in memory, nothing written.")
    else:
        outputs = {name: utils.save_table(spark, target, df, name) for name, df in outputs.items()}
    return outputs
