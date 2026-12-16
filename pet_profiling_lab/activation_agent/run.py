"""Execution entry point for the predictive-activation agent. run() is what notebooks and jobs call."""
from __future__ import annotations

import logging
from datetime import date

from profiling import utils

from .agent import items_sql, recommend
from .models import PLAN_SCHEMA

log = logging.getLogger("activation_agent.run")

PET_COLS = ("pet_id", "customer_eid", "pet_name", "species", "breed", "breed_size", "birth_dt", "weight",
            "medical_conditions", "completion_score")


def run(spark, settings: dict | None = None, dry_run: bool = True) -> dict[str, object]:
    """Build pet_recommendations (one row per scored pet). Needs the profiling and transaction
    outputs in the target schema. LLM personalization for the first llm_batch_limit pets, rules for
    the rest. dry_run=True (default) keeps the output in memory and writes nothing."""
    settings = settings or utils.load_settings()
    cfg, src, target = settings["activation"], utils.source_fqn(settings), utils.target_fqn(settings)
    as_of = date.fromisoformat(cfg["as_of_date"]) if cfg.get("as_of_date") else None
    llm = utils.LLMClient(settings)
    limit = settings["runtime"]["llm_batch_limit"]

    items = [r.asDict() for r in spark.sql(items_sql(src)).collect()]          # small catalogue
    behavior = {r.customer_eid: r.asDict() for r in spark.table(f"{target}.customer_behavior").collect()}
    pets = spark.table(f"{target}.pet_profile_completeness").select(*PET_COLS).orderBy("pet_id").collect()

    rows = []
    for i, p in enumerate(pets):
        plan = recommend(p.asDict(), behavior.get(p.customer_eid), items, llm if i < limit else None,
                         as_of, cfg["products_per_pet"])
        rows.append(plan.to_record())
    log.info("Recommendations for %d pets (%d via LLM).", len(rows), sum(r["source"] == "llm" for r in rows))
    outputs = {"pet_recommendations": spark.createDataFrame(rows, schema=PLAN_SCHEMA)}
    if dry_run:
        log.info("Dry run - output kept in memory, nothing written.")
    else:
        outputs = {name: utils.save_table(spark, target, df, name) for name, df in outputs.items()}
    return outputs
