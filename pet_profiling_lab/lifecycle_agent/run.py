"""Execution entry point for the lifecycle-intelligence agent. run() is what notebooks and jobs call.

The event store is two tables in the target schema:
* lifecycle_current - one row per pet, overwritten each run (the trusted current stage)
* lifecycle_events  - append-only history of lifecycle change events (INITIAL / STAGE_CHANGE / NEW_PET)
"""
from __future__ import annotations

import logging
from datetime import date

from profiling import utils

from .agent import evaluate_with_store, signals_sql
from .models import CURRENT_SCHEMA, EVENT_SCHEMA

log = logging.getLogger("lifecycle_agent.run")


def run(spark, settings: dict | None = None, dry_run: bool = True) -> dict[str, object]:
    """Classify every scored pet, compare with the event store and emit change events.
    dry_run=True (default) keeps both outputs in memory and writes nothing."""
    settings = settings or utils.load_settings()
    cfg, src, target = settings["lifecycle"], utils.source_fqn(settings), utils.target_fqn(settings)
    as_of = date.fromisoformat(cfg["as_of_date"]) if cfg.get("as_of_date") else date.today()

    rows = spark.sql(signals_sql(src, target, "TRUE", cfg["purchase_window_days"])).collect()
    store = utils.read_table_if_exists(spark, target, "lifecycle_current")
    stored = {r.pet_id: r.asDict() for r in store.collect()} if store is not None else {}

    states = [evaluate_with_store(r.asDict(), stored.get(r.pet_id), as_of, cfg) for r in rows]

    events = [s.event.model_dump() for s in states if s.event]
    log.info("Lifecycle for %d pets, %d new events (store %s).", len(states), len(events),
             "found" if stored else "empty - previous stage inferred")
    outputs = {"lifecycle_current": spark.createDataFrame([s.to_record() for s in states], schema=CURRENT_SCHEMA),
               "lifecycle_events": spark.createDataFrame(events, schema=EVENT_SCHEMA)}
    if dry_run:
        log.info("Dry run - outputs kept in memory, nothing written.")
    else:
        outputs = {"lifecycle_current": utils.save_table(spark, target, outputs["lifecycle_current"], "lifecycle_current"),
                   "lifecycle_events": utils.save_table(spark, target, outputs["lifecycle_events"], "lifecycle_events",
                                                        mode="append")}
    return outputs
