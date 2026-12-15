# Progressive Profiling Lab

Minimal, self-contained copy of the **progressive_profiling** agent from
`../pet_personalization_agents` - refine it here, then port the changes back.
Reads the same bronze tables; writes go to a separate schema
(`pet_personalization.profiling_lab`) so lab runs never touch the main suite's outputs.

## Structure (4 modules - that's the whole codebase)

```
pet_profiling_lab/
├── settings.yaml                   # every tunable: tables, models, thresholds, limits
├── requirements.txt
├── profiling/
│   ├── models.py                   # pydantic: attribute catalogue, PetProfile, LLM output contracts
│   ├── utils.py                    # utilities: settings, bronze reads, table writes, LLM client
│   ├── agent.py                    # agent logic: analyze, next_questions, vision_proposals, conversational_turn
│   └── run.py                      # execution: run(spark, dry_run) - the one entry point
├── notebooks/test_progressive_profiling
└── tests/test_profiling.py         # pytest tests/ (models + rules, no Spark/LLM)
```

No `__init__.py`, no class hierarchies, no repository/context wiring: `models.py`
defines every data shape (pydantic), `utils.py` does all I/O, `agent.py` is four
plain functions, `run.py` executes. Every LLM response is validated into a
pydantic model from `models.py` before it is used.

## Outputs

* `pet_profile_completeness` - one row per active pet: known/missing attributes
  (10 attributes, weights sum to 100), completion score, next-best question
  (LLM-phrased for up to `llm_batch_limit` pets, template fallback otherwise).
* `profile_enrichment_proposals` - vision proposals for the pets most in need
  (breed/size/age gaps, worst completion first), built from the images in the
  image volume (stored as proposals, never written back to source).

## Running / testing

1. `notebooks/test_progressive_profiling` - `dry_run=true` (default) writes nothing.
2. Tune `runtime.llm_batch_limit` and `profiling.vision_accept_confidence` in `settings.yaml`.
3. `pytest tests/` for the pure-python tests.

Known caveats: `pods_photo` URLs are not downloadable in this workspace (placeholder hosts),
so batch vision calls fail and are skipped (empty proposals table). To test vision for
real, drop pet photos into `profiling.image_volume`
(`/Volumes/pet_personalization/bronze/image_repo`) and run the notebook's volume cell:
each image is read from the volume and analysed (species/breed/size/age/confidence)
into the same `VisionReading` contract the batch flow validates; pass `delete=True` to
consume each image after analysis (one-shot test queue). AI Gateway guardrails (safety + PII)
apply to every call; blocked calls fall back to templates. Without a token everything
runs rule-based (offline mode).

## Databricks App (`app.py`, `app.yaml`)

Streamlit front end, deployed from this folder as app `pet-profile-enrichment`:
enter a pet id -> profile completeness, attribute status, next-best question;
upload a photo -> vision reading, completion before/after, filled attributes, new
next question (with a warning when the photo's species contradicts the profile);
"Save proposal and photo" stores the photo as `<pet_id>.<ext>` in the image volume and
appends a row to `profile_enrichment_proposals` (the next batch run re-analyses that
photo for the same pet). `app.py` is UI only: it reuses `agent.enrich_from_image`,
`next_question_for`, `models.PetProfile` and `utils.LLMClient` / `sql_query`, and the
profiling modules import without Spark.

App setup (once):
* Resources: `sql-warehouse` (CAN_USE) - key must be `sql-warehouse` (app.yaml reads it),
  serving endpoint `databricks-gpt-5-4-mini` (CAN_QUERY), volume
  `pet_personalization.bronze.image_repo` (WRITE_VOLUME).
* UC grants for the app service principal: USE CATALOG `pet_personalization`; USE SCHEMA
  `bronze`, `profiling_lab`; SELECT on `profiling_lab.pet_profile_completeness` and
  `bronze.customer_pet_master`; MODIFY on `profiling_lab.profile_enrichment_proposals`.
* Redeploy: `databricks apps deploy pet-profile-enrichment --source-code-path <this folder>`.
* The batch run overwrites `pet_profile_completeness`; run the notebook once before using the app.

## Porting back

The logic maps 1:1 to the main suite's `ProgressiveProfilingAgent` components
(`ProfileAnalyzer` -> `analyze`, `QuestionGenerator` -> `next_questions`,
`VisionEnrichmentTool` -> `vision_proposals`, `ConversationalProfiler` ->
`conversational_turn`). After refining here, apply the same changes there and run
its tests plus a `dry_run=true` batch before writing tables for real.
