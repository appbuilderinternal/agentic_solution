"""Progressive-profiling logic - four functions, one per capability:

* analyze(spark, settings)                  -> profile completeness per pet (batch)
* next_questions(spark, settings, llm, ...) -> LLM phrasing of the next-best question (batch)
* vision_proposals(spark, settings, llm, ..) -> breed/size/age proposals from photos (batch)
* conversational_turn(llm, profile, msg)     -> one chat turn (real-time)
* enrich_from_image(llm, profile, image, ..) -> one uploaded photo -> enriched profile (real-time, used by app.py)

All data shapes live in models.py; all I/O in utils.py.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

try:
    from pyspark.sql import DataFrame, functions as F
except ImportError:  # Databricks App: no Spark - only the real-time functions are used
    DataFrame = F = None

from . import utils
from .models import (ATTRIBUTES, FALLBACK_QUESTIONS, MISSING_TOKENS, NextQuestion, PetProfile,
                     ProfileTurn, VisionReading)

log = logging.getLogger("profiling.agent")

PROMPTS = {
    "next_question": """You help a pet parent complete their pet's profile with minimal effort.
Given the profile and the attribute to obtain, write ONE short, friendly question that uses the pet's name.
If the attribute is "photo", invite a photo upload and explain it can reveal breed, age and size.
Return JSON: {"question": "...", "channel": "chat"|"photo"}""",
    "conversation": """You are a progressive profiling assistant for a pet retailer.
Given the current pet profile and the customer's latest message, extract ONLY attributes the customer
explicitly stated: breed, birth_date (YYYY-MM-DD), gender, weight (lbs), spayed_neutered (bool), color.
Never guess. Then ask the single best next question for the most valuable missing attribute.
Return JSON: {"updates": {...}, "next_question": "..." | null}""",
    "vision": """Identify the pet in the photo. Use null for anything you are unsure of.
Return JSON: {"species": str|null, "breed": str|null, "size": "Small"|"Medium"|"Large"|null,
"age_range": "Puppy/Kitten"|"Young Adult"|"Adult"|"Senior"|null, "confidence": 0-1}""",
}


def _known(col: str):
    """Column expression: is this attribute filled with a real value?"""
    c = F.col(col)
    if col == "HAS_PHOTO":
        return F.coalesce(c, F.lit(False))
    known = c.isNotNull() & ~F.lower(F.trim(c.cast("string"))).isin(*MISSING_TOKENS)
    return known & (c > 0) if col == "PET_WEIGHT_AMT" else known


def _llm_rows(llm, limit: int, df: DataFrame) -> list:
    """Collect at most `limit` rows for LLM processing (nothing when offline)."""
    return df.limit(limit).collect() if getattr(llm, "enabled", False) else []


def _safe_llm(fn, row) -> dict | None:
    """Run one LLM call; guardrail blocks and errors are logged and skipped, never fail the batch."""
    try:
        return fn(row)
    except utils.LLMBlocked as e:
        log.info("LLM call blocked by guardrail: %s", e)
    except Exception as e:  # noqa: BLE001 - one bad call must not break the run
        log.warning("LLM call failed: %s", e)
    return None


# ---------------- batch capabilities ----------------

def analyze(spark, settings: dict) -> DataFrame:
    """One row per active pet: known/missing attributes, completion score, next-best question."""
    src = utils.source_fqn(settings)
    df = (utils.pet_profiles(spark, src)
          .join(utils.pet_photos(spark, src).withColumnRenamed("pet_id", "PET_ID"), "PET_ID", "left")
          .withColumn("HAS_PHOTO", F.col("photo_url").isNotNull()))
    for a in ATTRIBUTES:
        df = df.withColumn(f"_k_{a.name}", _known(a.column))

    def k(n):
        return F.col(f"_k_{n}")

    def not_null(x):
        return x.isNotNull()

    score = sum(F.when(k(a.name), F.lit(a.weight)).otherwise(F.lit(0)) for a in ATTRIBUTES)
    askable = [a for a in ATTRIBUTES if a.name not in ("name", "photo")]
    next_attr = F.filter(F.array(*[
        F.when(~k(a.name), F.struct(F.lit(a.ask_priority).alias("p"), F.lit(a.name).alias("n")))
        for a in askable]), not_null)
    vision_gap = F.exists(F.array(*[~k(a.name) for a in ATTRIBUTES if a.vision_resolvable]), lambda x: x)

    df = (df.withColumn("completion_score", score)
          .withColumn("known_attributes",
                      F.filter(F.array(*[F.when(k(a.name), F.lit(a.name)) for a in ATTRIBUTES]), not_null))
          .withColumn("missing_attributes",
                      F.filter(F.array(*[F.when(~k(a.name), F.lit(a.name)) for a in ATTRIBUTES]), not_null))
          .withColumn("inferred_attributes",
                      F.when(k("size"), F.array(F.lit("size:breed_lookup")))
                       .otherwise(F.array().cast("array<string>")))
          .withColumn("next_attribute",
                      F.when(~k("photo") & vision_gap, F.lit("photo"))
                       .otherwise(F.array_min(next_attr).getField("n"))))

    templates = F.create_map(*[x for kv in FALLBACK_QUESTIONS.items() for x in (F.lit(kv[0]), F.lit(kv[1]))])
    df = df.withColumn("next_question", F.regexp_replace(
        templates[F.col("next_attribute")], r"\{name\}", F.coalesce(F.col("PET_NM"), F.lit("your pet"))))

    return df.select(
        F.col("PET_ID").alias("pet_id"), F.col("CUSTOMER_EID").alias("customer_eid"),
        F.col("PERSON_ID").alias("person_id"), F.col("PET_NM").alias("pet_name"),
        F.col("PET_SPECIES_ID").alias("species_id"), F.col("PET_SPECIES_DESC").alias("species"),
        F.col("PET_BREED_DESC").alias("breed"), F.col("BREED_SIZE_CD").alias("breed_size"),
        F.col("PET_BIRTH_DT").alias("birth_dt"), F.col("PET_GENDER_NM").alias("gender"),
        F.col("PET_WEIGHT_AMT").alias("weight"), F.col("PET_SPAYED_NEUTERED_IND").alias("spayed_neutered"),
        F.col("PET_MEDICAL_CONDITIONS_DESC").alias("medical_conditions"), "photo_url",
        "completion_score", "known_attributes", "missing_attributes", "inferred_attributes",
        "next_attribute", "next_question")


def next_questions(spark, settings: dict, llm, profiles: DataFrame) -> DataFrame:
    """LLM-phrased questions for the least-complete pets; template fallback for the rest."""
    limit = settings["runtime"]["llm_batch_limit"]

    def one(r):
        payload = {"pet": {"name": r.pet_name, "species": r.species, "breed": r.breed},
                   "missing": list(r.missing_attributes), "attribute_to_obtain": r.next_attribute}
        out: NextQuestion = llm.chat(PROMPTS["next_question"], json.dumps(payload, default=str), NextQuestion)
        return {"pet_id": r.pet_id, "llm_question": out.question, "question_channel": out.channel}

    rows = _llm_rows(llm, limit, profiles.where(F.col("next_attribute").isNotNull()).orderBy("completion_score"))
    results = [r for row in rows if (r := _safe_llm(one, row))]
    q = spark.createDataFrame(results, schema="pet_id long, llm_question string, question_channel string")
    return (profiles.join(q, "pet_id", "left")
            .withColumn("next_question", F.coalesce("llm_question", "next_question")).drop("llm_question"))


PROPOSAL_SCHEMA = ("pet_id long, photo_url string, vision_species string, vision_breed string, "
                   "vision_size string, vision_age_range string, vision_confidence double, accepted boolean")


def vision_proposals(spark, settings: dict, llm, profiles: DataFrame) -> DataFrame:
    """Enrichment proposals from the image volume, for the pets most in need.

    The bronze `photo_url` values are placeholder hosts the endpoint cannot download
    ("Failed to download file" / invalid_image_url), so the photo source is
    `profiling.image_volume` instead. A file named `<pet_id>.ext` (how the app saves
    uploads) belongs to that pet; any other image is proposed for the pets with
    vision-resolvable gaps, worst completion score first. Images are kept, so reruns
    re-analyse them. Proposals are stored, never written back to source data.
    """
    limit = settings["runtime"]["llm_batch_limit"]
    accept = settings["profiling"]["vision_accept_confidence"]
    volume_dir = settings["profiling"]["image_volume"]

    images = utils.list_volume_images(volume_dir)
    if not getattr(llm, "enabled", False) or not images:
        if not images:
            log.info("No images in %s - enrichment proposals stay empty.", volume_dir)
        return spark.createDataFrame([], schema=PROPOSAL_SCHEMA)

    by_pet = {int(Path(p).stem): p for p in images if Path(p).stem.isdigit()}
    loose = [p for p in images if not Path(p).stem.isdigit()]
    pairs = []
    if by_pet:  # images named after a pet go to that pet
        pairs += [(r, by_pet[r.pet_id]) for r in profiles.where(F.col("pet_id").isin(list(by_pet))).collect()]
    if loose:   # the rest go to the neediest pets
        gaps = F.arrays_overlap("missing_attributes",
                                F.array(*[F.lit(x) for x in ("breed", "birth_date", "size", "color")]))
        needy = (profiles.where(gaps & ~F.col("pet_id").isin(list(by_pet) or [-1]))
                 .orderBy("completion_score").limit(len(loose)).collect())
        pairs += list(zip(needy, loose))

    def one(pair):
        pet, path = pair
        out: VisionReading = llm.vision(PROMPTS["vision"], "Analyse this pet photo.",
                                        utils.image_to_data_url(path), VisionReading)
        return {"pet_id": pet.pet_id, "photo_url": path, "vision_species": out.species,
                "vision_breed": out.breed, "vision_size": out.size,
                "vision_age_range": out.age_range, "vision_confidence": out.confidence,
                "accepted": out.confidence >= accept}

    results = [r for pair in pairs[:limit] if (r := _safe_llm(one, pair))]
    return spark.createDataFrame(results, schema=PROPOSAL_SCHEMA)


# ---------------- real-time capability ----------------

def conversational_turn(llm, profile: PetProfile, message: str) -> dict:
    """One chat turn: extract explicitly stated attributes, return the updated profile."""
    out: ProfileTurn = llm.chat(PROMPTS["conversation"],
                                json.dumps({"profile": profile.model_dump(), "message": message}, default=str),
                                ProfileTurn)
    updates = {k: v for k, v in out.updates.model_dump().items() if v is not None}
    updated = profile.model_copy(update=updates)
    return {"profile": updated, "completion": updated.completion, "missing": updated.missing,
            "next_question": out.next_question}


def next_question_for(profile: PetProfile) -> tuple[str | None, str | None]:
    """Pure-python twin of analyze()'s next-best question: (attribute, template question)."""
    missing = profile.missing
    vision_gap = any(a.vision_resolvable and a.name in missing for a in ATTRIBUTES)
    if "photo" in missing and vision_gap:
        attr = "photo"
    else:
        askable = [a for a in ATTRIBUTES if a.name in missing and a.name not in ("name", "photo")]
        attr = min(askable, key=lambda a: a.ask_priority).name if askable else None
    if attr is None:
        return None, None
    return attr, FALLBACK_QUESTIONS[attr].replace("{name}", profile.name or "your pet")


def enrich_from_image(llm, profile: PetProfile, image_data_url: str, accept: float) -> dict:
    """Analyse one uploaded photo and propose fills for the pet's missing attributes.

    Only gaps are filled (known values are never overwritten), and only when the vision
    confidence reaches `accept`; age comes back as a range, so birth_date is marked approximate.
    """
    reading: VisionReading = llm.vision(PROMPTS["vision"], "Analyse this pet photo.",
                                        image_data_url, VisionReading)
    accepted = reading.confidence >= accept
    updates: dict = {"photo": True}
    if accepted:
        for field in ("species", "breed", "size"):
            value = getattr(reading, field)
            if value and field in profile.missing:
                updates[field] = value
        if reading.age_range and "birth_date" in profile.missing:
            updates["birth_date"] = f"approx. {reading.age_range}"
    enriched = profile.model_copy(update=updates)
    next_attr, question = next_question_for(enriched)
    return {"reading": reading, "accepted": accepted, "applied": updates,
            "before": profile.completion, "after": enriched.completion, "profile": enriched,
            "next_attribute": next_attr, "next_question": question}


# ---------------- vision testing from the image volume ----------------

def vision_from_volume(llm, volume_dir: str, delete: bool = True) -> list[dict]:
    """One-shot image test: analyse every image in a volume directory, then delete it.

    Drop pet photos into the volume (profiling.image_volume in settings.yaml), call this,
    and each image is read, analysed by the vision model into a VisionReading (species,
    breed, size, age range, confidence), and removed from the volume once processed -
    the volume works as a simple one-shot test queue. Images that fail (e.g. a guardrail
    block) are kept so they can be retried.
    """
    results = []
    for path in utils.list_volume_images(volume_dir):
        out: VisionReading = llm.vision(PROMPTS["vision"], "Analyse this pet photo.",
                                        utils.image_to_data_url(path), VisionReading)
        if delete:
            utils.delete_volume_file(path)   # extracted - consume the test image
            log.info("%s analysed and deleted", path)
        results.append({"file": path, **out.model_dump()})
    return results

