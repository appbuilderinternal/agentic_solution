"""Predictive-activation agent (recommendation & personalization) - "what should we offer this pet next?"

Combines the three upstream outputs - progressive profiling (pet profile), transaction pattern
(behaviour) and lifecycle intelligence - into one context, then runs one function per design component:

* lifecycle(species, birth_date, breed_size)   -> Lifecycle Intelligence: stage, confidence, change events
* build_context(pet, behavior)                  -> Recommendation Context Builder
* product_engine(ctx, items)                    -> Product Recommendation Engine (catalogue items, ranked)
* service_engine(ctx)                           -> Service Recommendation Engine
* content_engine(ctx)                           -> Content Recommendation Engine
* personalize(ctx, ...) / personalize_llm(...)  -> Personalization Engine: next best recommendation + message
* recommend(pet, behavior, items, llm)          -> one ActivationPlan (used by app.py and run.py)

Pure Python (no Spark), so the app runs it in real time. Shapes / catalogue live in models.py.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import date

from profiling import utils

from .models import (CONDITIONS, CONTENT_LIBRARY, GENERIC_CONTENT, ITEM_LIFE_STAGE, MISSING_CATEGORY_MATCH,
                     NON_MERCH_DEPTS, RX_KEYWORD, SENIOR_AGE_CAT, SENIOR_AGE_DOG, SENIOR_AGE_DOG_DEFAULT,
                     STAGE_CHANGE_WINDOW_YEARS, ActivationPlan, BehaviorContext, Lifecycle, PersonalizedChoice,
                     PetContext, Recommendation, RecommendationContext, as_list)

log = logging.getLogger("activation_agent.agent")

PROMPTS = {
    "personalize": """You are the personalization engine of a pet retailer (food, supplies, grooming, PetsHotel,
training, vet). Given ONE pet's context and the candidate product, service and content recommendations as
JSON, choose the single next best recommendation for the pet parent. Choose ONLY from the candidates - copy
its name exactly; never invent products, services, prices or medical advice. Prefer what fits the lifecycle
stage, medical conditions and observed behaviour. Refer to the pet as {pet}.
Return JSON: {"next_best_type": "product"|"service"|"content", "next_best_name": str, "reason": "one sentence",
"confidence": 0-1, "experience": "1-2 friendly sentences to the pet parent that mention {pet}"}""",
}

# The SQL is the same for Spark (run.py) and the SQL warehouse (app.py).
ITEMS_SQL = """
    SELECT i.PRODUCT_ID AS product_id, i.ITEM_DESC AS item_desc, i.BRAND_NAME AS brand,
           i.CATEGORY_DESC AS category, i.LIFE_STAGE_DESC AS life_stage, i.SPECIES_DESC AS species,
           coalesce(i.ALL_PREMIUM_FOOD_ITEM_IND, 0) AS premium, coalesce(i.ALL_FOOD_NATURAL_ITEM_IND, 0) AS natural,
           coalesce(p.popularity, 0) AS popularity
    FROM {src}.item_master_vw i
    LEFT JOIN (SELECT PRODUCT_ID, count(DISTINCT SALES_INSTANCE_ID) AS popularity
               FROM {src}.sales_trans_sku WHERE SALES_TYPE_ID = 1 GROUP BY PRODUCT_ID) p
      ON p.PRODUCT_ID = i.PRODUCT_ID
    WHERE i.DEPARTMENT_DESC NOT IN ({depts})"""


def items_sql(src: str) -> str:
    return ITEMS_SQL.format(src=src, depts=", ".join(f"'{d}'" for d in NON_MERCH_DEPTS))


def _num(v, cast=float):
    try:
        return None if v is None or v == "" else cast(float(v))
    except (TypeError, ValueError):
        return None


def _date(v) -> date | None:
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10]) if v else None
    except ValueError:
        return None


# ---------------- Lifecycle Intelligence ----------------

def lifecycle(species: str | None, birth_date, breed_size: str | None = None, as_of: date | None = None) -> Lifecycle:
    """Stage from species + age (+ breed size for dogs), with confidence and upcoming stage changes."""
    born = _date(birth_date)
    if not born:
        return Lifecycle(events=["Birth date unknown"])
    age = round(((as_of or date.today()) - born).days / 365.25, 1)
    if age < 0:
        return Lifecycle(events=["Birth date in the future"])
    sp = (species or "").strip().lower()
    if sp == "dog":
        senior_at = SENIOR_AGE_DOG.get((breed_size or "").upper(), SENIOR_AGE_DOG_DEFAULT)
        bounds = [(1, "Puppy", "Young Adult"), (2, "Young Adult", "Adult"), (senior_at, "Adult", "Senior")]
        conf = 0.9 if breed_size else 0.8
    elif sp == "cat":
        bounds = [(1, "Kitten", "Young Adult"), (3, "Young Adult", "Adult"), (SENIOR_AGE_CAT, "Adult", "Senior")]
        conf = 0.9
    else:
        bounds, conf = [(1, "Young Adult", "Adult")], 0.6
    stage, events = None, []
    for limit, before, after in bounds:
        if age < limit:
            stage = before
            if limit - age <= STAGE_CHANGE_WINDOW_YEARS:
                events.append(f"Approaching {after}")
            break
    stage = stage or bounds[-1][2]
    if sp == "dog" and not breed_size:
        events.append("Breed size unknown - senior age assumed 7")
    return Lifecycle(stage=stage, age_years=age, confidence=conf, events=events)


# ---------------- Recommendation Context Builder ----------------

def build_context(pet: dict, behavior: dict | None = None, as_of: date | None = None) -> RecommendationContext:
    """Unified pet + behaviour + lifecycle context. `pet` is a pet_profile_completeness row,
    `behavior` a customer_behavior row (either may come from Spark or the SQL warehouse)."""
    p = PetContext(
        pet_id=int(pet["pet_id"]), customer_eid=_num(pet.get("customer_eid"), int), name=pet.get("pet_name"),
        species=pet.get("species"), breed=pet.get("breed"), breed_size=pet.get("breed_size"),
        birth_date=str(pet["birth_dt"])[:10] if pet.get("birth_dt") else None, weight=_num(pet.get("weight")),
        medical_conditions=as_list(pet.get("medical_conditions")),
        completion_score=_num(pet.get("completion_score"), int))
    b = behavior or {}
    bc = BehaviorContext(
        persona=b.get("persona"), preference_tags=as_list(b.get("preference_tags")),
        unused_services=as_list(b.get("unused_services")), missing_categories=as_list(b.get("missing_categories")),
        premium_food_share=_num(b.get("premium_food_share")), natural_food_share=_num(b.get("natural_food_share")),
        preferred_channel=b.get("preferred_channel"), top_brand=b.get("top_brand"),
        **{k: _num(b.get(k), int) or 0 for k in ("grooming_txn_cnt", "hotel_txn_cnt", "training_txn_cnt", "vet_ind")})
    return RecommendationContext(pet=p, behavior=bc, lifecycle=lifecycle(p.species, p.birth_date, p.breed_size, as_of))


# ---------------- Product Recommendation Engine ----------------

def product_engine(ctx: RecommendationContext, items: list[dict], k: int = 3) -> list[Recommendation]:
    """Species- and stage-appropriate catalogue items, scored on lifecycle fit, medical conditions,
    category gaps, food preferences, brand affinity and popularity. At most one item per category."""
    pet, beh, stage = ctx.pet, ctx.behavior, ctx.lifecycle.stage
    target = ITEM_LIFE_STAGE.get(stage or "")
    keywords = {kw: c for c in pet.medical_conditions if c in CONDITIONS for kw in CONDITIONS[c].keywords}
    scored = []
    for it in items:
        if (it.get("species") or "") != (pet.species or ""):
            continue
        life, desc = it.get("life_stage") or "", (it.get("item_desc") or "").upper()
        if life not in ("All Life Stages", target):
            continue
        score, reasons = 0.0, []
        if target and life == target:
            score += 2
            reasons.append(f"made for {stage.lower()} {(pet.species or 'pet').lower()}s")
        hits = [c for kw, c in keywords.items() if kw in desc]
        if hits:
            score += 2.5
            reasons.insert(0, f"supports {hits[0].lower()}")
        elif RX_KEYWORD in desc:
            continue                      # never push prescription food without a matching condition
        for gap in beh.missing_categories:
            how, val = MISSING_CATEGORY_MATCH.get(gap, (None, None))
            if (how == "category" and it.get("category") == val) or (how == "keyword" and val in desc):
                score += 1.5
                reasons.append(f"{gap.lower()} is a category they don't buy yet")
                break
        if (beh.premium_food_share or 0) >= 0.5 and _num(it.get("premium"), int) == 1:
            score += 1
            reasons.append("matches their premium food buying")
        if (beh.natural_food_share or 0) >= 0.5 and _num(it.get("natural"), int) == 1:
            score += 1
            reasons.append("matches their natural food preference")
        if beh.top_brand and it.get("brand") == beh.top_brand:
            score += 1
            reasons.append(f"from their favourite brand {beh.top_brand}")
        score += min(1.0, math.log1p(_num(it.get("popularity")) or 0) / 5)
        scored.append((score, it, reasons))

    out, seen = [], set()
    for score, it, reasons in sorted(scored, key=lambda x: (-x[0], str(x[1].get("product_id")))):
        if it.get("category") in seen:
            continue
        seen.add(it.get("category"))
        why = "; ".join(reasons[:2]) or "popular with similar pets"
        out.append(Recommendation(type="product", name=(it.get("item_desc") or "").title(), reason=why[0].upper() + why[1:],
                                  confidence=round(min(0.95, 0.3 + 0.1 * score), 2),
                                  product_id=_num(it.get("product_id"), int), category=it.get("category")))
        if len(out) == k:
            break
    return out


# ---------------- Service Recommendation Engine ----------------

def service_engine(ctx: RecommendationContext) -> list[Recommendation]:
    pet, beh, stage = ctx.pet, ctx.behavior, ctx.lifecycle.stage
    conds = [c for c in pet.medical_conditions if c in CONDITIONS]
    dog_or_cat = pet.species in ("Dog", "Cat")
    recs: list[Recommendation] = []

    def add(name, reason, conf):
        recs.append(Recommendation(type="service", name=name, reason=reason, confidence=conf))

    vet_conds = [c for c in conds if CONDITIONS[c].vet_followup]
    if vet_conds:
        add("Wellness Checkup", f"Regular check-ups help manage {vet_conds[0].lower()}", 0.85)
    elif stage == "Senior":
        add("Wellness Checkup", "Senior pets benefit from twice-yearly wellness exams", 0.8)
    elif beh.vet_ind == 0 and dog_or_cat:
        add("Wellness Checkup", "No linked vet on file", 0.55)
    diet_conds = [c for c in conds if CONDITIONS[c].diet]
    if diet_conds or stage == "Senior":
        add("Nutrition Consultation",
            f"Diet plays a key role in {diet_conds[0].lower()}" if diet_conds else "Nutrition needs change in the senior years",
            0.75 if diet_conds else 0.6)
    if pet.species == "Dog" and stage in ("Puppy", "Young Adult") and beh.training_txn_cnt == 0:
        add("Puppy Training Class" if stage == "Puppy" else "Obedience Training",
            f"No training visits yet - ideal at the {stage.lower()} stage", 0.75 if stage == "Puppy" else 0.55)
    if dog_or_cat and beh.grooming_txn_cnt >= 3:
        add("Grooming Package", f"Regular grooming customer ({beh.grooming_txn_cnt} visits) - a package saves money", 0.6)
    elif dog_or_cat and beh.grooming_txn_cnt == 0:
        add("Grooming Package", "Hasn't tried grooming yet", 0.45)
    if pet.species == "Dog" and stage in ("Young Adult", "Adult") and beh.hotel_txn_cnt == 0:
        add("Doggie Day Camp", "Active-age dog that hasn't used PetsHotel or day camp", 0.4)
    return sorted(recs, key=lambda r: -r.confidence)


# ---------------- Content Recommendation Engine ----------------

def content_engine(ctx: RecommendationContext, k: int = 3) -> list[Recommendation]:
    pet, stage, events = ctx.pet, ctx.lifecycle.stage, ctx.lifecycle.events
    recs: list[Recommendation] = []

    def add(name, reason, conf):
        if name not in {r.name for r in recs}:
            recs.append(Recommendation(type="content", name=name, reason=reason, confidence=conf))

    for c in pet.medical_conditions:
        if c in CONDITIONS and CONDITIONS[c].content:
            add(CONDITIONS[c].content, f"Relevant to {pet.name or 'the pet'}'s {c.lower()}", 0.7)
    if any(e.startswith("Approaching Senior") for e in events):
        add(f"Preparing Your {pet.species or 'Pet'} for the Senior Years", "Lifecycle change coming up", 0.65)
    for title in CONTENT_LIBRARY.get((pet.species, stage), []):
        add(title, f"Popular with owners of {stage.lower()} {(pet.species or 'pet').lower()}s", 0.5)
    if not recs and pet.species:
        add(GENERIC_CONTENT.format(species=pet.species), "General care guide for this species", 0.35)
    return recs[:k]


# ---------------- Personalization Engine ----------------

def _experience(ctx: RecommendationContext, nb: Recommendation | None) -> str | None:
    if not nb:
        return None
    name, stage = ctx.pet.name or "your pet", ctx.lifecycle.stage
    who = f"{name}, your {stage.lower()} {(ctx.pet.breed or ctx.pet.species or 'pet')}" if stage else name
    verb = {"product": "we picked", "service": "we recommend booking", "content": "you may like reading"}[nb.type]
    return f"For {who}, {verb} {nb.name}. {nb.reason}."


def personalize(ctx, products, services, content) -> tuple[Recommendation | None, str | None]:
    """Rule-based next best recommendation: the highest-confidence candidate across the three engines."""
    candidates = products + services + content
    nb = max(candidates, key=lambda r: r.confidence) if candidates else None
    return nb, _experience(ctx, nb)


def personalize_llm(llm, ctx, products, services, content) -> tuple[Recommendation, str]:
    """LLM picks the next best recommendation; guardrail: it must be one of the candidates.
    No pet / customer names are sent - the model writes {pet} and the name is filled in here."""
    payload = {
        "pet": {"species": ctx.pet.species, "breed": ctx.pet.breed, "size": ctx.pet.breed_size,
                "weight": ctx.pet.weight, "medical_conditions": ctx.pet.medical_conditions},
        "lifecycle": ctx.lifecycle.model_dump(),
        "behavior": ctx.behavior.model_dump(),
        "candidates": [r.model_dump(include={"type", "name", "reason", "confidence"})
                       for r in products + services + content],
    }
    out: PersonalizedChoice = llm.chat(PROMPTS["personalize"], json.dumps(payload, default=str), PersonalizedChoice)
    match = next((r for r in products + services + content
                  if r.type == out.next_best_type and r.name.lower() == out.next_best_name.strip().lower()), None)
    if match is None:
        raise ValueError(f"LLM chose a non-candidate: {out.next_best_type}/{out.next_best_name!r}")
    name = ctx.pet.name or "your pet"
    nb = match.model_copy(update={"reason": out.reason.replace("{pet}", name), "confidence": out.confidence})
    return nb, out.experience.replace("{pet}", name)


# ---------------- one pet end-to-end ----------------

def recommend(pet: dict, behavior: dict | None, items: list[dict], llm=None, as_of: date | None = None,
              products_per_pet: int = 3) -> ActivationPlan:
    """Context -> three engines -> personalization. LLM is optional; any LLM issue falls back to rules."""
    ctx = build_context(pet, behavior, as_of)
    products = product_engine(ctx, items, products_per_pet)
    services, content = service_engine(ctx), content_engine(ctx)
    nb, experience = personalize(ctx, products, services, content)
    source = "rules"
    if llm is not None and getattr(llm, "enabled", False) and nb is not None:
        try:
            nb, experience = personalize_llm(llm, ctx, products, services, content)
            source = "llm"
        except utils.LLMBlocked as err:
            log.info("Personalization blocked by guardrail for pet %s: %s", ctx.pet.pet_id, err)
        except Exception as err:  # noqa: BLE001 - keep the rule-based plan
            log.warning("Personalization LLM failed for pet %s: %s", ctx.pet.pet_id, err)
    return ActivationPlan(pet_id=ctx.pet.pet_id, customer_eid=ctx.pet.customer_eid, lifecycle=ctx.lifecycle,
                          products=products, services=services, content=content, next_best=nb,
                          experience=experience, source=source)
