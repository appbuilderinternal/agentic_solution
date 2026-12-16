"""Pydantic models + business catalogue for the predictive-activation agent (recommendation &
personalization): lifecycle rules, condition / content catalogue, the unified recommendation
context, and the validated outputs. Edit this file (not agent.py) to change what can be recommended."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

# ---------------- lifecycle rules (Lifecycle Intelligence) ----------------

SENIOR_AGE_DOG = {"LG": 6, "MD": 7, "SM": 8}   # breed_size code -> senior from this age (years)
SENIOR_AGE_DOG_DEFAULT = 7
SENIOR_AGE_CAT = 11
STAGE_CHANGE_WINDOW_YEARS = 0.5                 # "approaching <next stage>" lifecycle change event

# pet lifecycle stage -> item_master_vw.LIFE_STAGE_DESC
ITEM_LIFE_STAGE = {"Puppy": "Puppy", "Kitten": "Kitten", "Young Adult": "Adult", "Adult": "Adult", "Senior": "Senior"}
NON_MERCH_DEPTS = ("Adoption", "Charities", "Grooming", "PetsHotel", "Training")


# ---------------- medical condition catalogue ----------------

class ConditionRule(BaseModel):
    keywords: list[str] = Field(default_factory=list)  # ITEM_DESC fragments of supportive products
    content: str | None = None                         # article for the pet parent
    vet_followup: bool = False                         # suggest a wellness check
    diet: bool = False                                 # suggest a nutrition consultation


CONDITIONS = {
    "Dental Disease": ConditionRule(keywords=["DENTAL"], content="Dental Care at Home"),
    "Hip Dysplasia": ConditionRule(keywords=["ORTHOPEDIC"], content="Joint Health Article", vet_followup=True),
    "Arthritis": ConditionRule(keywords=["ORTHOPEDIC"], content="Joint Health Article", vet_followup=True),
    "Obesity": ConditionRule(keywords=["SLOW FEEDER", "SCIENCE"], content="Weight Management Tips", diet=True),
    "Chronic Kidney Disease": ConditionRule(keywords=["VETERINARY RX"], content="Kidney Health Guide",
                                            vet_followup=True, diet=True),
    "Urinary Tract Infection": ConditionRule(keywords=["VETERINARY RX"], content="Urinary Health Basics", diet=True),
    "Diabetes Mellitus": ConditionRule(keywords=["VETERINARY RX"], content="Living with a Diabetic Pet",
                                       vet_followup=True, diet=True),
    "Food Allergy": ConditionRule(keywords=["NATURAL"], content="Food Allergy Elimination Diet Guide", diet=True),
    "Atopic Dermatitis": ConditionRule(content="Skin and Coat Care Guide"),
    "Ear Infection": ConditionRule(content="Ear Care Basics"),
    "Heart Disease": ConditionRule(content="Heart Health for Pets", vet_followup=True),
    "Hypothyroidism": ConditionRule(content="Understanding Thyroid Health", vet_followup=True),
    "Epilepsy": ConditionRule(content="Seizure Care Checklist", vet_followup=True),
    "Cancer": ConditionRule(content="Comfort Care for Pets", vet_followup=True),
    "Asthma": ConditionRule(content="Breathing Easy: Asthma Care"),
}
RX_KEYWORD = "VETERINARY RX"   # Rx items are only recommended when a condition calls for them

# customer_behavior.missing_categories -> how to find a matching item
MISSING_CATEGORY_MATCH = {"Dog Treats": ("category", "Dog Treats"), "Cat Treats": ("category", "Cat Treats"),
                          "Dog Dental Care": ("keyword", "DENTAL")}


# ---------------- content library (species, stage) ----------------

CONTENT_LIBRARY = {
    ("Dog", "Puppy"): ["Puppy Training Basics", "Puppy Nutrition Guide", "Puppy Vaccination Schedule"],
    ("Dog", "Young Adult"): ["Exercise Needs by Breed", "Dental Care for Dogs"],
    ("Dog", "Adult"): ["Weight Management Tips", "Dental Care for Dogs"],
    ("Dog", "Senior"): ["Senior Dog Nutrition Guide", "Joint Health Article", "Weight Management Tips"],
    ("Cat", "Kitten"): ["Kitten Care Essentials", "Litter Training Guide"],
    ("Cat", "Young Adult"): ["Indoor Cat Enrichment", "Hairball Prevention"],
    ("Cat", "Adult"): ["Indoor Cat Enrichment", "Hairball Prevention"],
    ("Cat", "Senior"): ["Senior Cat Health Guide", "Kidney Health for Cats"],
}
GENERIC_CONTENT = "Care Guide for {species} Owners"


# ---------------- unified context (Recommendation Context Builder output) ----------------

def as_list(v) -> list[str]:
    """Arrays arrive as lists (Spark), JSON strings (SQL warehouse) or '; '-separated text."""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x]
    s = str(v).strip()
    if s.startswith("["):
        return [str(x) for x in json.loads(s) if x]
    return [x.strip() for x in s.split(";") if x.strip()]


class Lifecycle(BaseModel):
    """Lifecycle Intelligence output."""
    stage: str | None = None          # current lifecycle stage
    age_years: float | None = None
    confidence: float = 0             # lifecycle confidence
    events: list[str] = Field(default_factory=list)  # lifecycle change events, e.g. "Approaching Senior"


class PetContext(BaseModel):
    """Progressive-profiling output for one pet."""
    pet_id: int
    customer_eid: int | None = None
    name: str | None = None
    species: str | None = None
    breed: str | None = None
    breed_size: str | None = None
    birth_date: str | None = None
    weight: float | None = None
    medical_conditions: list[str] = Field(default_factory=list)
    completion_score: int | None = None


class BehaviorContext(BaseModel):
    """Transaction-pattern output for the pet parent (no PII)."""
    persona: str | None = None
    preference_tags: list[str] = Field(default_factory=list)
    unused_services: list[str] = Field(default_factory=list)
    missing_categories: list[str] = Field(default_factory=list)
    premium_food_share: float | None = None
    natural_food_share: float | None = None
    preferred_channel: str | None = None
    top_brand: str | None = None
    grooming_txn_cnt: int = 0
    hotel_txn_cnt: int = 0
    training_txn_cnt: int = 0
    vet_ind: int = 0


class RecommendationContext(BaseModel):
    pet: PetContext
    behavior: BehaviorContext = Field(default_factory=BehaviorContext)
    lifecycle: Lifecycle = Field(default_factory=Lifecycle)


# ---------------- outputs ----------------

RecType = Literal["product", "service", "content"]


class Recommendation(BaseModel):
    type: RecType
    name: str
    reason: str
    confidence: float = Field(ge=0, le=1)
    product_id: int | None = None
    category: str | None = None


class ActivationPlan(BaseModel):
    """Everything the agent produces for one pet."""
    pet_id: int
    customer_eid: int | None = None
    lifecycle: Lifecycle
    products: list[Recommendation] = Field(default_factory=list)
    services: list[Recommendation] = Field(default_factory=list)
    content: list[Recommendation] = Field(default_factory=list)
    next_best: Recommendation | None = None
    experience: str | None = None     # personalised message for the pet parent
    source: Literal["rules", "llm"] = "rules"

    def summary(self) -> dict:
        """The compact next-best record from the design doc."""
        nb = self.next_best
        return {"pet_id": str(self.pet_id), "recommendation": nb.name if nb else None,
                "reason": nb.reason if nb else None, "confidence": round(nb.confidence, 2) if nb else None}

    def to_record(self) -> dict:
        """Flat row for the pet_recommendations table (lists as JSON strings)."""
        nb = self.next_best
        dump = lambda recs: json.dumps([r.model_dump(exclude_none=True) for r in recs])  # noqa: E731
        return {"pet_id": self.pet_id, "customer_eid": self.customer_eid, "lifecycle_stage": self.lifecycle.stage,
                "lifecycle_confidence": self.lifecycle.confidence, "lifecycle_events": json.dumps(self.lifecycle.events),
                "next_best_type": nb.type if nb else None, "next_best_name": nb.name if nb else None,
                "next_best_reason": nb.reason if nb else None, "confidence": nb.confidence if nb else None,
                "product_recs": dump(self.products), "service_recs": dump(self.services),
                "content_recs": dump(self.content), "experience": self.experience, "source": self.source}


PLAN_SCHEMA = ("pet_id long, customer_eid long, lifecycle_stage string, lifecycle_confidence double, "
               "lifecycle_events string, next_best_type string, next_best_name string, next_best_reason string, "
               "confidence double, product_recs string, service_recs string, content_recs string, "
               "experience string, source string")


# ---------------- LLM output contract (Personalization Engine) ----------------

class PersonalizedChoice(BaseModel):
    next_best_type: RecType
    next_best_name: str                    # must be one of the candidates (checked in agent.py)
    reason: str
    confidence: float = Field(ge=0, le=1)
    experience: str                        # 1-2 sentence message; "{pet}" is replaced by the pet's name
