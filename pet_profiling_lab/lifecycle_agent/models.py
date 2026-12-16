"""Pydantic models + rules for the lifecycle-intelligence agent: stage thresholds, the signals
it reads, the stage decision, lifecycle change events and the per-pet state. Every lifecycle
rule lives here (activation_agent reuses them) - agent code never re-declares them."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

# ---------------- stage rules ----------------

SENIOR_AGE_DOG = {"LG": 6, "MD": 7, "SM": 8}   # breed_size code -> senior from this age (years)
SENIOR_AGE_DOG_DEFAULT = 7
SENIOR_AGE_CAT = 11
YOUNG_STAGE = {"dog": "Puppy", "cat": "Kitten"}
NEW_PET = "New Pet"
STAGES = (NEW_PET, "Puppy", "Kitten", "Young Adult", "Adult", "Senior")


def stage_bounds(species: str | None, breed_size: str | None) -> list[tuple[float, str]]:
    """[(start_age_years, stage), ...] in order. Dogs: senior age depends on breed size."""
    sp = (species or "").strip().lower()
    if sp == "dog":
        return [(0, "Puppy"), (1, "Young Adult"), (2, "Adult"),
                (SENIOR_AGE_DOG.get((breed_size or "").upper(), SENIOR_AGE_DOG_DEFAULT), "Senior")]
    if sp == "cat":
        return [(0, "Kitten"), (1, "Young Adult"), (3, "Adult"), (SENIOR_AGE_CAT, "Senior")]
    return [(0, "Young Adult"), (1, "Adult")]


# item_master_vw.LIFE_STAGE_DESC -> pet stage it implies
PURCHASE_STAGE = {"Puppy": "Puppy", "Kitten": "Kitten", "Adult": "Adult", "Senior": "Senior"}
# purchase stage is "compatible" with these pet stages (young adults still eat puppy food, seniors adult food)
COMPATIBLE = {"Puppy": {"Puppy", "Young Adult"}, "Kitten": {"Kitten", "Young Adult"},
              "Adult": {"Young Adult", "Adult", "Senior"}, "Senior": {"Senior"}}


# ---------------- Signal Analyzer output ----------------

class ProfileSignal(BaseModel):
    species: str | None = None
    breed: str | None = None
    breed_size: str | None = None
    birth_date: str | None = None
    age_years: float | None = None
    age_stage: str | None = None


class OwnershipSignal(BaseModel):
    ownership_date: str | None = None
    days_owned: int | None = None
    adopted: bool = False


class PurchaseSignal(BaseModel):
    young_lines: int = 0          # Puppy / Kitten items
    adult_lines: int = 0
    senior_lines: int = 0
    purchase_stage: str | None = None   # dominant life stage bought for this species
    purchase_share: float | None = None
    shared_with_pets: int = 1           # pets of the same species in the household (dilutes the signal)

    @property
    def total(self) -> int:
        return self.young_lines + self.adult_lines + self.senior_lines


class ServiceSignal(BaseModel):
    grooming_lines: int = 0
    puppy_grooming_lines: int = 0
    training_lines: int = 0
    last_service_date: str | None = None


class VetSignal(BaseModel):
    vet_linked: bool = False
    vaccinations: int = 0
    active_vaccinations: int = 0


class LifecycleSignals(BaseModel):
    profile: ProfileSignal = Field(default_factory=ProfileSignal)
    ownership: OwnershipSignal = Field(default_factory=OwnershipSignal)
    purchases: PurchaseSignal = Field(default_factory=PurchaseSignal)
    services: ServiceSignal = Field(default_factory=ServiceSignal)
    vet: VetSignal = Field(default_factory=VetSignal)
    browsing_available: bool = False    # no browsing source in bronze yet


# ---------------- Lifecycle Stage Engine / Transition Detection output ----------------

class Evidence(BaseModel):
    source: Literal["profile", "ownership", "purchases", "services", "vet", "browsing"]
    detail: str
    effect: float = 0               # contribution to confidence (+ supports, - conflicts)


class StageResult(BaseModel):
    current_stage: str | None = None
    age_stage: str | None = None    # stage implied by age alone (kept when New Pet overrides it)
    confidence: float = 0
    evidence: list[Evidence] = Field(default_factory=list)


EventType = Literal["INITIAL", "STAGE_CHANGE", "NEW_PET"]


class LifecycleEvent(BaseModel):
    """One row in the lifecycle event store."""
    pet_id: int
    event_type: EventType
    previous_stage: str | None = None
    current_stage: str
    confidence: float
    event_date: str
    reason: str


class TimelineStep(BaseModel):
    stage: str
    start_date: str
    end_date: str | None = None
    status: Literal["past", "current", "upcoming"]


class LifecycleState(BaseModel):
    """Everything the agent knows about one pet's lifecycle."""
    pet_id: int
    customer_eid: int | None = None
    pet_name: str | None = None
    current_stage: str | None = None
    age_stage: str | None = None
    confidence: float = 0
    previous_stage: str | None = None
    previous_source: Literal["event_store", "inferred", "none"] = "none"
    event: LifecycleEvent | None = None
    next_stage: str | None = None
    next_stage_date: str | None = None
    days_to_next_stage: int | None = None
    signals: LifecycleSignals = Field(default_factory=LifecycleSignals)
    evidence: list[Evidence] = Field(default_factory=list)
    timeline: list[TimelineStep] = Field(default_factory=list)

    def summary(self) -> dict:
        """The compact record from the design doc."""
        return {"pet_id": str(self.pet_id), "previous_stage": self.previous_stage,
                "current_stage": self.current_stage, "confidence": round(self.confidence, 2)}

    def to_record(self) -> dict:
        """Flat row for lifecycle_current."""
        return {"pet_id": self.pet_id, "customer_eid": self.customer_eid, "current_stage": self.current_stage,
                "age_stage": self.age_stage, "confidence": self.confidence, "previous_stage": self.previous_stage,
                "previous_source": self.previous_source, "next_stage": self.next_stage,
                "next_stage_date": self.next_stage_date, "days_to_next_stage": self.days_to_next_stage,
                "evidence": json.dumps([e.model_dump() for e in self.evidence]),
                "signals": self.signals.model_dump_json()}


CURRENT_SCHEMA = ("pet_id long, customer_eid long, current_stage string, age_stage string, confidence double, "
                  "previous_stage string, previous_source string, next_stage string, next_stage_date string, "
                  "days_to_next_stage int, evidence string, signals string")
EVENT_SCHEMA = ("pet_id long, event_type string, previous_stage string, current_stage string, confidence double, "
                "event_date string, reason string")
