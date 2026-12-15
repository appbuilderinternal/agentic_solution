"""Pydantic models: the attribute catalogue, the pet profile domain model,
and the validated LLM input/output contracts. Everything that defines data
shape lives here - agent code never re-declares it."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------- attribute catalogue (weights sum to 100) ----------------

class Attribute(BaseModel):
    name: str
    column: str                      # bronze column in customer_pet_master
    weight: int                      # contribution to the completion score
    ask_priority: int                # lower = ask sooner
    vision_resolvable: bool = False  # can the vision model fill it from a photo?


ATTRIBUTES = [
    Attribute(name="name", column="PET_NM", weight=10, ask_priority=99),
    Attribute(name="species", column="PET_SPECIES_DESC", weight=15, ask_priority=1),
    Attribute(name="breed", column="PET_BREED_DESC", weight=15, ask_priority=2, vision_resolvable=True),
    Attribute(name="birth_date", column="PET_BIRTH_DT", weight=15, ask_priority=3, vision_resolvable=True),
    Attribute(name="gender", column="PET_GENDER_NM", weight=10, ask_priority=4),
    Attribute(name="weight", column="PET_WEIGHT_AMT", weight=10, ask_priority=5),
    Attribute(name="spayed_neutered", column="PET_SPAYED_NEUTERED_IND", weight=10, ask_priority=6),
    Attribute(name="color", column="PET_COLOR_DESC", weight=5, ask_priority=7, vision_resolvable=True),
    Attribute(name="size", column="BREED_SIZE_CD", weight=5, ask_priority=8, vision_resolvable=True),
    Attribute(name="photo", column="HAS_PHOTO", weight=5, ask_priority=0),
]

MISSING_TOKENS = ("", "unknown", "n/a", "na", "none", "null")

FALLBACK_QUESTIONS = {
    "photo": "Would you like to upload a photo of {name}? I may be able to identify breed, approximate age and size.",
    "species": "Is {name} a dog, cat or another kind of pet?",
    "breed": "What breed is {name}?",
    "birth_date": "When was {name} born? An approximate age is fine.",
    "gender": "Is {name} male or female?",
    "weight": "Approximately how much does {name} weigh?",
    "spayed_neutered": "Is {name} spayed or neutered?",
    "color": "What colour is {name}'s coat?",
    "size": "Is {name} small, medium or large?",
}


# ---------------- domain model ----------------

class PetProfile(BaseModel):
    """One pet's profile. The conversational flow reads and updates this model."""

    name: str | None = None
    species: str | None = None
    breed: str | None = None
    birth_date: str | None = None
    gender: str | None = None
    weight: float | None = None
    spayed_neutered: bool | None = None
    color: str | None = None
    size: str | None = None
    photo: bool = False

    @staticmethod
    def _is_missing(name: str, value) -> bool:
        """Same rules as the Spark analyze(): photo needs True, weight needs > 0,
        spayed_neutered=False is a real answer, unknown tokens count as missing."""
        if name == "photo":
            return not value
        if value is None:
            return True
        if name == "weight":
            return value <= 0
        return str(value).strip().lower() in MISSING_TOKENS

    @property
    def missing(self) -> list[str]:
        return [a.name for a in ATTRIBUTES if self._is_missing(a.name, getattr(self, a.name))]

    @property
    def completion(self) -> int:
        return sum(a.weight for a in ATTRIBUTES if a.name not in self.missing)


# ---------------- LLM output contracts (validated on every call) ----------------

class NextQuestion(BaseModel):
    """PROFILE_NEXT_QUESTION output."""
    question: str
    channel: Literal["chat", "photo"] = "chat"


class ProfileUpdates(BaseModel):
    """PROFILE_CONVERSATION `updates`: only attributes the customer explicitly stated."""
    breed: str | None = None
    birth_date: str | None = None
    gender: str | None = None
    weight: float | None = None
    spayed_neutered: bool | None = None
    color: str | None = None


class ProfileTurn(BaseModel):
    """One conversational turn."""
    updates: ProfileUpdates = Field(default_factory=ProfileUpdates)
    next_question: str | None = None


class VisionReading(BaseModel):
    """VISION_ENRICHMENT output for one photo."""
    species: str | None = None
    breed: str | None = None
    size: str | None = None
    age_range: str | None = None
    confidence: float = 0
