"""Pydantic models for the transaction-pattern (behavioural insights) agent: the rule
catalogue (preference tags, cross-sell rules, alert types) and the validated LLM
output contract. Everything that defines data shape lives here."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SERVICE_DEPTS = ("Grooming", "PetsHotel", "Training")

# ---------------- metric contract (one row per customer in customer_behavior) ----------------

class CustomerBehavior(BaseModel):
    """The metrics the insight generator sees. No names / emails: PII never goes to the LLM."""
    txn_cnt: int = 0
    net_sales_amt: float = 0
    avg_basket_amt: float | None = None
    purchase_interval_days: float | None = None
    days_since_last_txn: int | None = None
    preferred_channel: str | None = None
    channel_cnt: int = 0
    autoship_ind: int = 0
    top_brand: str | None = None
    top_brand_share: float | None = None
    premium_food_share: float | None = None
    natural_food_share: float | None = None
    discount_share: float | None = None
    grooming_txn_cnt: int = 0
    hotel_txn_cnt: int = 0
    training_txn_cnt: int = 0
    vet_ind: int = 0
    species_owned: list[str] = Field(default_factory=list)
    preference_tags: list[str] = Field(default_factory=list)
    unused_services: list[str] = Field(default_factory=list)
    missing_categories: list[str] = Field(default_factory=list)


# ---------------- cross-sell rules (first match wins; likelihood is a heuristic) ----------------

class CrossSellRule(BaseModel):
    name: str                 # opportunity shown to the user
    when: str                 # Spark SQL predicate over customer_behavior columns
    base_likelihood: float


CROSS_SELL_RULES = [
    CrossSellRule(name="Wellness Plan", when="grooming_txn_cnt >= 1 AND vet_ind = 0", base_likelihood=0.60),
    CrossSellRule(name="Doggie Day Camp",
                  when="grooming_txn_cnt >= 1 AND hotel_txn_cnt = 0 AND array_contains(species_owned, 'Dog')",
                  base_likelihood=0.50),
    CrossSellRule(name="Training Classes",
                  when="training_txn_cnt = 0 AND array_contains(species_owned, 'Dog') AND txn_cnt >= 5",
                  base_likelihood=0.40),
    CrossSellRule(name="Autoship Subscription", when="autoship_ind = 0 AND food_txn_cnt >= 4", base_likelihood=0.45),
    CrossSellRule(name="Grooming Package",
                  when="grooming_txn_cnt = 0 AND (array_contains(species_owned, 'Dog') OR array_contains(species_owned, 'Cat'))",
                  base_likelihood=0.35),
]

# likelihood boosters, added to base_likelihood and capped at 0.95
LIKELIHOOD_BOOSTS = {
    "service_txn_cnt >= 3": 0.10,
    "premium_food_share >= 0.5 OR natural_food_share >= 0.5": 0.10,
    "txn_cnt >= 10": 0.05,
    "days_since_last_txn <= 30": 0.10,
}


# ---------------- alerts ----------------

AlertType = Literal["REPLENISHMENT_DUE", "LAPSE_RISK", "CROSS_SELL", "MISSING_CATEGORY", "FOOD_ELSEWHERE"]
Severity = Literal["high", "medium", "low"]


class Alert(BaseModel):
    customer_eid: int
    alert_type: AlertType
    severity: Severity
    title: str
    detail: str
    recommended_action: str
    likelihood: float | None = None


ALERT_SCHEMA = ("customer_eid long, alert_type string, severity string, title string, detail string, "
                "recommended_action string, likelihood double")


# ---------------- LLM output contract ----------------

class BehaviorInsight(BaseModel):
    """INSIGHT_GENERATOR output - mirrors 'What this agent should produce' in the design."""
    persona: str                          # e.g. Health Focused
    preference: str | None = None         # e.g. Mobile Services
    behavior: str | None = None           # e.g. High Grooming Engagement
    cross_sell_opportunity: str | None = None
    likelihood: float = Field(default=0, ge=0, le=1)
    insight: str                          # one or two sentences, grounded in the metrics
