"""Lifecycle-intelligence agent - "which life stage is this pet in today, and has it changed?"

Observe data -> determine current stage -> has the stage changed? -> record a lifecycle event.
One function per design component (pure Python, so app.py runs it in real time):

* signals_sql(src, tgt, where)            -> one row of raw lifecycle indicators per pet (Spark or SQL warehouse)
* analyze_signals(row)                    -> Signal Analyzer: profile, ownership/adoption, purchases, services, vet
* classify(signals)                       -> Lifecycle Stage Engine: current stage + confidence + evidence
* detect_transition(pet_id, prev, result) -> Transition Detection Engine: lifecycle change event (or None)
* timeline / next_stage                   -> the pet's stage journey and its next expected transition
* evaluate(row, previous_stage)           -> one LifecycleState (used by app.py and run.py)

Rules / shapes live in models.py; run.py maintains the event store tables.
"""
from __future__ import annotations

from datetime import date, timedelta

from .models import (COMPATIBLE, NEW_PET, YOUNG_STAGE, Evidence, LifecycleEvent, LifecycleSignals, LifecycleState,
                     OwnershipSignal, ProfileSignal, PurchaseSignal, ServiceSignal, StageResult, TimelineStep,
                     VetSignal, stage_bounds)

DEFAULTS = {"new_pet_window_days": 90, "purchase_window_days": 180, "purchase_min_share": 0.5,
            "min_purchase_lines": 3, "lookback_days": 365}


def _date(v) -> date | None:
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10]) if v else None
    except ValueError:
        return None


def _int(v) -> int:
    try:
        return int(float(v)) if v not in (None, "") else 0
    except (TypeError, ValueError):
        return 0


def _add_years(d: date, years: float) -> date:
    whole = int(years)
    try:
        out = d.replace(year=d.year + whole)
    except ValueError:              # 29 Feb
        out = d.replace(year=d.year + whole, day=28)
    return out + timedelta(days=round((years - whole) * 365.25))


# ---------------- age rules ----------------

def age_years(birth_date, as_of: date | None = None) -> float | None:
    born = _date(birth_date)
    if not born:
        return None
    age = ((as_of or date.today()) - born).days / 365.25
    return round(age, 1) if age >= 0 else None


def stage_at_age(species: str | None, breed_size: str | None, age: float | None) -> str | None:
    if age is None or age < 0:
        return None
    stage = None
    for start, name in stage_bounds(species, breed_size):
        if age >= start:
            stage = name
    return stage


def next_stage(species, breed_size, birth_date, as_of: date | None = None) -> tuple[str | None, date | None]:
    """The next age-based stage and the date the pet reaches it."""
    born, age = _date(birth_date), age_years(birth_date, as_of)
    if not born or age is None:
        return None, None
    for start, name in stage_bounds(species, breed_size):
        if start > age:
            return name, _add_years(born, start)
    return None, None


def timeline(species, breed_size, birth_date, as_of: date | None = None) -> list[TimelineStep]:
    """Every stage with its start / end date, marked past / current / upcoming."""
    born, age = _date(birth_date), age_years(birth_date, as_of)
    if not born or age is None:
        return []
    bounds = stage_bounds(species, breed_size)
    steps = []
    for i, (start, name) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else None
        status = "past" if end is not None and age >= end else "current" if age >= start else "upcoming"
        steps.append(TimelineStep(stage=name, start_date=_add_years(born, start).isoformat(),
                                  end_date=_add_years(born, end).isoformat() if end is not None else None,
                                  status=status))
    return steps


# ---------------- Signal Analyzer ----------------

SIGNALS_SQL = """
WITH pets AS (
    SELECT p.pet_id, p.customer_eid, p.pet_name, p.species, p.breed, p.breed_size, CAST(p.birth_dt AS STRING) AS birth_dt,
           count(*) OVER (PARTITION BY p.customer_eid, p.species) AS same_species_pets
    FROM {tgt}.pet_profile_completeness p
    WHERE {where}),
own AS (SELECT pet_id, CAST(min(ownership_dt_tm) AS STRING) AS ownership_dt
        FROM {src}.pods_person_pet WHERE ownership_dt_tm <= current_timestamp() GROUP BY pet_id),
adopt AS (SELECT pet_id, max(CAST(adoption_flag AS INT)) AS adopted FROM {src}.pods_pet GROUP BY pet_id),
lines AS (
    SELECT s.CUSTOMER_EID AS customer_eid, s.DAY_DT, i.SPECIES_DESC AS species, i.LIFE_STAGE_DESC AS life_stage,
           i.DEPARTMENT_DESC AS dept, coalesce(i.GROOMING_PUPPY_ITEM_IND, 0) AS puppy_grooming
    FROM {src}.sales_trans_sku s JOIN {src}.item_master_vw i ON i.PRODUCT_ID = s.PRODUCT_ID
    WHERE s.CUSTOMER_EID IS NOT NULL AND s.SALES_TYPE_ID = 1 AND s.DAY_DT >= date_sub(current_date(), {days})),
buys AS (
    SELECT customer_eid, species,
           sum(CASE WHEN life_stage IN ('Puppy', 'Kitten') THEN 1 ELSE 0 END) AS young_lines,
           sum(CASE WHEN life_stage = 'Adult' THEN 1 ELSE 0 END) AS adult_lines,
           sum(CASE WHEN life_stage = 'Senior' THEN 1 ELSE 0 END) AS senior_lines
    FROM lines GROUP BY customer_eid, species),
svc AS (
    SELECT customer_eid,
           sum(CASE WHEN dept = 'Grooming' THEN 1 ELSE 0 END) AS grooming_lines,
           sum(puppy_grooming) AS puppy_grooming_lines,
           sum(CASE WHEN dept = 'Training' THEN 1 ELSE 0 END) AS training_lines,
           CAST(max(CASE WHEN dept IN ('Grooming', 'PetsHotel', 'Training') THEN DAY_DT END) AS STRING) AS last_service_dt
    FROM lines GROUP BY customer_eid),
vac AS (SELECT pet_id, count(*) AS vaccinations, sum(CAST(vaccination_active_flag AS INT)) AS active_vaccinations
        FROM {src}.pods_pet_vaccination GROUP BY pet_id),
vet AS (SELECT DISTINCT pet_id, 1 AS vet_linked FROM {src}.pods_pet_veterinarian_clinic)
SELECT pets.*, own.ownership_dt, coalesce(adopt.adopted, 0) AS adopted,
       coalesce(b.young_lines, 0) AS young_lines, coalesce(b.adult_lines, 0) AS adult_lines,
       coalesce(b.senior_lines, 0) AS senior_lines,
       coalesce(svc.grooming_lines, 0) AS grooming_lines, coalesce(svc.puppy_grooming_lines, 0) AS puppy_grooming_lines,
       coalesce(svc.training_lines, 0) AS training_lines, svc.last_service_dt,
       coalesce(vac.vaccinations, 0) AS vaccinations, coalesce(vac.active_vaccinations, 0) AS active_vaccinations,
       coalesce(vet.vet_linked, 0) AS vet_linked
FROM pets
LEFT JOIN own ON own.pet_id = pets.pet_id
LEFT JOIN adopt ON adopt.pet_id = pets.pet_id
LEFT JOIN buys b ON b.customer_eid = pets.customer_eid AND b.species = pets.species
LEFT JOIN svc ON svc.customer_eid = pets.customer_eid
LEFT JOIN vac ON vac.pet_id = pets.pet_id
LEFT JOIN vet ON vet.pet_id = pets.pet_id"""


def signals_sql(src: str, tgt: str, where: str = "TRUE", purchase_window_days: int = 180) -> str:
    """`where` is a fixed predicate on alias p (e.g. 'p.customer_eid = CAST(:eid AS BIGINT)'), never user text."""
    return SIGNALS_SQL.format(src=src, tgt=tgt, where=where, days=int(purchase_window_days))


def analyze_signals(row: dict, as_of: date | None = None, cfg: dict | None = None) -> LifecycleSignals:
    """Turn one signals_sql row into typed lifecycle indicators."""
    cfg = {**DEFAULTS, **(cfg or {})}
    as_of = as_of or date.today()
    species, size = row.get("species"), row.get("breed_size")
    age = age_years(row.get("birth_dt"), as_of)
    owned = _date(row.get("ownership_dt"))

    young, adult, senior = _int(row.get("young_lines")), _int(row.get("adult_lines")), _int(row.get("senior_lines"))
    total, top = young + adult + senior, max(young, adult, senior)
    stage, share = None, None
    if total >= cfg["min_purchase_lines"] and top / total >= cfg["purchase_min_share"]:
        share = round(top / total, 2)
        stage = (YOUNG_STAGE.get((species or "").lower(), "Puppy") if top == young
                 else "Adult" if top == adult else "Senior")
    return LifecycleSignals(
        profile=ProfileSignal(species=species, breed=row.get("breed"), breed_size=size,
                              birth_date=str(row["birth_dt"])[:10] if row.get("birth_dt") else None,
                              age_years=age, age_stage=stage_at_age(species, size, age)),
        ownership=OwnershipSignal(ownership_date=owned.isoformat() if owned else None,
                                  days_owned=(as_of - owned).days if owned else None,
                                  adopted=_int(row.get("adopted")) == 1),
        purchases=PurchaseSignal(young_lines=young, adult_lines=adult, senior_lines=senior, purchase_stage=stage,
                                 purchase_share=share, shared_with_pets=max(1, _int(row.get("same_species_pets")))),
        services=ServiceSignal(grooming_lines=_int(row.get("grooming_lines")),
                               puppy_grooming_lines=_int(row.get("puppy_grooming_lines")),
                               training_lines=_int(row.get("training_lines")),
                               last_service_date=row.get("last_service_dt")),
        vet=VetSignal(vet_linked=_int(row.get("vet_linked")) == 1, vaccinations=_int(row.get("vaccinations")),
                      active_vaccinations=_int(row.get("active_vaccinations"))))


# ---------------- Lifecycle Stage Engine ----------------

def classify(signals: LifecycleSignals, cfg: dict | None = None) -> StageResult:
    """Age (profile) decides the stage; purchases / services raise or lower confidence;
    a recent ownership date overrides it with New Pet."""
    cfg = {**DEFAULTS, **(cfg or {})}
    p, buy, svc, own = signals.profile, signals.purchases, signals.services, signals.ownership
    ev: list[Evidence] = []
    sp = (p.species or "").lower()

    if p.age_stage:
        conf = 0.9 if sp == "cat" or (sp == "dog" and p.breed_size) else 0.8 if sp == "dog" else 0.6
        ev.append(Evidence(source="profile", detail=f"Age {p.age_years:.1f} years -> {p.age_stage}", effect=conf))
        if sp == "dog" and not p.breed_size:
            ev.append(Evidence(source="profile", detail="Breed size unknown - senior age assumed 7", effect=0))
        stage = p.age_stage
        if buy.purchase_stage:
            w = 1 / buy.shared_with_pets
            shared = f" (shared by {buy.shared_with_pets} {p.species.lower()}s)" if buy.shared_with_pets > 1 else ""
            if p.age_stage in COMPATIBLE.get(buy.purchase_stage, set()):
                conf += 0.05 * w
                ev.append(Evidence(source="purchases", effect=round(0.05 * w, 3),
                                   detail=f"Buys mostly {buy.purchase_stage} items ({buy.purchase_share:.0%}){shared} - agrees"))
            else:
                conf -= 0.15 * w
                ev.append(Evidence(source="purchases", effect=round(-0.15 * w, 3),
                                   detail=f"Buys mostly {buy.purchase_stage} items ({buy.purchase_share:.0%}){shared} - "
                                          f"conflicts with {p.age_stage}"))
        elif buy.total:
            ev.append(Evidence(source="purchases", detail=f"Mixed life-stage purchases ({buy.total} lines) - no signal"))
        if p.age_stage in ("Puppy", "Kitten") and svc.puppy_grooming_lines:
            conf += 0.03
            ev.append(Evidence(source="services", detail="Puppy grooming bought", effect=0.03))
        if p.age_stage in ("Puppy", "Young Adult") and svc.training_lines and sp == "dog":
            conf += 0.02
            ev.append(Evidence(source="services", detail="Training classes bought - typical for young dogs", effect=0.02))
    elif buy.purchase_stage:
        stage, conf = buy.purchase_stage, 0.55
        ev.append(Evidence(source="purchases", effect=0.55,
                           detail=f"No birth date - stage taken from purchases ({buy.purchase_share:.0%} {buy.purchase_stage})"))
    else:
        return StageResult(evidence=[Evidence(source="profile", detail="No birth date and no life-stage purchases")])

    v = signals.vet
    if v.vaccinations or v.vet_linked:
        ev.append(Evidence(source="vet", detail=f"{v.vaccinations} vaccination records ({v.active_vaccinations} active)"
                                                + (", linked vet" if v.vet_linked else "")))
    if own.adopted:
        ev.append(Evidence(source="ownership", detail="Adopted pet"))
    if not signals.browsing_available:
        ev.append(Evidence(source="browsing", detail="No browsing data source connected yet"))

    current = stage
    if own.days_owned is not None and 0 <= own.days_owned <= cfg["new_pet_window_days"]:
        current = NEW_PET
        conf = max(conf, 0.85)      # the ownership date is a recorded fact
        ev.insert(0, Evidence(source="ownership", effect=0,
                              detail=f"Joined the household {own.days_owned} days ago -> New Pet"))
    return StageResult(current_stage=current, age_stage=stage, confidence=round(min(max(conf, 0.05), 0.98), 2),
                       evidence=ev)


# ---------------- Transition Detection Engine ----------------

def detect_transition(pet_id: int, previous_stage: str | None, result: StageResult,
                      as_of: date | None = None) -> LifecycleEvent | None:
    """A lifecycle change event when the stage is new or different from the last recorded one."""
    if not result.current_stage:
        return None
    day = (as_of or date.today()).isoformat()
    if previous_stage is None:
        return LifecycleEvent(pet_id=pet_id, event_type="INITIAL", current_stage=result.current_stage,
                              confidence=result.confidence, event_date=day, reason="First lifecycle classification")
    if previous_stage == result.current_stage:
        return None
    kind = "NEW_PET" if result.current_stage == NEW_PET else "STAGE_CHANGE"
    return LifecycleEvent(pet_id=pet_id, event_type=kind, previous_stage=previous_stage,
                          current_stage=result.current_stage, confidence=result.confidence, event_date=day,
                          reason=f"{previous_stage} -> {result.current_stage}")


def inferred_previous(signals: LifecycleSignals, as_of: date, lookback_days: int) -> str | None:
    """Stage the pet was in `lookback_days` ago (used when the event store has no history yet)."""
    then = as_of - timedelta(days=lookback_days)
    owned = _date(signals.ownership.ownership_date)
    if owned and owned > then:
        return None                 # not in the household yet
    p = signals.profile
    return stage_at_age(p.species, p.breed_size, age_years(p.birth_date, then))


# ---------------- one pet end-to-end ----------------

def evaluate(row: dict, previous_stage: str | None = None, as_of: date | None = None,
             cfg: dict | None = None) -> LifecycleState:
    """Observe -> determine stage -> has it changed? -> event. `previous_stage` comes from the
    event store; without it the stage `lookback_days` ago is inferred from age."""
    cfg = {**DEFAULTS, **(cfg or {})}
    as_of = as_of or date.today()
    sig = analyze_signals(row, as_of, cfg)
    res = classify(sig, cfg)
    source = "event_store" if previous_stage else "none"
    if not previous_stage:
        previous_stage = inferred_previous(sig, as_of, cfg["lookback_days"])
        source = "inferred" if previous_stage else "none"
    p = sig.profile
    nxt, nxt_date = next_stage(p.species, p.breed_size, p.birth_date, as_of)
    if res.current_stage == NEW_PET and sig.ownership.ownership_date:   # New Pet ends after the window
        nxt = res.age_stage
        nxt_date = _date(sig.ownership.ownership_date) + timedelta(days=cfg["new_pet_window_days"])
    return LifecycleState(
        pet_id=int(row["pet_id"]), customer_eid=_int(row.get("customer_eid")) or None, pet_name=row.get("pet_name"),
        current_stage=res.current_stage, age_stage=res.age_stage, confidence=res.confidence,
        previous_stage=previous_stage, previous_source=source,
        event=detect_transition(int(row["pet_id"]), previous_stage, res, as_of),
        next_stage=nxt, next_stage_date=nxt_date.isoformat() if nxt_date else None,
        days_to_next_stage=(nxt_date - as_of).days if nxt_date else None,
        signals=sig, evidence=res.evidence, timeline=timeline(p.species, p.breed_size, p.birth_date, as_of))


def evaluate_with_store(row: dict, stored: dict | None, as_of: date | None = None,
                        cfg: dict | None = None) -> LifecycleState:
    """evaluate() against the pet's lifecycle_current row (or None). When the stage is unchanged
    the state keeps the stage it last changed from, so 'previous' stays meaningful."""
    s = evaluate(row, stored["current_stage"] if stored else None, as_of, cfg)
    if stored and s.event is None:
        s.previous_stage, s.previous_source = stored.get("previous_stage"), stored.get("previous_source") or "event_store"
    return s
