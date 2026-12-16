"""Pet Profile Enrichment - Databricks App (Streamlit).

Scenario: a customer-care / CRM user picks a customer by email (demo stand-in for a
login), sees the customer's details and every linked pet with its profile completion,
chooses a pet, uploads a photo, and the vision model proposes the missing attributes
(species, breed, size, approximate age). The app shows the completion score
before -> after and the next question to ask; the proposal and the photo can be saved
for the batch pipeline (profiling_lab.profile_enrichment_proposals + image volume).

UI only - the logic is profiling/agent.py, data access is profiling/utils.py.
"""
import json
import os

import streamlit as st

from profiling import utils
from profiling.agent import enrich_from_image, next_question_for
from profiling.models import ATTRIBUTES, PetProfile
from transaction.agent import insight_for

st.set_page_config(page_title="Pet Profile Enrichment", layout="wide")

SETTINGS = utils.load_settings()
# app resource `sql-warehouse` wins; settings.yaml app.warehouse_id is the fallback
WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID") or (SETTINGS.get("app") or {}).get("warehouse_id")
SOURCE, TARGET = utils.source_fqn(SETTINGS), utils.target_fqn(SETTINGS)
ACCEPT = SETTINGS["profiling"]["vision_accept_confidence"]
VOLUME = SETTINGS["profiling"]["image_volume"]


@st.cache_resource
def get_llm():
    return utils.LLMClient(SETTINGS)


@st.cache_data(ttl=600, show_spinner=False)
def load_customer_emails() -> list[str]:
    """Emails of CRM customers that have at least one linked pet (dropdown options)."""
    rows = utils.sql_query(WAREHOUSE_ID, f"""
        SELECT a.Email
        FROM {SOURCE}.apps_crm_customer a
        WHERE a.Email IS NOT NULL
          AND EXISTS (SELECT 1 FROM {SOURCE}.customer_pet_master c WHERE c.CUSTOMER_EID = a.EID)
        ORDER BY a.Email""")
    return [r["Email"] for r in rows]


def load_customer(email: str) -> dict | None:
    rows = utils.sql_query(WAREHOUSE_ID, f"""
        SELECT a.EID, a.LoyaltyNbr, a.PersonId, a.FirstName, a.LastName, a.Email, a.Gender,
               CAST(a.BirthDate AS STRING) AS BirthDate, a.ProfileCompletedFlag, a.OnlineProfileFlag,
               a.MobileAppUserFlag
        FROM {SOURCE}.apps_crm_customer a
        WHERE lower(a.Email) = lower(:email)
        LIMIT 1""", {"email": email})
    return rows[0] if rows else None


def load_customer_pets(eid: int) -> list[dict]:
    """Every pet linked to the customer, with its batch completion score (if scored)."""
    return utils.sql_query(WAREHOUSE_ID, f"""
        SELECT m.PET_ID AS pet_id, m.PET_NM AS pet_name, c.species, c.breed,
               c.completion_score, array_join(c.missing_attributes, ', ') AS missing_attributes,
               c.next_question,
               CASE WHEN coalesce(m.PET_DECEASED_IND, 0) = 1 THEN 'Deceased'
                    WHEN c.pet_id IS NULL THEN 'Not scored' ELSE 'Active' END AS status
        FROM {SOURCE}.customer_pet_master m
        LEFT JOIN {TARGET}.pet_profile_completeness c ON c.pet_id = m.PET_ID
        WHERE m.CUSTOMER_EID = CAST(:eid AS BIGINT)
        ORDER BY c.completion_score ASC NULLS LAST, m.PET_ID""", {"eid": eid})


def load_behavior(eid: int) -> dict | None:
    """The customer's row from the transaction agent's batch output."""
    rows = utils.sql_query(WAREHOUSE_ID, f"""
        SELECT * EXCEPT (_generated_ts) FROM {TARGET}.customer_behavior
        WHERE customer_eid = CAST(:eid AS BIGINT) LIMIT 1""", {"eid": eid})
    return rows[0] if rows else None


def load_alerts(eid: int) -> list[dict]:
    return utils.sql_query(WAREHOUSE_ID, f"""
        SELECT alert_type, severity, title, detail, recommended_action, likelihood
        FROM {TARGET}.customer_alerts
        WHERE customer_eid = CAST(:eid AS BIGINT)
        ORDER BY CASE severity WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, alert_type""", {"eid": eid})


def as_list(v) -> list:
    return json.loads(v) if isinstance(v, str) else (v or [])


def behavior_tab(b: dict | None) -> None:
    """Behavior tab - transaction-pattern agent output: persona, metrics, opportunity, live insight."""
    if not b:
        st.info(f"No transactions for this customer in {TARGET}.customer_behavior.")
        return
    # st.metric truncates long values, so free-text labels (persona can be LLM-written) go in markdown
    st.markdown(f"Persona: **{b['persona']}**")
    m2, m3, m4, m5 = st.columns(4)
    m2.metric("Purchases", b["txn_cnt"])
    m3.metric("Lifetime spend", f"${float(b['net_sales_amt']):,.2f}")
    m4.metric("Days since last purchase", b["days_since_last_txn"])
    m5.metric("Preferred channel", b["preferred_channel"] or "-")
    st.caption(f"Preference: {b['preference']} | Behaviour: {b['behavior']} | Top brand: {b['top_brand'] or '-'} | "
               f"Grooming {b['grooming_txn_cnt']} / PetsHotel {b['hotel_txn_cnt']} / Training {b['training_txn_cnt']} "
               f"visits | Vet linked: {'Yes' if b['vet_ind'] == '1' else 'No'}")
    tags = as_list(b["preference_tags"])
    if tags:
        st.markdown("Preference tags: " + "  ".join(f"`{t}`" for t in tags))
    if b["cross_sell_opportunity"]:
        st.markdown(f"Cross-sell opportunity: **{b['cross_sell_opportunity']}** "
                    f"(likelihood {float(b['likelihood']):.0%}, rule-based)")
    st.info(f"Insight ({b['insight_source']}): {b['insight']}")

    if st.button("Generate live insight"):
        llm = get_llm()
        if not llm.enabled:
            st.error("LLM endpoint unavailable.")
        else:
            with st.spinner("Asking the insight generator..."):
                try:
                    out = insight_for(llm, b)
                    st.success(f"**{out.persona}** - {out.behavior or ''}  \n{out.insight}  \n"
                               f"Cross-sell: {out.cross_sell_opportunity or 'none'} "
                               f"(likelihood {out.likelihood:.0%})")
                except utils.LLMBlocked as e:
                    st.error(f"Blocked by an AI Gateway guardrail: {e}")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Insight generation failed: {e}")


def alerts_tab(alerts: list[dict]) -> None:
    """Transaction Alerts tab - the customer's open alerts, most severe first."""
    if not alerts:
        st.success("No open alerts for this customer.")
        return
    s1, s2, s3 = st.columns(3)
    for col, sev in ((s1, "high"), (s2, "medium"), (s3, "low")):
        col.metric(f"{sev.capitalize()} severity", sum(a["severity"] == sev for a in alerts))
    show = {"high": st.error, "medium": st.warning, "low": st.info}
    for a in alerts:
        lk = f" - likelihood {float(a['likelihood']):.0%}" if a["likelihood"] else ""
        show.get(a["severity"], st.info)(
            f"**{a['title']}** ({a['severity']}{lk})  \n{a['detail']}  \nAction: {a['recommended_action']}")


def load_pet(pet_id: int) -> dict | None:
    """The pet's row from the batch completeness table (+ colour from bronze)."""
    rows = utils.sql_query(WAREHOUSE_ID, f"""
        SELECT c.pet_id, c.pet_name, c.species, c.breed, c.breed_size, CAST(c.birth_dt AS STRING) AS birth_dt,
               c.gender, c.weight, c.spayed_neutered, m.PET_COLOR_DESC AS color, c.photo_url,
               c.completion_score, c.next_question
        FROM {TARGET}.pet_profile_completeness c
        LEFT JOIN {SOURCE}.customer_pet_master m ON m.PET_ID = c.pet_id
        WHERE c.pet_id = CAST(:pet_id AS BIGINT)
        LIMIT 1""", {"pet_id": pet_id})
    return rows[0] if rows else None


def to_profile(row: dict) -> PetProfile:
    return PetProfile(
        name=row["pet_name"], species=row["species"], breed=row["breed"], birth_date=row["birth_dt"],
        gender=row["gender"], weight=float(row["weight"]) if row["weight"] else None,
        spayed_neutered=None if row["spayed_neutered"] is None else row["spayed_neutered"] == "1",
        color=row["color"], size=row["breed_size"], photo=row["photo_url"] is not None)


def attribute_table(profile: PetProfile, filled: dict | None = None) -> list[dict]:
    filled = filled or {}
    missing = profile.missing
    return [{"attribute": a.name, "weight": a.weight,
             "value": "" if getattr(profile, a.name) is None else str(getattr(profile, a.name)),
             "status": ("Filled from photo" if a.name in filled and a.name != "photo"
                        else "Missing" if a.name in missing else "Known")}
            for a in ATTRIBUTES]


def save_proposal(pet_id: int, image: bytes, filename: str, result: dict) -> str:
    """Store the photo as <pet_id>.<ext> in the image volume and append the proposal row."""
    path = f"{VOLUME}/{pet_id}.{filename.rsplit('.', 1)[-1].lower()}"
    utils.upload_to_volume(path, image)
    r = result["reading"]
    utils.sql_query(WAREHOUSE_ID, f"""
        INSERT INTO {TARGET}.profile_enrichment_proposals
          (pet_id, photo_url, vision_species, vision_breed, vision_size, vision_age_range,
           vision_confidence, accepted, _generated_ts)
        VALUES (CAST(:pet_id AS BIGINT), :photo_url, :species, :breed, :size, :age_range,
                CAST(:confidence AS DOUBLE), CAST(:accepted AS BOOLEAN), current_timestamp())""",
        {"pet_id": pet_id, "photo_url": path, "species": r.species, "breed": r.breed, "size": r.size,
         "age_range": r.age_range, "confidence": r.confidence, "accepted": str(result["accepted"]).lower()})
    return path


def profile_tab(eid: int) -> None:
    """Profile tab - linked pets, completion, photo upload and enrichment."""
    pets = load_customer_pets(eid)
    st.markdown(f"**Linked pets ({len(pets)})**")
    st.dataframe(
        [{"pet id": p["pet_id"], "name": p["pet_name"], "species": p["species"], "breed": p["breed"],
          "completion %": int(p["completion_score"]) if p["completion_score"] else None,
          "missing": p["missing_attributes"], "status": p["status"]} for p in pets],
        hide_index=True, use_container_width=True,
        column_config={"completion %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})

    scored = {int(p["pet_id"]): p for p in pets if p["status"] == "Active"}
    if not scored:
        st.info("This customer has no active, scored pets to enrich.")
        return
    pet_id = st.selectbox(
        "Pet to enrich", list(scored),
        format_func=lambda i: f"{i} - {scored[i]['pet_name'] or 'Unnamed'} ({scored[i]['completion_score']}%)")

    if st.session_state.get("pet_id") != pet_id:  # new pet selected -> reload and clear the old result
        st.session_state.pet_id = pet_id
        st.session_state.pet = load_pet(pet_id)
        st.session_state.pop("result", None)

    row = st.session_state.get("pet")
    if not row:
        st.warning(f"Pet {pet_id} not found in {TARGET}.pet_profile_completeness.")
        return

    st.divider()

    profile = to_profile(row)
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader(f"{profile.name or 'Unnamed pet'} (pet {row['pet_id']})")
        st.metric("Profile completion", f"{profile.completion}%")
        st.progress(profile.completion / 100)
        st.dataframe(attribute_table(profile), hide_index=True, use_container_width=True)
        st.info(f"Next best question: {row['next_question'] or next_question_for(profile)[1] or 'Profile complete'}")

    with right:
        st.subheader("Upload a photo")
        upload = st.file_uploader("Pet photo", type=["jpg", "jpeg", "png", "webp"])
        if upload:
            st.image(upload, width=320)
            if st.button("Analyse photo", type="primary"):
                llm = get_llm()
                if not llm.enabled:
                    st.error("LLM endpoint unavailable - check the serving endpoint resource.")
                else:
                    with st.spinner("Analysing photo..."):
                        try:
                            data_url = utils.bytes_to_data_url(upload.getvalue(), utils.mime_type(upload.name))
                            st.session_state.result = enrich_from_image(llm, profile, data_url, ACCEPT)
                        except utils.LLMBlocked as e:
                            st.error(f"The photo was blocked by an AI Gateway guardrail: {e}")
                        except Exception as e:  # noqa: BLE001 - show the reason instead of a stack trace
                            st.error(f"Vision analysis failed: {e}")

    result = st.session_state.get("result")
    if not result:
        return
    st.divider()
    st.subheader("Enrichment result")
    r = result["reading"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Completion before", f"{result['before']}%")
    c2.metric("Completion after", f"{result['after']}%", delta=f"{result['after'] - result['before']} pts")
    c3.metric("Vision confidence", f"{r.confidence:.2f}")

    if r.species and profile.species and r.species.strip().lower() != profile.species.strip().lower():
        st.warning(f"The photo looks like a {r.species}, but the profile says {profile.species} - "
                   "check that the photo belongs to this pet. Known values are never overwritten.")
    if result["accepted"]:
        st.success(f"Accepted (confidence >= {ACCEPT}): missing attributes were filled from the photo.")
    else:
        st.warning(f"Below the {ACCEPT} confidence threshold: only the photo itself counts, "
                   "no attributes were filled.")

    st.markdown("**What the model sees**")
    st.dataframe([{"species": r.species, "breed": r.breed, "size": r.size,
                   "age range": r.age_range, "confidence": r.confidence}], hide_index=True)
    st.markdown("**Profile after enrichment**")
    st.dataframe(attribute_table(result["profile"], result["applied"]), hide_index=True,
                 use_container_width=True)
    st.info(f"Next best question: {result['next_question'] or 'Profile complete'}")

    if upload and st.button("Save proposal and photo"):
        try:
            path = save_proposal(int(row["pet_id"]), upload.getvalue(), upload.name, result)
            st.success(f"Saved: photo at {path}, proposal row in {TARGET}.profile_enrichment_proposals.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Save failed: {e}")


# ---------------- page ----------------

st.title("Pet Profile Enrichment")
st.caption("Select a customer, pick one of their pets, upload a photo, and let the vision model "
           "fill the gaps in its profile.")

if not WAREHOUSE_ID:
    st.error("No SQL warehouse configured - add the `sql-warehouse` app resource or set app.warehouse_id "
             "in settings.yaml.")
    st.stop()

# --- 1. customer (demo login: pick an email) ---
emails = load_customer_emails()
email = st.selectbox("Customer email", emails, index=None, placeholder="Select a customer email...")
if not email:
    st.stop()

customer = load_customer(email)
if not customer:
    st.warning(f"No CRM customer found for {email}.")
    st.stop()

st.subheader(f"{customer['FirstName'] or ''} {customer['LastName'] or ''}".strip() or email)
d1, d2, d3, d4 = st.columns(4)
d1.metric("Customer EID", customer["EID"])
d2.metric("Loyalty number", customer["LoyaltyNbr"] or "-")
d3.metric("Person ID", customer["PersonId"] or "-")
d4.metric("Treats profile complete", "Yes" if customer["ProfileCompletedFlag"] == "true" else "No")
st.caption(f"Gender: {customer['Gender'] or '-'} | Birth date: {customer['BirthDate'] or '-'} | "
           f"Online profile: {customer['OnlineProfileFlag'] or '-'} | App user: {customer['MobileAppUserFlag'] or '-'}")

# --- 2. one tab per agent output (profile tab returns early instead of st.stop(),
#        so an empty pet list never hides the Behavior / Alerts tabs) ---
eid = int(customer["EID"])
alerts = load_alerts(eid)
tab_profile, tab_behavior, tab_alerts = st.tabs(
    ["Profile", "Behavior", f"Transaction Alerts ({len(alerts)})"])
with tab_profile:
    profile_tab(eid)
with tab_behavior:
    behavior_tab(load_behavior(eid))
with tab_alerts:
    alerts_tab(alerts)
