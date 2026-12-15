"""Pet Profile Enrichment - Databricks App (Streamlit).

Scenario: a customer-care / CRM user enters a pet id, sees how complete that pet's
profile is and what is missing, uploads a photo of the pet, and the vision model
proposes the missing attributes (species, breed, size, approximate age). The app shows
the completion score before -> after and the next question to ask; the proposal and
the photo can be saved for the batch pipeline.

UI only - the logic is profiling/agent.py, data access is profiling/utils.py.
"""
import os

import streamlit as st

from profiling import utils
from profiling.agent import enrich_from_image, next_question_for
from profiling.models import ATTRIBUTES, PetProfile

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


# ---------------- page ----------------

st.title("Pet Profile Enrichment")
st.caption("Look up a pet, upload a photo, and let the vision model fill the gaps in its profile.")

if not WAREHOUSE_ID:
    st.error("No SQL warehouse configured - add the `sql-warehouse` app resource or set app.warehouse_id "
             "in settings.yaml.")
    st.stop()

with st.form("lookup"):
    pet_id = st.number_input("Pet ID", min_value=1, step=1, value=261)
    if st.form_submit_button("Look up pet"):
        with st.spinner("Loading profile..."):
            st.session_state.pet = load_pet(int(pet_id))
        st.session_state.pop("result", None)
        if st.session_state.pet is None:
            st.warning(f"Pet {int(pet_id)} not found in {TARGET}.pet_profile_completeness.")

row = st.session_state.get("pet")
if not row:
    st.stop()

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
if result:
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
