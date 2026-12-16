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
from html import escape

import streamlit as st

from profiling import utils
from profiling.agent import enrich_from_image, next_question_for
from profiling.models import ATTRIBUTES, PetProfile
from transaction.agent import insight_for
from activation_agent.agent import build_context, items_sql, recommend
from lifecycle_agent.agent import evaluate_with_store, signals_sql

st.set_page_config(page_title="Pet Profile Enrichment", page_icon=":material/pets:", layout="wide")

# ---------------- look and feel (CSS + small HTML helpers; every data value is escaped) ----------------

CSS = """
<style>
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.6rem; max-width: 1240px;}
.hero {background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%); color: #fff;
       border-radius: 18px; padding: 22px 28px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {color: #fff; font-size: 1.85rem; margin: 0; padding: 0;}
.hero p {color: rgba(255,255,255,.88); margin: 6px 0 0; font-size: .95rem;}
.card {background: #fff; border: 1px solid #e6e8f0; border-radius: 14px; padding: 18px 20px;
       box-shadow: 0 2px 8px rgba(16,24,40,.04); margin-bottom: 14px;}
.cust {display: flex; align-items: center; gap: 18px;}
.avatar {width: 64px; height: 64px; border-radius: 50%; background: linear-gradient(135deg, #6366f1, #ec4899);
         color: #fff; font-weight: 700; font-size: 1.4rem; display: flex; align-items: center; justify-content: center;
         flex-shrink: 0;}
.cust .name {font-size: 1.35rem; font-weight: 700; color: #111827;}
.cust .email {color: #6b7280; font-size: .9rem;}
.chip {display: inline-block; padding: 3px 10px; border-radius: 999px; background: #eef2ff; color: #4338ca;
       font-size: .78rem; margin: 6px 6px 0 0; font-weight: 500;}
.chip.on {background: #ecfdf5; color: #047857;}
.chip.off {background: #f3f4f6; color: #6b7280;}
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 16px;}
.kpi {background: #f9fafb; border: 1px solid #eef0f5; border-radius: 12px; padding: 12px 14px;}
.lbl {font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; color: #6b7280; font-weight: 600;}
.kpi .v {font-size: 1.2rem; font-weight: 700; color: #111827; margin-top: 2px;}
.good {color: #047857 !important;} .bad {color: #b45309 !important;}
.sec {font-weight: 700; font-size: 1.05rem; color: #111827; margin: 6px 0 10px;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #e6e8f0; border-radius: 12px; padding: 12px 16px;
                          box-shadow: 0 1px 4px rgba(16,24,40,.04);}
[data-testid="stMetricLabel"] p {font-size: .74rem; text-transform: uppercase; letter-spacing: .05em; color: #6b7280;
                                 font-weight: 600;}
[data-testid="stMetricValue"] {font-size: 1.5rem; font-weight: 700;}
.stTabs [data-baseweb="tab-list"] {gap: 6px; background: #fff; padding: 6px; border-radius: 12px;
                                   border: 1px solid #e6e8f0; margin-bottom: 8px;}
.stTabs [data-baseweb="tab"] {height: 42px; padding: 0 18px; border-radius: 9px;}
.stTabs [data-baseweb="tab"] p {font-weight: 600; font-size: .95rem;}
.stTabs [aria-selected="true"] {background: #eef2ff;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}
.sevs {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px;}
.sev {background: #fff; border: 1px solid #e6e8f0; border-top: 4px solid var(--c); border-radius: 12px;
      padding: 12px 16px;}
.sev .v {font-size: 1.6rem; font-weight: 800; color: var(--c);}
.alert {background: #fff; border: 1px solid #e6e8f0; border-left: 5px solid var(--c); border-radius: 12px;
        padding: 14px 18px; margin-bottom: 10px; box-shadow: 0 1px 4px rgba(16,24,40,.04);}
.alert .top {display: flex; justify-content: space-between; align-items: center; gap: 10px;}
.alert .t {font-weight: 700; color: #111827; font-size: 1rem;}
.pill {padding: 2px 10px; border-radius: 999px; font-size: .7rem; font-weight: 700; text-transform: uppercase;
       letter-spacing: .04em; background: var(--bg); color: var(--c); white-space: nowrap;}
.alert .d {color: #374151; margin: 6px 0; font-size: .92rem;}
.alert .a {color: #4b5563; font-size: .88rem;}
.alert .a b {color: #111827;}
.bar {height: 6px; background: #f3f4f6; border-radius: 999px; overflow: hidden; margin-top: 8px;}
.bar span {display: block; height: 100%; background: var(--c); border-radius: 999px;}
.empty {text-align: center; padding: 34px; color: #6b7280;}
.empty .big {font-size: 2rem; color: #10b981; font-weight: 800;}
.persona {background: linear-gradient(135deg, #eef2ff, #fdf2f8); border: 1px solid #e0e7ff; border-radius: 14px;
          padding: 16px 20px; margin-bottom: 14px;}
.persona .v {font-size: 1.3rem; font-weight: 800; color: #3730a3; margin-top: 2px;}
.note {background: #fff; border: 1px solid #e6e8f0; border-left: 5px solid var(--c, #6366f1); border-radius: 12px;
       padding: 14px 18px; margin-bottom: 12px; color: #374151;}
.pets {display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px; margin-bottom: 14px;}
.pet {background: #fff; border: 1px solid #e6e8f0; border-radius: 14px; padding: 14px 16px;}
.pet .n {font-weight: 700; color: #111827; display: flex; justify-content: space-between; gap: 8px;}
.pet .s {color: #6b7280; font-size: .85rem; margin: 2px 0 6px;}
.pet .m {color: #b45309; font-size: .78rem; margin-top: 6px;}
.ring {width: 132px; height: 132px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
       margin: 4px auto 12px;}
.ring > div {width: 106px; height: 106px; border-radius: 50%; background: #fff; display: flex; flex-direction: column;
             align-items: center; justify-content: center;}
.ring b {font-size: 1.6rem; color: #111827;}
.attrs {display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px;}
.attr {display: flex; justify-content: space-between; align-items: center; border: 1px solid #eef0f5;
       border-radius: 10px; padding: 8px 12px; background: #fafbff;}
.attr .av {font-weight: 600; color: #111827; font-size: .92rem;}
.attr .st {font-size: .68rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; white-space: nowrap;}
.attr.known .st {background: #ecfdf5; color: #047857;}
.attr.missing {border-style: dashed; background: #fffdf7;}
.attr.missing .st {background: #fef3c7; color: #b45309;}
.attr.filled .st {background: #ede9fe; color: #6d28d9;}
.nbest {background: linear-gradient(135deg, #eef2ff, #fdf2f8); border: 1px solid #c7d2fe; border-radius: 16px;
        padding: 18px 22px; margin-bottom: 14px; box-shadow: 0 6px 20px rgba(79,70,229,.10);}
.nbest .n {font-size: 1.35rem; font-weight: 800; color: #312e81; margin: 6px 0 4px;}
.nbest .r {color: #374151; font-size: .92rem;}
.nbest .x {background: #fff; border-radius: 12px; padding: 10px 14px; margin-top: 12px; color: #111827;
           font-style: italic; border: 1px dashed #c7d2fe;}
.rec {background: #fff; border: 1px solid #e6e8f0; border-radius: 12px; padding: 12px 14px; margin-bottom: 10px;}
.rec .n {font-weight: 700; color: #111827; font-size: .95rem;}
.rec .r {color: #4b5563; font-size: .84rem; margin: 4px 0 2px;}
.ctxg {display: grid; grid-template-columns: 110px 1fr; gap: 6px 10px; font-size: .9rem;}
.ctxg .k {color: #6b7280; font-weight: 600; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;
          padding-top: 3px;}
.ctxg .v {color: #111827;}
.life {background: linear-gradient(135deg, #ecfdf5, #eef2ff); border: 1px solid #c7d2fe; border-radius: 16px;
        padding: 18px 22px; margin-bottom: 14px;}
.life .stage {font-size: 2rem; font-weight: 800; color: #312e81; line-height: 1.1; margin: 4px 0;}
.trans {display: inline-flex; align-items: center; gap: 8px; margin-top: 8px; font-weight: 600; color: #374151;}
.trans .arrow {color: #6366f1; font-size: 1.2rem;}
.tl {display: flex; gap: 8px; margin: 4px 0 14px; flex-wrap: wrap;}
.tl .s {flex: 1; min-width: 120px; border-radius: 12px; padding: 10px 12px; border: 1px solid #e6e8f0; background: #fff;}
.tl .s.past {background: #f3f4f6; color: #6b7280;}
.tl .s.current {background: #4f46e5; color: #fff; border-color: #4f46e5; box-shadow: 0 6px 16px rgba(79,70,229,.25);}
.tl .s.upcoming {border-style: dashed;}
.tl .s b {display: block; font-size: .95rem;}
.tl .s span {font-size: .74rem; opacity: .85;}
.sigs {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px;}
.sig {background: #fff; border: 1px solid #e6e8f0; border-radius: 12px; padding: 12px 14px;}
.sig .v {font-weight: 700; color: #111827; margin-top: 4px;}
.sig .d {color: #6b7280; font-size: .82rem; margin-top: 2px;}
.sig.off {background: #f9fafb; border-style: dashed;}
.mix {display: flex; height: 8px; border-radius: 999px; overflow: hidden; margin-top: 8px; background: #f3f4f6;}
.evrow {display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 8px 0;
        border-bottom: 1px solid #f1f2f6; font-size: .9rem;}
.evrow:last-child {border-bottom: 0;}
.eff {font-weight: 700; font-size: .8rem; white-space: nowrap;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SEVERITY = {"high": ("#dc2626", "#fef2f2"), "medium": ("#d97706", "#fffbeb"), "low": ("#2563eb", "#eff6ff")}


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def e(v, default: str = "-") -> str:
    """Escape a value for HTML (data can contain LLM / user text)."""
    return escape(default if v is None or str(v).strip() == "" else str(v))


def score_color(pct: float) -> str:
    return "#10b981" if pct >= 90 else "#f59e0b" if pct >= 70 else "#ef4444"


def bar(pct: float, color: str) -> str:
    return f'<div class="bar" style="--c:{color}"><span style="width:{max(0, min(100, pct)):.0f}%"></span></div>'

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
    html(f'<div class="persona"><div class="lbl">Customer persona</div><div class="v">{e(b["persona"])}</div>'
         f'<span class="chip">Preference: {e(b["preference"])}</span>'
         f'<span class="chip">Behaviour: {e(b["behavior"])}</span>'
         f'<span class="chip">Top brand: {e(b["top_brand"])}</span></div>')
    m2, m3, m4, m5 = st.columns(4)
    m2.metric("Purchases", b["txn_cnt"])
    m3.metric("Lifetime spend", f"${float(b['net_sales_amt']):,.2f}")
    m4.metric("Days since last purchase", b["days_since_last_txn"])
    m5.metric("Preferred channel", b["preferred_channel"] or "-")

    left, right = st.columns(2, gap="medium")
    with left:
        vet = b["vet_ind"] == "1"
        tags = as_list(b["preference_tags"])
        html('<div class="card"><div class="sec">Services and engagement</div><div class="kpis" '
             'style="grid-template-columns:repeat(3,1fr);margin-top:0">'
             f'<div class="kpi"><div class="lbl">Grooming</div><div class="v">{e(b["grooming_txn_cnt"], "0")}</div></div>'
             f'<div class="kpi"><div class="lbl">PetsHotel</div><div class="v">{e(b["hotel_txn_cnt"], "0")}</div></div>'
             f'<div class="kpi"><div class="lbl">Training</div><div class="v">{e(b["training_txn_cnt"], "0")}</div></div>'
             '</div><div style="margin-top:10px">'
             f'<span class="chip {"on" if vet else "off"}">Vet linked: {"Yes" if vet else "No"}</span>'
             + "".join(f'<span class="chip">{e(t)}</span>' for t in tags) + '</div></div>')
    with right:
        if b["cross_sell_opportunity"]:
            lk = float(b["likelihood"] or 0)
            html(f'<div class="note" style="--c:#10b981"><div class="lbl">Cross-sell opportunity</div>'
                 f'<div style="font-weight:700;color:#065f46;font-size:1.1rem;margin-top:2px">'
                 f'{e(b["cross_sell_opportunity"])}</div>'
                 f'<div style="font-size:.82rem;color:#6b7280;margin-top:4px">Likelihood {lk:.0%} (rule-based)</div>'
                 f'{bar(lk * 100, "#10b981")}</div>')
        html(f'<div class="note"><div class="lbl">Insight ({e(b["insight_source"])})</div>'
             f'<div style="margin-top:4px">{e(b["insight"])}</div></div>')

    if st.button(":material/auto_awesome: Generate live insight"):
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
                except utils.LLMBlocked as err:
                    st.error(f"Blocked by an AI Gateway guardrail: {err}")
                except Exception as err:  # noqa: BLE001
                    st.error(f"Insight generation failed: {err}")


def alerts_tab(alerts: list[dict]) -> None:
    """Transaction Alerts tab - the customer's open alerts, most severe first."""
    if not alerts:
        html('<div class="card empty"><div class="big">&#10003;</div><div style="font-weight:700;color:#111827">'
             'All clear</div><div>No open alerts for this customer.</div></div>')
        return
    html('<div class="sevs">' + "".join(
        f'<div class="sev" style="--c:{SEVERITY[s][0]}"><div class="lbl">{s} severity</div>'
        f'<div class="v">{sum(a["severity"] == s for a in alerts)}</div></div>' for s in SEVERITY) + '</div>')
    for a in alerts:
        c, bg = SEVERITY.get(a["severity"], SEVERITY["low"])
        lk = (f'<div style="font-size:.78rem;color:#6b7280;margin-top:8px">Likelihood '
              f'{float(a["likelihood"]):.0%}</div>{bar(float(a["likelihood"]) * 100, c)}') if a["likelihood"] else ""
        html(f'<div class="alert" style="--c:{c};--bg:{bg}"><div class="top"><span class="t">{e(a["title"])}</span>'
             f'<span><span class="pill" style="--c:#4b5563;--bg:#f3f4f6">{e(a["alert_type"])}</span> '
             f'<span class="pill">{e(a["severity"])}</span></span></div>'
             f'<div class="d">{e(a["detail"])}</div>'
             f'<div class="a"><b>Recommended action:</b> {e(a["recommended_action"])}</div>{lk}</div>')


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


def attributes_html(profile: PetProfile, filled: dict | None = None) -> str:
    """Profile attributes as a two-column grid of known / missing / filled-from-photo tiles."""
    filled = filled or {}
    missing = profile.missing
    tiles = []
    for a in ATTRIBUTES:
        status = ("filled" if a.name in filled and a.name != "photo"
                  else "missing" if a.name in missing else "known")
        label = {"filled": "From photo", "missing": "Missing", "known": "Known"}[status]
        value = getattr(profile, a.name)
        shown = "&mdash;" if value is None or str(value).strip() == "" else e(value)
        tiles.append(f'<div class="attr {status}"><div><div class="lbl">{e(a.name.replace("_", " "))}</div>'
                     f'<div class="av">{shown}</div></div>'
                     f'<span class="st">{label}</span></div>')
    return '<div class="attrs">' + "".join(tiles) + '</div>'


def ring(pct: float, label: str) -> str:
    return (f'<div class="ring" style="background:conic-gradient({score_color(pct)} {pct * 3.6:.0f}deg, #eef0f5 0)">'
            f'<div><b>{pct:.0f}%</b><span class="lbl">{escape(label)}</span></div></div>')


def pet_cards(pets: list[dict]) -> str:
    status_style = {"Active": ("#047857", "#ecfdf5"), "Deceased": ("#4b5563", "#f3f4f6"),
                    "Not scored": ("#b45309", "#fef3c7")}
    cards = []
    for p in pets:
        c, bg = status_style.get(p["status"], ("#4b5563", "#f3f4f6"))
        score = float(p["completion_score"]) if p["completion_score"] else None
        progress = (f'<div style="display:flex;justify-content:space-between;font-size:.78rem;color:#6b7280">'
                    f'<span>Profile completion</span><b style="color:#111827">{score:.0f}%</b></div>'
                    f'{bar(score, score_color(score))}') if score is not None else ""
        missing = f'<div class="m">Missing: {e(p["missing_attributes"])}</div>' if p["missing_attributes"] else ""
        cards.append(f'<div class="pet"><div class="n"><span>{e(p["pet_name"], "Unnamed")}</span>'
                     f'<span class="pill" style="--c:{c};--bg:{bg}">{e(p["status"])}</span></div>'
                     f'<div class="s">#{e(p["pet_id"])} &middot; {e(p["species"])} &middot; {e(p["breed"])}</div>'
                     f'{progress}{missing}</div>')
    return '<div class="pets">' + "".join(cards) + '</div>'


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
    html(f'<div class="sec">Linked pets ({len(pets)})</div>')
    if pets:
        html(pet_cards(pets))

    scored = {int(p["pet_id"]): p for p in pets if p["status"] == "Active"}
    if not scored:
        html('<div class="card empty">This customer has no active, scored pets to enrich.</div>')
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

    profile = to_profile(row)
    left, right = st.columns(2, gap="large")

    with left, st.container(border=True):
        html(f'<div class="sec">{e(profile.name, "Unnamed pet")} '
             f'<span style="color:#6b7280;font-weight:500">&middot; pet #{e(row["pet_id"])}</span></div>')
        html(ring(profile.completion, "complete"))
        html(attributes_html(profile))
        question = row["next_question"] or next_question_for(profile)[1] or "Profile complete"
        html(f'<div class="note" style="--c:#f59e0b"><div class="lbl">Next best question</div>'
             f'<div style="margin-top:4px;font-weight:600">{e(question)}</div></div>')

    with right, st.container(border=True):
        html('<div class="sec">Upload a photo</div>'
             '<div style="color:#6b7280;font-size:.88rem;margin:-4px 0 10px">The vision model proposes the '
             'missing species, breed, size and age. Known values are never overwritten.</div>')
        upload = st.file_uploader("Pet photo", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
        if upload:
            st.image(upload, width=320)
            if st.button(":material/photo_camera: Analyse photo", type="primary"):
                llm = get_llm()
                if not llm.enabled:
                    st.error("LLM endpoint unavailable - check the serving endpoint resource.")
                else:
                    with st.spinner("Analysing photo..."):
                        try:
                            data_url = utils.bytes_to_data_url(upload.getvalue(), utils.mime_type(upload.name))
                            st.session_state.result = enrich_from_image(llm, profile, data_url, ACCEPT)
                        except utils.LLMBlocked as err:
                            st.error(f"The photo was blocked by an AI Gateway guardrail: {err}")
                        except Exception as err:  # noqa: BLE001 - show the reason instead of a stack trace
                            st.error(f"Vision analysis failed: {err}")

    result = st.session_state.get("result")
    if not result:
        return
    html('<div class="sec" style="margin-top:14px">Enrichment result</div>')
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

    seen, after = st.columns(2, gap="large")
    with seen, st.container(border=True):
        html('<div class="sec">What the model sees</div><div class="attrs">' + "".join(
            f'<div class="attr known"><div><div class="lbl">{k}</div><div class="av">{e(v)}</div></div></div>'
            for k, v in (("species", r.species), ("breed", r.breed), ("size", r.size), ("age range", r.age_range)))
            + '</div>' + f'<div class="lbl">Confidence {r.confidence:.0%}</div>{bar(r.confidence * 100, "#6366f1")}')
    with after, st.container(border=True):
        html('<div class="sec">Profile after enrichment</div>' + attributes_html(result["profile"], result["applied"]))
        html(f'<div class="note" style="--c:#f59e0b"><div class="lbl">Next best question</div>'
             f'<div style="margin-top:4px;font-weight:600">{e(result["next_question"], "Profile complete")}</div></div>')

    if upload and st.button(":material/save: Save proposal and photo", type="primary"):
        try:
            path = save_proposal(int(row["pet_id"]), upload.getvalue(), upload.name, result)
            st.success(f"Saved: photo at {path}, proposal row in {TARGET}.profile_enrichment_proposals.")
        except Exception as err:  # noqa: BLE001
            st.error(f"Save failed: {err}")


# ---------------- Recommendations tab (activation_agent) ----------------

REC_STYLE = {"product": ("#4f46e5", "#eef2ff"), "service": ("#059669", "#ecfdf5"), "content": ("#d97706", "#fffbeb")}


@st.cache_data(ttl=3600, show_spinner=False)
def load_items() -> list[dict]:
    """Merchandise catalogue + popularity (small; shared by every customer)."""
    return utils.sql_query(WAREHOUSE_ID, items_sql(SOURCE))


def load_activation_pets(eid: int) -> list[dict]:
    return utils.sql_query(WAREHOUSE_ID, f"""
        SELECT pet_id, customer_eid, pet_name, species, breed, breed_size, CAST(birth_dt AS STRING) AS birth_dt,
               weight, medical_conditions, completion_score
        FROM {TARGET}.pet_profile_completeness
        WHERE customer_eid = CAST(:eid AS BIGINT)
        ORDER BY pet_id""", {"eid": eid})


def rec_card(r) -> str:
    c, bg = REC_STYLE[r.type]
    return (f'<div class="rec"><div class="n">{e(r.name)}</div><div class="r">{e(r.reason)}</div>'
            f'<div style="display:flex;justify-content:space-between;font-size:.74rem;color:#6b7280;margin-top:6px">'
            f'<span>{e(r.category, r.type.capitalize())}</span><b style="color:{c}">{r.confidence:.0%}</b></div>'
            f'{bar(r.confidence * 100, c)}</div>')


def activation_tab(eid: int, behavior: dict | None) -> None:
    """Recommendations tab - next best product / service / content per pet (predictive-activation agent)."""
    pets = load_activation_pets(eid)
    if not pets:
        html('<div class="card empty">No scored pets for this customer - run the profiling agent first.</div>')
        return
    by_id = {int(p["pet_id"]): p for p in pets}
    pet_id = st.selectbox("Recommend for", list(by_id), key="act_pet",
                          format_func=lambda i: f"{by_id[i]['pet_name'] or 'Unnamed'} - {by_id[i]['species'] or '?'} "
                                                f"{by_id[i]['breed'] or ''} (pet {i})")
    pet = by_id[pet_id]
    ctx = build_context(pet, behavior)
    plan = st.session_state.get("act_ai", {}).get(pet_id) or recommend(
        pet, behavior, load_items(), products_per_pet=SETTINGS["activation"]["products_per_pet"])

    left, right = st.columns([2, 3], gap="large")
    with left, st.container(border=True):
        lc = ctx.lifecycle
        html('<div class="sec">Recommendation context</div><div class="ctxg">'
             f'<div class="k">Pet</div><div class="v"><b>{e(ctx.pet.name, "Unnamed")}</b> &middot; '
             f'{e(ctx.pet.species)} &middot; {e(ctx.pet.breed)}</div>'
             f'<div class="k">Lifecycle</div><div class="v"><b>{e(lc.stage, "Unknown")}</b>'
             + (f' &middot; {lc.age_years:.1f} yrs' if lc.age_years is not None else "")
             + f' &middot; confidence {lc.confidence:.0%}'
             + "".join(f'<br><span class="chip" style="background:#fef3c7;color:#b45309">{e(ev)}</span>'
                       for ev in lc.events) + '</div>'
             f'<div class="k">Conditions</div><div class="v">'
             + ("".join(f'<span class="chip" style="background:#fef2f2;color:#b91c1c;margin-top:0">{e(c)}</span>'
                        for c in ctx.pet.medical_conditions) or "None recorded") + '</div>'
             f'<div class="k">Behavior</div><div class="v">{e(ctx.behavior.persona, "No transactions")}'
             + "".join(f'<span class="chip">{e(t)}</span>' for t in ctx.behavior.preference_tags[:3]) + '</div>'
             f'<div class="k">Services</div><div class="v">Grooming {ctx.behavior.grooming_txn_cnt} &middot; '
             f'PetsHotel {ctx.behavior.hotel_txn_cnt} &middot; Training {ctx.behavior.training_txn_cnt} &middot; '
             f'Vet {"linked" if ctx.behavior.vet_ind else "not linked"}</div>'
             '</div>')

    with right:
        nb = plan.next_best
        if nb:
            c, bg = REC_STYLE[nb.type]
            src = "AI personalized" if plan.source == "llm" else "Rule-based"
            html(f'<div class="nbest"><div style="display:flex;justify-content:space-between;align-items:center">'
                 f'<span class="lbl">Next best recommendation</span><span>'
                 f'<span class="pill" style="--c:{c};--bg:{bg}">{nb.type}</span> '
                 f'<span class="pill" style="--c:#4b5563;--bg:#fff">{src}</span></span></div>'
                 f'<div class="n">{e(nb.name)}</div><div class="r">{e(nb.reason)}</div>'
                 f'<div class="lbl" style="margin-top:10px">Confidence {nb.confidence:.0%}</div>{bar(nb.confidence * 100, c)}'
                 + (f'<div class="x">{e(plan.experience)}</div>' if plan.experience else "") + '</div>')
        else:
            html('<div class="card empty">No recommendation available for this pet.</div>')
        if st.button(":material/auto_awesome: Personalize with AI", key=f"act_ai_{pet_id}", disabled=not nb):
            llm = get_llm()
            if not llm.enabled:
                st.error("LLM endpoint unavailable - showing the rule-based recommendation.")
            else:
                with st.spinner("Personalizing..."):
                    ai_plan = recommend(pet, behavior, load_items(), llm,
                                        products_per_pet=SETTINGS["activation"]["products_per_pet"])
                if ai_plan.source == "llm":
                    st.session_state.setdefault("act_ai", {})[pet_id] = ai_plan
                    st.rerun()
                st.warning("The AI personalization was unavailable or blocked - keeping the rule-based choice.")

    cols = st.columns(3, gap="medium")
    for col, (title, recs) in zip(cols, (("Products", plan.products), ("Services", plan.services),
                                         ("Content", plan.content))):
        with col:
            html(f'<div class="sec">{title} ({len(recs)})</div>'
                 + ("".join(rec_card(r) for r in recs) or '<div class="card empty">Nothing to suggest</div>'))


# ---------------- Lifecycle tab (lifecycle_agent) ----------------

LIFE_CFG = SETTINGS["lifecycle"]
EVENT_LABEL = {"INITIAL": "First classification", "STAGE_CHANGE": "Stage changed", "NEW_PET": "New pet joined"}
SOURCE_COLOR = {"profile": "#4f46e5", "ownership": "#db2777", "purchases": "#059669", "services": "#d97706",
                "vet": "#0891b2", "browsing": "#6b7280"}


def load_lifecycle_rows(eid: int) -> list[dict]:
    return utils.sql_query(WAREHOUSE_ID, signals_sql(SOURCE, TARGET, "p.customer_eid = CAST(:eid AS BIGINT)",
                                                     LIFE_CFG["purchase_window_days"]), {"eid": eid})


def load_lifecycle_store(eid: int) -> tuple[dict, list[dict]]:
    """The event store (lifecycle_current + lifecycle_events) for this customer's pets; empty if the
    batch has not run yet."""
    try:
        current = utils.sql_query(WAREHOUSE_ID, f"""
            SELECT pet_id, current_stage, previous_stage, previous_source FROM {TARGET}.lifecycle_current
            WHERE customer_eid = CAST(:eid AS BIGINT)""", {"eid": eid})
        events = utils.sql_query(WAREHOUSE_ID, f"""
            SELECT e.pet_id, e.event_type, e.previous_stage, e.current_stage, e.confidence, e.event_date, e.reason
            FROM {TARGET}.lifecycle_events e
            WHERE e.pet_id IN (SELECT pet_id FROM {TARGET}.pet_profile_completeness
                               WHERE customer_eid = CAST(:eid AS BIGINT))
            ORDER BY e.event_date DESC""", {"eid": eid})
    except Exception:  # noqa: BLE001 - tables not created yet
        return {}, []
    return {int(r["pet_id"]): r for r in current}, events


def _when(days: int | None) -> str:
    if days is None:
        return ""
    if days < 60:
        return f"in {days} days"
    return f"in {days / 30.4:.0f} months" if days < 730 else f"in {days / 365.25:.1f} years"


def lifecycle_tab(eid: int) -> None:
    """Lifecycle tab - current stage, transition, journey, signals and evidence (lifecycle_agent)."""
    rows = load_lifecycle_rows(eid)
    if not rows:
        html('<div class="card empty">No scored pets for this customer - run the profiling agent first.</div>')
        return
    stored, events = load_lifecycle_store(eid)
    by_id = {int(r["pet_id"]): r for r in rows}
    pet_id = st.selectbox("Pet", list(by_id), key="life_pet",
                          format_func=lambda i: f"{by_id[i]['pet_name'] or 'Unnamed'} - {by_id[i]['species'] or '?'} "
                                                f"{by_id[i]['breed'] or ''} (pet {i})")
    s = evaluate_with_store(by_id[pet_id], stored.get(pet_id), cfg=LIFE_CFG)
    sig = s.signals

    # --- current stage + transition ---
    hero, ring_col = st.columns([3, 1], gap="medium")
    with hero:
        prev_note = {"event_store": "from the lifecycle event store",
                     "inferred": f"inferred - stage {LIFE_CFG['lookback_days']} days ago",
                     "none": "no earlier stage on record"}[s.previous_source]
        trans = (f'<div class="trans"><span class="chip off" style="margin:0">{e(s.previous_stage)}</span>'
                 f'<span class="arrow">&rarr;</span><span class="chip" style="margin:0">{e(s.current_stage)}</span>'
                 f'<span style="font-size:.78rem;color:#6b7280;font-weight:500">{prev_note}</span></div>'
                 if s.previous_stage else f'<div class="trans" style="font-size:.85rem">{prev_note}</div>')
        event = ""
        if s.event:
            c = "#059669" if s.event.event_type == "STAGE_CHANGE" else "#db2777" if s.event.event_type == "NEW_PET" else "#4f46e5"
            event = (f'<span class="pill" style="--c:{c};--bg:#fff">{EVENT_LABEL[s.event.event_type]}</span>')
        nxt = (f'<div style="margin-top:10px;color:#374151">Next transition: <b>{e(s.next_stage)}</b> '
               f'{_when(s.days_to_next_stage)} <span style="color:#6b7280">({e(s.next_stage_date)})</span></div>'
               if s.next_stage else "")
        age_note = (f' &middot; age stage {e(s.age_stage)}' if s.age_stage and s.age_stage != s.current_stage else "")
        html(f'<div class="life"><div style="display:flex;justify-content:space-between;align-items:center">'
             f'<span class="lbl">Current lifecycle stage</span>{event}</div>'
             f'<div class="stage">{e(s.current_stage, "Unknown")}</div>'
             f'<div style="color:#6b7280;font-size:.88rem">{e(s.pet_name, "Unnamed")} &middot; {e(sig.profile.species)}'
             f' &middot; {e(sig.profile.breed)}'
             + (f' &middot; {sig.profile.age_years:.1f} years' if sig.profile.age_years is not None else "")
             + f'{age_note}</div>{trans}{nxt}</div>')
    with ring_col, st.container(border=True):
        html(ring(s.confidence * 100, "confidence"))

    # --- journey timeline ---
    if s.timeline:
        html('<div class="sec">Lifecycle journey</div><div class="tl">' + "".join(
            f'<div class="s {t.status}"><b>{e(t.stage)}</b><span>{e(t.start_date)} &rarr; {e(t.end_date, "")}'
            f'</span></div>' for t in s.timeline) + '</div>')

    # --- Signal Analyzer ---
    p, o, b, sv, v = sig.profile, sig.ownership, sig.purchases, sig.services, sig.vet
    mix = ""
    if b.total:
        mix = '<div class="mix">' + "".join(
            f'<span style="width:{n / b.total * 100:.0f}%;background:{col}" title="{lbl}"></span>'
            for n, col, lbl in ((b.young_lines, "#f472b6", "young"), (b.adult_lines, "#6366f1", "adult"),
                                (b.senior_lines, "#f59e0b", "senior")) if n) + '</div>'
    cards = [
        ("Profile", f"{e(p.age_stage, 'Unknown')}" + (f" &middot; {p.age_years:.1f} yrs" if p.age_years is not None else ""),
         f"Born {e(p.birth_date)} &middot; size {e(p.breed_size)}", True),
        ("Ownership", (f"{o.days_owned} days in household" if o.days_owned is not None else "Ownership date unknown"),
         f"Since {e(o.ownership_date)}" + (" &middot; adopted" if o.adopted else ""), True),
        ("Purchases", e(b.purchase_stage, "No dominant stage") + (f" &middot; {b.purchase_share:.0%}" if b.purchase_share else ""),
         f"{b.young_lines} young / {b.adult_lines} adult / {b.senior_lines} senior lines, last "
         f"{LIFE_CFG['purchase_window_days']} days" + mix, True),
        ("Services", f"{sv.grooming_lines} grooming &middot; {sv.training_lines} training",
         f"{sv.puppy_grooming_lines} puppy grooming &middot; last visit {e(sv.last_service_date)}", True),
        ("Vet activity", f"{v.vaccinations} vaccinations ({v.active_vaccinations} active)",
         "Linked vet on file" if v.vet_linked else "No linked vet", True),
        ("Browsing", "Not connected", "No browsing data source in bronze yet", sig.browsing_available),
    ]
    html('<div class="sec">Signal analyzer</div><div class="sigs">' + "".join(
        f'<div class="sig{"" if on else " off"}"><div class="lbl">{t}</div><div class="v">{val}</div>'
        f'<div class="d">{d}</div></div>' for t, val, d, on in cards) + '</div>')

    # --- Lifecycle Stage Engine evidence + event store ---
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        rows_html = ""
        for ev in s.evidence:
            col = SOURCE_COLOR[ev.source]
            eff = (f'<span class="eff" style="color:{"#059669" if ev.effect > 0 else "#dc2626"}">'
                   f'{ev.effect:+.2f}</span>' if ev.effect else '<span class="eff" style="color:#9ca3af">info</span>')
            rows_html += (f'<div class="evrow"><span><span class="pill" style="--c:{col};--bg:#f9fafb">{ev.source}</span> '
                          f'{e(ev.detail)}</span>{eff}</div>')
        html('<div class="sec">How the stage was decided</div>' + rows_html)
    with right, st.container(border=True):
        mine = [x for x in events if int(x["pet_id"]) == pet_id]
        html('<div class="sec">Lifecycle event store</div>')
        if mine:
            html("".join(
                f'<div class="evrow"><span><b>{e(x["event_date"])}</b> &middot; {EVENT_LABEL.get(x["event_type"], e(x["event_type"]))}'
                f': {e(x["reason"])}</span><span class="eff">{float(x["confidence"]):.0%}</span></div>' for x in mine))
        else:
            html('<div style="color:#6b7280;font-size:.9rem">No recorded events yet. Events are saved '
                 'when the lifecycle batch job runs; the stage above is computed live.</div>')
            if s.event:
                html(f'<div class="note" style="--c:#6366f1;margin-top:10px"><div class="lbl">Would be recorded now</div>'
                     f'<div style="margin-top:4px">{EVENT_LABEL[s.event.event_type]}: {e(s.event.reason)} '
                     f'({s.event.confidence:.0%})</div></div>')


# ---------------- page ----------------

html('<div class="hero"><h1>Pet Profile Enrichment</h1><p>Select a customer to see their pets, buying behaviour '
     'and open alerts - then upload a pet photo and let the vision model fill the gaps in its profile.</p></div>')

if not WAREHOUSE_ID:
    st.error("No SQL warehouse configured - add the `sql-warehouse` app resource or set app.warehouse_id "
             "in settings.yaml.")
    st.stop()

# --- 1. customer (demo login: pick an email) ---
emails = load_customer_emails()
email = st.selectbox("Customer email", emails, index=None, placeholder="Search or select a customer email...",
                     label_visibility="collapsed")
if not email:
    html('<div class="card empty"><div style="font-weight:700;color:#111827">No customer selected</div>'
         f'<div>Pick one of {len(emails)} customers with linked pets to get started.</div></div>')
    st.stop()

customer = load_customer(email)
if not customer:
    st.warning(f"No CRM customer found for {email}.")
    st.stop()

def customer_card(c: dict) -> str:
    name = f"{c['FirstName'] or ''} {c['LastName'] or ''}".strip() or c["Email"] or "Customer"
    initials = "".join(w[0] for w in name.split()[:2]).upper()

    def flag(label: str, v) -> str:
        on = str(v).strip().lower() in ("true", "1", "y", "yes")
        return f'<span class="chip {"on" if on else "off"}">{label}: {"Yes" if on else "No"}</span>'

    treats = c["ProfileCompletedFlag"] == "true"
    kpis = [("Customer EID", e(c["EID"])), ("Loyalty number", e(c["LoyaltyNbr"])), ("Person ID", e(c["PersonId"])),
            ("Treats profile", f'<span class="{"good" if treats else "bad"}">'
                               f'{"Complete" if treats else "Incomplete"}</span>')]
    return (f'<div class="card"><div class="cust"><div class="avatar">{escape(initials)}</div><div>'
            f'<div class="name">{escape(name)}</div><div class="email">{e(c["Email"])}</div>'
            f'<span class="chip">{e(c["Gender"], "Gender unknown")}</span>'
            f'<span class="chip">Born {e(c["BirthDate"])}</span>'
            f'{flag("Online profile", c["OnlineProfileFlag"])}{flag("App user", c["MobileAppUserFlag"])}'
            f'</div></div><div class="kpis">'
            + "".join(f'<div class="kpi"><div class="lbl">{k}</div><div class="v">{v}</div></div>' for k, v in kpis)
            + '</div></div>')


html(customer_card(customer))

# --- 2. one tab per agent output (profile tab returns early instead of st.stop(),
#        so an empty pet list never hides the Behavior / Alerts tabs) ---
eid = int(customer["EID"])
alerts = load_alerts(eid)
behavior = load_behavior(eid)
tab_profile, tab_life, tab_behavior, tab_alerts, tab_recs = st.tabs(
    [":material/pets: Profile", ":material/timeline: Lifecycle", ":material/insights: Behavior",
     f":material/notifications: Transaction Alerts ({len(alerts)})", ":material/recommend: Recommendations"])
with tab_profile:
    profile_tab(eid)
with tab_life:
    lifecycle_tab(eid)
with tab_behavior:
    behavior_tab(behavior)
with tab_recs:
    activation_tab(eid, behavior)
with tab_alerts:
    alerts_tab(alerts)
