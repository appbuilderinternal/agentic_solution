"""Transaction-pattern (behavioural insights) agent - "what does the customer's behaviour tell us?"

One function per design component, all batch functions return Spark DataFrames:

* customer_lines(spark, src)              -> sales lines with item attributes (input)
* analyze(spark, settings)                -> customer_behavior: Purchase Behavior Analyzer + Service Usage
                                             Analyzer + Preference Discovery + Opportunity Detection (rules)
* insights(spark, settings, llm, behavior) -> Insight Generator: LLM persona / insight for the top customers
* alerts(spark, settings, behavior)        -> customer_alerts: replenishment, lapse, cross-sell, gaps
* insight_for(llm, metrics)                -> one BehaviorInsight (real-time, used by app.py)

Data shapes live in models.py; settings / LLM / table I/O in profiling/utils.py (shared).
"""
from __future__ import annotations

import json
import logging

try:
    from pyspark.sql import DataFrame, Window, functions as F
except ImportError:  # Databricks App: no Spark - only insight_for / behavior_from_row are used
    DataFrame = Window = F = None

from profiling import utils

from .models import (ALERT_SCHEMA, CROSS_SELL_RULES, LIKELIHOOD_BOOSTS, SERVICE_DEPTS, BehaviorInsight,
                     CustomerBehavior)

log = logging.getLogger("transaction.agent")

DIGITAL_CHANNELS = ("AOS", "WEB", "SFS", "ISPU")

PROMPTS = {
    "insight": """You are a behavioural-insights analyst for a pet retailer (store, eCommerce, grooming,
PetsHotel, training, vet). Given ONE customer's transaction and service metrics as JSON, explain what the
behaviour tells us. Use only the metrics provided - never invent purchases or services.
Shares are 0-1 fractions of food spend; vet_ind=1 means the pet has a linked vet.
Return JSON: {"persona": short label e.g. "Health Focused", "preference": e.g. "In-store Services",
"behavior": e.g. "High Grooming Engagement", "cross_sell_opportunity": str|null, "likelihood": 0-1,
"insight": "1-2 sentences ending with a concrete recommendation"}""",
}


def _ratio(num, den):
    return F.when(den != 0, F.round(num / den, 3))


def _ind(col: str):
    return F.coalesce(F.col(col), F.lit(0)) == 1


def _not_null(x):
    return x.isNotNull()


def _as_of(cfg: dict):
    return F.lit(cfg["as_of_date"]).cast("date") if cfg.get("as_of_date") else F.current_date()


# ---------------- input ----------------

ITEM_COLS = ["PRODUCT_ID", "DEPARTMENT_DESC", "CATEGORY_DESC", "BRAND_NAME", "DOG_FOOD_ITEM_IND",
             "CAT_FOOD_ITEM_IND", "ALL_PREMIUM_FOOD_ITEM_IND", "ALL_FOOD_NATURAL_ITEM_IND", "DOG_TREATS_ITEM_IND",
             "DOG_TREATS_DENTAL_ITEM_IND", "CAT_TREATS_ITEM_IND"]


def customer_lines(spark, src: str) -> DataFrame:
    """Non-voided sales lines with a known customer, joined to the item master."""
    items = spark.table(f"{src}.item_master_vw").select(*ITEM_COLS).dropDuplicates(["PRODUCT_ID"])
    return (spark.table(f"{src}.sales_trans_sku")
            .where(F.col("CUSTOMER_EID").isNotNull()
                   & (F.coalesce(F.col("TXN_WAS_POST_VOIDED_FLAG"), F.lit(0)) == 0))
            .withColumn("customer_eid", F.col("CUSTOMER_EID").cast("long"))
            .join(items, "PRODUCT_ID", "left")
            .withColumn("amt", F.coalesce(F.col("NET_SALES_AMT"), F.lit(0)).cast("double"))
            .withColumn("is_sale", F.col("SALES_TYPE_ID") == 1)
            .withColumn("is_service", F.col("DEPARTMENT_DESC").isin(*SERVICE_DEPTS))
            .withColumn("is_food", _ind("DOG_FOOD_ITEM_IND") | _ind("CAT_FOOD_ITEM_IND")))


# ---------------- components ----------------

def purchase_behavior(lines: DataFrame, as_of) -> DataFrame:
    """Purchase Behavior Analyzer: frequency, basket, channel preference, brand loyalty, food mix."""
    sale_txn = F.when(F.col("is_sale"), F.col("SALES_INSTANCE_ID"))
    food_day = F.when(F.col("is_food") & F.col("is_sale"), F.col("DAY_DT"))
    food_amt = F.sum(F.when(F.col("is_food"), F.col("amt")).otherwise(0))

    def lines_where(cond):
        return F.sum(F.when(cond, 1).otherwise(0))

    def dept_txn(dept):
        return F.countDistinct(F.when((F.col("DEPARTMENT_DESC") == dept) & F.col("is_sale"),
                                      F.col("SALES_INSTANCE_ID")))

    m = lines.groupBy("customer_eid").agg(
        F.countDistinct(sale_txn).alias("txn_cnt"),
        F.round(F.sum("amt"), 2).alias("net_sales_amt"),
        F.min("DAY_DT").alias("first_txn_dt"), F.max("DAY_DT").alias("last_txn_dt"),
        F.countDistinct("ORDER_CHANNEL").alias("channel_cnt"),
        F.max(F.when(F.col("ORDER_CHANNEL") == "AOS", 1).otherwise(0)).alias("autoship_ind"),
        _ratio(F.sum(F.when(F.col("is_food") & _ind("ALL_PREMIUM_FOOD_ITEM_IND"), F.col("amt")).otherwise(0)),
               food_amt).alias("premium_food_share"),
        _ratio(F.sum(F.when(F.col("is_food") & _ind("ALL_FOOD_NATURAL_ITEM_IND"), F.col("amt")).otherwise(0)),
               food_amt).alias("natural_food_share"),
        _ratio(F.sum(F.coalesce(F.col("DISCOUNT_AMT"), F.lit(0))),
               F.sum(F.coalesce(F.col("SALES_AMT"), F.lit(0)))).cast("double").alias("discount_share"),
        F.countDistinct(food_day).alias("food_txn_cnt"),
        F.min(food_day).alias("first_food_dt"), F.max(food_day).alias("last_food_dt"),
        dept_txn("Grooming").alias("grooming_txn_cnt"),
        dept_txn("PetsHotel").alias("hotel_txn_cnt"),
        dept_txn("Training").alias("training_txn_cnt"),
        lines_where(_ind("DOG_FOOD_ITEM_IND")).alias("dog_food_lines"),
        lines_where(_ind("CAT_FOOD_ITEM_IND")).alias("cat_food_lines"),
        lines_where(_ind("DOG_TREATS_ITEM_IND")).alias("dog_treat_lines"),
        lines_where(_ind("DOG_TREATS_DENTAL_ITEM_IND")).alias("dog_dental_lines"),
        lines_where(_ind("CAT_TREATS_ITEM_IND")).alias("cat_treat_lines"))

    food_interval = F.when(F.col("food_txn_cnt") >= 3, F.round(
        F.datediff("last_food_dt", "first_food_dt") / (F.col("food_txn_cnt") - 1), 1))
    m = (m.withColumn("avg_basket_amt", F.round(_ratio(F.col("net_sales_amt"), F.col("txn_cnt")), 2))
          .withColumn("days_since_last_txn", F.datediff(as_of, "last_txn_dt"))
          .withColumn("purchase_interval_days", F.when(F.col("txn_cnt") > 1, F.round(
              F.datediff("last_txn_dt", "first_txn_dt") / (F.col("txn_cnt") - 1), 1)))
          .withColumn("food_interval_days", food_interval)
          .withColumn("next_food_due_dt", F.date_add("last_food_dt", F.round(food_interval).cast("int")))
          .withColumn("service_txn_cnt", F.col("grooming_txn_cnt") + F.col("hotel_txn_cnt")
                      + F.col("training_txn_cnt")))

    def top(w_col):
        return Window.partitionBy("customer_eid").orderBy(F.desc(w_col), F.col("k"))

    channel = (lines.where(F.col("is_sale")).groupBy("customer_eid", F.col("ORDER_CHANNEL").alias("k"))
               .agg(F.countDistinct("SALES_INSTANCE_ID").alias("n"))
               .withColumn("r", F.row_number().over(top("n"))).where("r = 1")
               .select("customer_eid", F.col("k").alias("preferred_channel")))
    brand = (lines.where(~F.col("is_service") & F.col("BRAND_NAME").isNotNull())
             .groupBy("customer_eid", F.col("BRAND_NAME").alias("k")).agg(F.sum("amt").alias("b"))
             .withColumn("tot", F.sum("b").over(Window.partitionBy("customer_eid")))
             .withColumn("r", F.row_number().over(top("b"))).where("r = 1")
             .select("customer_eid", F.col("k").alias("top_brand"),
                     _ratio(F.col("b"), F.col("tot")).alias("top_brand_share")))
    return m.join(channel, "customer_eid", "left").join(brand, "customer_eid", "left")


def household(spark, src: str) -> DataFrame:
    """Service Usage Analyzer (vet part) + the household's pets: species owned, vet link."""
    pets = (spark.table(f"{src}.customer_pet_master")
            .where(F.coalesce(F.col("PET_DECEASED_IND"), F.lit(0)) != 1)
            .select(F.col("CUSTOMER_EID").alias("customer_eid"), F.col("PERSON_ID").alias("person_id"),
                    F.col("PET_ID").alias("pet_id"), F.col("PET_SPECIES_DESC").alias("species")))
    vet_pets = spark.table(f"{src}.pods_pet_veterinarian_clinic").select("pet_id").distinct()
    banfield = (spark.table(f"{src}.pods_source_identifier")
                .where(F.upper(F.col("source_name")) == "BANFIELD").select("person_id").distinct())
    vet = (pets.join(vet_pets, "pet_id").select("customer_eid")
           .unionByName(pets.join(banfield, "person_id").select("customer_eid"))
           .distinct().withColumn("vet_ind", F.lit(1)))
    owned = pets.groupBy("customer_eid").agg(
        F.count("pet_id").alias("pet_cnt"),
        F.array_sort(F.collect_set("species")).alias("species_owned"))
    return owned.join(vet, "customer_eid", "left")


def preferences(df: DataFrame, cfg: dict) -> DataFrame:
    """Preference Discovery Engine: rule-based tags + persona / preference / behaviour labels."""
    health = (F.col("premium_food_share") >= cfg["premium_share"]) | (F.col("natural_food_share") >= cfg["natural_share"])
    digital = F.col("preferred_channel").isin(*DIGITAL_CHANNELS) | (F.col("autoship_ind") == 1)
    service = F.col("service_txn_cnt") >= cfg["service_oriented_min_txn"]
    deal = F.col("discount_share") >= cfg["deal_seeker_discount_share"]
    lapsing = F.col("days_since_last_txn") > cfg["lapse_min_days"]
    return (df.withColumn("preference_tags", F.filter(F.array(
                F.when(F.col("premium_food_share") >= cfg["premium_share"], F.lit("Premium Buyer")),
                F.when(F.col("natural_food_share") >= cfg["natural_share"], F.lit("Organic/Natural Buyer")),
                F.when(deal, F.lit("Deal Seeker")),
                F.when(service, F.lit("Service-Oriented Customer")),
                F.when(F.col("channel_cnt") >= 2, F.lit("Multi-Channel Shopper")),
                F.when(F.col("autoship_ind") == 1, F.lit("Autoship Subscriber")),
                F.when(F.col("top_brand_share") >= cfg["brand_loyal_share"], F.lit("Brand Loyal"))), _not_null))
            .withColumn("persona", F.when(health, "Health Focused").when(service, "Service Focused")
                        .when(deal, "Deal Seeker").when(digital, "Convenience Shopper").otherwise("Everyday Shopper"))
            .withColumn("preference", F.when(service, "In-store Services").when(digital, "Online / Delivery")
                        .otherwise("In-store Shopping"))
            .withColumn("behavior", F.when(lapsing, "Lapsing")
                        .when(F.col("grooming_txn_cnt") >= cfg["service_oriented_min_txn"], "High Grooming Engagement")
                        .when(F.col("purchase_interval_days") <= 14, "Frequent Shopper")
                        .otherwise("Regular Shopper")))


def opportunities(df: DataFrame) -> DataFrame:
    """Opportunity Detection Engine: unused services, missing categories, food bought elsewhere,
    and the first matching cross-sell rule with a heuristic likelihood."""
    def owns(sp):
        return F.array_contains(F.col("species_owned"), sp)

    dog_or_cat = owns("Dog") | owns("Cat")
    rule = F.coalesce(*[F.when(F.expr(r.when), F.struct(F.lit(r.name).alias("n"), F.lit(r.base_likelihood).alias("p")))
                        for r in CROSS_SELL_RULES])
    boost = sum(F.when(F.expr(cond), F.lit(v)).otherwise(F.lit(0.0)) for cond, v in LIKELIHOOD_BOOSTS.items())
    return (df.withColumn("unused_services", F.when(dog_or_cat, F.filter(F.array(
                F.when(F.col("grooming_txn_cnt") == 0, F.lit("Grooming")),
                F.when(F.col("hotel_txn_cnt") == 0, F.lit("PetsHotel")),
                F.when(F.col("training_txn_cnt") == 0, F.lit("Training")),
                F.when(F.col("vet_ind") == 0, F.lit("Vet / Wellness"))), _not_null))
                .otherwise(F.array().cast("array<string>")))
            .withColumn("missing_categories", F.filter(F.array(
                F.when(owns("Dog") & (F.col("dog_treat_lines") == 0), F.lit("Dog Treats")),
                F.when(owns("Dog") & (F.col("dog_dental_lines") == 0), F.lit("Dog Dental Care")),
                F.when(owns("Cat") & (F.col("cat_treat_lines") == 0), F.lit("Cat Treats"))), _not_null))
            .withColumn("food_gaps", F.filter(F.array(
                F.when(owns("Dog") & (F.col("dog_food_lines") == 0), F.lit("Dog Food")),
                F.when(owns("Cat") & (F.col("cat_food_lines") == 0), F.lit("Cat Food"))), _not_null))
            .withColumn("_rule", rule)
            .withColumn("cross_sell_opportunity", F.col("_rule.n"))
            .withColumn("likelihood", F.when(F.col("_rule").isNotNull(),
                                             F.round(F.least(F.lit(0.95), F.col("_rule.p") + boost), 2)))
            .drop("_rule"))


def rule_insight(df: DataFrame) -> DataFrame:
    """Template insight, used when the LLM is offline or beyond llm_batch_limit."""
    recommend = F.coalesce(F.concat(F.lit(" Recommend "), F.col("cross_sell_opportunity"),
                                    F.lit(" (likelihood "), F.format_number(F.col("likelihood") * 100, 0),
                                    F.lit("%).")), F.lit(""))
    return (df.withColumn("insight", F.concat(
                F.col("persona"), F.lit(" customer: "), F.col("txn_cnt").cast("string"), F.lit(" purchases, avg basket $"),
                F.format_number(F.coalesce(F.col("avg_basket_amt"), F.lit(0)), 2), F.lit(", mostly via "),
                F.coalesce(F.col("preferred_channel"), F.lit("unknown channel")), F.lit("."), recommend))
            .withColumn("insight_source", F.lit("rules")))


# ---------------- batch capabilities ----------------

def analyze(spark, settings: dict) -> DataFrame:
    """One row per customer with transactions: behaviour metrics, tags, persona, opportunities."""
    src, cfg = utils.source_fqn(settings), settings["transaction"]
    df = (purchase_behavior(customer_lines(spark, src), _as_of(cfg))
          .join(household(spark, src), "customer_eid", "left")
          .withColumn("vet_ind", F.coalesce(F.col("vet_ind"), F.lit(0)))
          .withColumn("pet_cnt", F.coalesce(F.col("pet_cnt"), F.lit(0)))
          .withColumn("species_owned", F.coalesce(F.col("species_owned"), F.array().cast("array<string>"))))
    return rule_insight(opportunities(preferences(df, cfg)))


INSIGHT_SCHEMA = ("customer_eid long, llm_persona string, llm_preference string, llm_behavior string, "
                  "llm_cross_sell_opportunity string, llm_likelihood double, llm_insight string")


def insights(spark, settings: dict, llm, behavior: DataFrame) -> DataFrame:
    """Insight Generator: LLM persona + insight for the highest-value customers.
    Rule-based cross_sell_opportunity / likelihood stay as computed (alerts use them);
    the LLM's own suggestion is kept in llm_cross_sell_opportunity / llm_likelihood."""
    limit = settings["runtime"]["llm_batch_limit"]
    rows = behavior.orderBy(F.desc("net_sales_amt")).limit(limit).collect() if getattr(llm, "enabled", False) else []
    results = []
    for r in rows:
        try:
            out = insight_for(llm, r.asDict())
        except utils.LLMBlocked as e:
            log.info("Insight blocked by guardrail for %s: %s", r.customer_eid, e)
            continue
        except Exception as e:  # noqa: BLE001 - one bad call must not break the batch
            log.warning("Insight failed for %s: %s", r.customer_eid, e)
            continue
        results.append({"customer_eid": r.customer_eid, "llm_persona": out.persona, "llm_preference": out.preference,
                        "llm_behavior": out.behavior, "llm_cross_sell_opportunity": out.cross_sell_opportunity,
                        "llm_likelihood": float(out.likelihood), "llm_insight": out.insight})
    llm_df = spark.createDataFrame(results, schema=INSIGHT_SCHEMA)
    return (behavior.join(llm_df, "customer_eid", "left")
            .withColumn("persona", F.coalesce("llm_persona", "persona"))
            .withColumn("preference", F.coalesce("llm_preference", "preference"))
            .withColumn("behavior", F.coalesce("llm_behavior", "behavior"))
            .withColumn("insight_source", F.when(F.col("llm_insight").isNotNull(), "llm").otherwise(F.col("insight_source")))
            .withColumn("insight", F.coalesce("llm_insight", "insight"))
            .drop("llm_persona", "llm_preference", "llm_behavior", "llm_insight"))


def alerts(spark, settings: dict, behavior: DataFrame) -> DataFrame:
    """customer_alerts: one row per (customer, alert). All rule-based, so reruns are deterministic."""
    cfg = settings["transaction"]
    as_of = _as_of(cfg)
    cols = [c.split()[0] for c in ALERT_SCHEMA.split(", ")]

    def shape(df, alert_type, severity, title, detail, action, likelihood=F.lit(None)):
        return df.select("customer_eid", F.lit(alert_type).alias("alert_type"), severity.alias("severity"),
                         title.alias("title"), detail.alias("detail"), action.alias("recommended_action"),
                         likelihood.cast("double").alias("likelihood")).select(*cols)

    due = behavior.where(F.col("next_food_due_dt").isNotNull()
                         & (F.col("next_food_due_dt") <= F.date_add(as_of, cfg["replenishment_window_days"]))
                         & (F.datediff(as_of, "next_food_due_dt") <= F.col("food_interval_days")))
    replenish = shape(
        due, "REPLENISHMENT_DUE",
        F.when(F.col("next_food_due_dt") < as_of, F.lit("high")).otherwise(F.lit("medium")),
        F.lit("Food replenishment due"),
        F.format_string("Buys food about every %.0f days; last food purchase %s, next due %s.",
                        F.col("food_interval_days"), F.col("last_food_dt").cast("string"),
                        F.col("next_food_due_dt").cast("string")),
        F.when(F.col("autoship_ind") == 1, F.lit("Confirm the next Autoship delivery"))
         .otherwise(F.lit("Send a reorder reminder and offer Autoship")))

    usual = F.coalesce(F.col("purchase_interval_days"), F.lit(float(cfg["lapse_min_days"])))
    lapsed = behavior.where(F.col("days_since_last_txn") > F.greatest(F.lit(float(cfg["lapse_min_days"])), usual * 2))
    lapse = shape(
        lapsed, "LAPSE_RISK",
        F.when(F.col("net_sales_amt") >= cfg["high_value_amt"], F.lit("high")).otherwise(F.lit("medium")),
        F.lit("Lapse risk"),
        F.format_string("No purchase for %d days (usual interval about %.0f days, lifetime spend $%.2f).",
                        F.col("days_since_last_txn"), usual, F.col("net_sales_amt")),
        F.lit("Send a win-back offer"))

    xs = behavior.where(F.col("likelihood") >= cfg["min_cross_sell_likelihood"])
    cross = shape(
        xs, "CROSS_SELL",
        F.when(F.col("likelihood") >= 0.75, F.lit("high")).otherwise(F.lit("medium")),
        F.concat(F.lit("Cross-sell: "), F.col("cross_sell_opportunity")),
        F.concat(F.lit("Signals: "), F.coalesce(F.nullif(F.array_join("preference_tags", ", "), F.lit("")), F.lit("none")),
                 F.lit(". Unused services: "),
                 F.coalesce(F.nullif(F.array_join("unused_services", ", "), F.lit("")), F.lit("none")), F.lit(".")),
        F.concat(F.lit("Offer "), F.col("cross_sell_opportunity")),
        F.col("likelihood"))

    gaps = shape(
        behavior.where(F.size("missing_categories") > 0), "MISSING_CATEGORY", F.lit("low"),
        F.lit("Missing categories"),
        F.concat(F.lit("Owns "), F.array_join("species_owned", ", "), F.lit(" but never bought: "),
                 F.array_join("missing_categories", ", "), F.lit(".")),
        F.concat(F.lit("Recommend "), F.array_join("missing_categories", ", ")))

    elsewhere = shape(
        behavior.where(F.size("food_gaps") > 0), "FOOD_ELSEWHERE", F.lit("medium"),
        F.lit("Food likely bought elsewhere"),
        F.concat(F.lit("Owns "), F.array_join("species_owned", ", "), F.lit(" but has no "),
                 F.array_join("food_gaps", ", "), F.lit(" purchases.")),
        F.lit("Send a food trial / sample offer"))

    return replenish.unionByName(lapse).unionByName(cross).unionByName(gaps).unionByName(elsewhere)


# ---------------- real-time (app) ----------------

LIST_FIELDS = ("species_owned", "preference_tags", "unused_services", "missing_categories")


def behavior_from_row(row: dict) -> CustomerBehavior:
    """customer_behavior row (Spark Row dict or SQL-warehouse strings) -> validated metrics.
    Only the CustomerBehavior fields are kept, so no PII reaches the LLM."""
    data = {k: row.get(k) for k in CustomerBehavior.model_fields if row.get(k) is not None}
    for k in LIST_FIELDS:
        if isinstance(data.get(k), str):
            data[k] = json.loads(data[k])
    return CustomerBehavior.model_validate(data)


def insight_for(llm, metrics: dict | CustomerBehavior) -> BehaviorInsight:
    """One LLM call: metrics -> BehaviorInsight (persona, preference, behaviour, cross-sell, insight)."""
    m = metrics if isinstance(metrics, CustomerBehavior) else behavior_from_row(metrics)
    return llm.chat(PROMPTS["insight"], m.model_dump_json(), BehaviorInsight)
