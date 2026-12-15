"""Utilities: settings, bronze reads, table writes, the LLM client, and the
SQL-warehouse / volume helpers the Databricks App uses. No agent logic lives here."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import yaml

try:
    from pyspark.sql import DataFrame, functions as F
except ImportError:  # Databricks App: no Spark - only the LLM / SQL-warehouse helpers are used
    DataFrame = F = None

log = logging.getLogger("profiling")

SETTINGS_PATH = Path(__file__).resolve().parent.parent / "settings.yaml"


# ---------------- settings ----------------

def load_settings(path: str | Path | None = None) -> dict:
    with open(path or SETTINGS_PATH) as f:
        return yaml.safe_load(f)


def source_fqn(settings: dict) -> str:
    s = settings["source"]
    return f"{s['catalog']}.{s['schema']}"


def target_fqn(settings: dict) -> str:
    t = settings["target"]
    return f"{t['catalog']}.{t['schema']}"


# ---------------- bronze reads ----------------

def pet_profiles(spark, src: str) -> DataFrame:
    """Active pets (customer_pet_master) + breed size from pods_breeds."""
    breeds = spark.table(f"{src}.pods_breeds").select(
        F.col("Breed_Id").cast("int").alias("PET_BREED_ID"), F.col("Size").alias("BREED_SIZE_CD"))
    return (spark.table(f"{src}.customer_pet_master")
            .where(F.coalesce(F.col("PET_DECEASED_IND"), F.lit(0)) != 1)
            .join(breeds, "PET_BREED_ID", "left"))


def pet_photos(spark, src: str) -> DataFrame:
    """Best photo per pet (PET_PROFILE / PET_GALLERY, active only)."""
    return (spark.table(f"{src}.pods_photo")
            .where(F.col("active_flag") & F.col("pet_id").isNotNull()
                   & F.col("photo_type").isin("PET_PROFILE", "PET_GALLERY"))
            .groupBy("pet_id")
            .agg(F.max_by("photo_url", F.col("primary_flag").cast("int")).alias("photo_url")))


# ---------------- table writes ----------------

def save_table(spark, target: str, df: DataFrame, name: str, mode: str = "overwrite") -> DataFrame:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {target}")
    w = df.withColumn("_generated_ts", F.current_timestamp()).write.mode(mode)
    w = w.option("overwriteSchema", "true") if mode == "overwrite" else w.option("mergeSchema", "true")
    w.saveAsTable(f"{target}.{name}")
    return spark.table(f"{target}.{name}")


def read_table_if_exists(spark, target: str, name: str) -> DataFrame | None:
    fqn = f"{target}.{name}"
    return spark.table(fqn) if spark.catalog.tableExists(fqn) else None


# ---------------- LLM client ----------------

class LLMUnavailable(RuntimeError):
    """No endpoint/token could be resolved - callers fall back to rule-based output."""


class LLMBlocked(RuntimeError):
    """An AI Gateway guardrail (e.g. PII/safety) blocked the request or response."""


def _secret(scope, key):
    try:
        from databricks.sdk.runtime import dbutils
        return dbutils.secrets.get(scope, key)
    except Exception:
        return None


def _databricks_credentials(cfg: dict) -> tuple[str, str, str]:
    """Return (base_url, token, source_label). Token lookup: env var, secret, sdk/notebook context."""
    host = cfg.get("host") or os.environ.get("DATABRICKS_HOST")
    token = os.environ.get("DATABRICKS_TOKEN")
    source = "env:DATABRICKS_TOKEN" if token else None
    if not token:
        token = _secret(cfg.get("token_secret_scope"), cfg.get("token_secret_key"))
        if token:
            source = "secret"
    if not host or not token:  # databricks-sdk unified auth: fills the gap (host or token)
        try:
            from databricks.sdk import WorkspaceClient
            w = WorkspaceClient()
            host = host or w.config.host
            if not token:
                header = w.config.authenticate().get("Authorization", "")
                if header.startswith("Bearer "):
                    token, source = header[len("Bearer "):], f"sdk:{w.config.auth_type}"
        except Exception:
            pass
    if not (host and token):
        raise LLMUnavailable(f"Could not resolve Databricks host/token (host found: {bool(host)})")
    if not host.startswith("http"):
        host = f"https://{host}"
    return f"{host.rstrip('/')}/serving-endpoints", token, source or "unknown"


def _parse_json(content) -> dict:
    if isinstance(content, list):  # some endpoints return content parts
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    text = (content or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)  # tolerate ```json fences or leading prose
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Model did not return JSON: {text[:200]!r}")


class LLMClient:
    """OpenAI-compatible client for the Databricks serving endpoint.

    chat(system, user, model_cls) returns a validated pydantic model; vision(...) is the
    same with an image URL. Failures raise - callers decide how to fall back.
    """

    def __init__(self, settings: dict):
        self.cfg = settings["llm"]
        self._client = None
        self._created_at = 0.0
        self._json_mode = True
        self.auth_source = "none"
        try:
            self._connect()
        except LLMUnavailable as e:
            log.warning("%s - running offline (rule-based only).", e)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def _connect(self) -> None:
        from openai import OpenAI  # lazy so offline mode needs no package
        base_url, token, source = _databricks_credentials(self.cfg["databricks"] or {})
        self._client = OpenAI(api_key=token, base_url=base_url,
                              max_retries=self.cfg.get("max_retries", 3), timeout=self.cfg.get("timeout_s", 60))
        self._created_at = time.monotonic()
        self.auth_source = source
        log.info("LLM client ready: auth=%s base_url=%s", source, base_url)

    def _get_client(self):
        if self._client is None:
            raise LLMUnavailable("LLM client is not configured")
        refresh_s = self.cfg.get("token_refresh_minutes", 30) * 60
        if time.monotonic() - self._created_at > refresh_s:
            self._connect()  # re-resolve the token before it expires
        return self._client

    def chat(self, system: str, user: str, model_cls, image_url: str | None = None, vision: bool = False):
        """One call; the JSON response is validated into `model_cls` (a pydantic model)."""
        from openai import BadRequestError
        from pydantic import ValidationError

        content = user if not image_url else [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
        kwargs = dict(model=self.cfg["vision_model"] if vision else self.cfg["chat_model"],
                      temperature=self.cfg.get("temperature", 0.2),
                      messages=[{"role": "system", "content": system + " Respond with a single valid json object only."},
                                {"role": "user", "content": content}])
        if self._json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._get_client().chat.completions.create(**kwargs)
        except BadRequestError as e:
            body = getattr(e, "body", None)
            reason = json.loads(body["message"]) if isinstance(body, dict) and "guardrail" in str(body) else None
            if isinstance(reason, dict) and "guardrail" in str(reason.get("finishReason", "")):
                raise LLMBlocked(str(reason.get("finishReason"))) from None
            if "response_format" not in kwargs or "json_object" not in str(e).lower():
                raise
            log.info("Endpoint does not support json_object response_format; using prompt-only JSON.")
            self._json_mode = False
            kwargs.pop("response_format")
            resp = self._get_client().chat.completions.create(**kwargs)
        parsed = _parse_json(resp.choices[0].message.content)
        try:
            return model_cls.model_validate(parsed)
        except ValidationError as e:
            raise ValueError(f"LLM response failed validation for {model_cls.__name__}: {e}") from None

    def vision(self, system: str, user: str, image_url: str, model_cls):
        return self.chat(system, user, model_cls, image_url=image_url, vision=True)


# ---------------- volume image helpers ----------------

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def list_volume_images(dir_path: str) -> list[str]:
    """Image files in a volume directory (non-recursive, sorted)."""
    return [str(Path(dir_path) / f) for f in sorted(os.listdir(dir_path))
            if f.lower().endswith(IMAGE_EXTENSIONS)]


def mime_type(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()
    return {"png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")


def bytes_to_data_url(data: bytes, mime: str) -> str:
    """Image bytes -> base64 data URL. The serving endpoint accepts data URLs - unlike
    the bronze photo URLs, which are placeholder hosts it cannot download."""
    import base64

    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def image_to_data_url(path: str) -> str:
    """Read an image from a volume path and return it as a base64 data URL."""
    with open(path, "rb") as f:
        return bytes_to_data_url(f.read(), mime_type(path))


def delete_volume_file(path: str) -> None:
    """Remove a file from a volume (FUSE path)."""
    os.remove(path)


# ---------------- Databricks App helpers (no Spark: SQL warehouse + Files API) ----------------

def sql_query(warehouse_id: str, statement: str, params: dict | None = None) -> list[dict]:
    """Run a parameterized statement on a SQL warehouse; returns rows as dicts of strings.
    Values are always bound as named parameters (:name) - never formatted into the SQL."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.sql import StatementParameterListItem, StatementState

    w = WorkspaceClient()
    resp = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id, statement=statement, wait_timeout="50s",
        parameters=[StatementParameterListItem(name=k, value=None if v is None else str(v))
                    for k, v in (params or {}).items()])
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(1)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"SQL failed: {resp.status.error.message if resp.status.error else resp.status.state}")
    if not resp.manifest or not resp.manifest.schema.columns:
        return []
    cols = [c.name for c in resp.manifest.schema.columns]
    return [dict(zip(cols, row)) for row in (resp.result.data_array or [])]


def upload_to_volume(path: str, data: bytes) -> None:
    """Write a file to a UC volume through the Files API (works without a FUSE mount)."""
    import io

    from databricks.sdk import WorkspaceClient

    WorkspaceClient().files.upload(path, io.BytesIO(data), overwrite=True)
