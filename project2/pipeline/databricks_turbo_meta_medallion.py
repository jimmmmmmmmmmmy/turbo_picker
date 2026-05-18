# Databricks notebook source
"""Databricks Spark medallion build for Turbo Meta Picker.

Configure the widgets below in Databricks, then run the notebook after uploading
the OpenDota public Turbo bronze file to S3.
"""

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T
from io import BytesIO
from urllib.parse import urlparse
import json
import pandas as pd
import requests

dbutils.widgets.text("bronze_input_uri", "s3://<bucket>/project2/bronze/opendota_public_turbo_matches.csv")
dbutils.widgets.text("observed_positions_uri", "")
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "turbo_meta_picker")
dbutils.widgets.text("prior_strength", "50.0")
dbutils.widgets.text("recent_days", "7")
dbutils.widgets.text("aws_secret_scope", "")
dbutils.widgets.text("aws_access_key_secret", "aws_access_key_id")
dbutils.widgets.text("aws_secret_key_secret", "aws_secret_access_key")
dbutils.widgets.text("aws_session_token_secret", "aws_session_token")

bronze_input_uri = dbutils.widgets.get("bronze_input_uri")
observed_positions_uri = dbutils.widgets.get("observed_positions_uri").strip()
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
prior_strength = float(dbutils.widgets.get("prior_strength"))
recent_days = int(dbutils.widgets.get("recent_days"))
table_prefix = f"{catalog}.{schema}"
aws_secret_scope = dbutils.widgets.get("aws_secret_scope").strip()

team_schema = T.ArrayType(T.IntegerType())

if aws_secret_scope and bronze_input_uri.startswith("s3://"):
    hconf = spark.sparkContext._jsc.hadoopConfiguration()
    hconf.set("fs.s3a.access.key", dbutils.secrets.get(aws_secret_scope, dbutils.widgets.get("aws_access_key_secret")))
    hconf.set("fs.s3a.secret.key", dbutils.secrets.get(aws_secret_scope, dbutils.widgets.get("aws_secret_key_secret")))
    try:
        session_token = dbutils.secrets.get(aws_secret_scope, dbutils.widgets.get("aws_session_token_secret"))
    except Exception:
        session_token = ""
    if session_token:
        hconf.set("fs.s3a.session.token", session_token)
        hconf.set("fs.s3a.aws.credentials.provider", "org.apache.hadoop.fs.s3a.TemporaryAWSCredentialsProvider")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

# COMMAND ----------

def read_tabular(uri: str):
    parsed_path = urlparse(uri).path.lower()
    normalized = uri.rstrip("/").lower()
    if uri.startswith("http://") or uri.startswith("https://"):
        if parsed_path.endswith(".json"):
            manifest_response = requests.get(uri, timeout=60)
            manifest_response.raise_for_status()
            manifest = manifest_response.json()
            if manifest.get("format") == "parquet_presigned_manifest":
                frames = []
                for path in manifest["paths"]:
                    response = requests.get(path, timeout=180)
                    response.raise_for_status()
                    frames.append(pd.read_parquet(BytesIO(response.content)))
                if not frames:
                    return spark.createDataFrame(pd.DataFrame())
                return spark.createDataFrame(pd.concat(frames, ignore_index=True))
        if parsed_path.endswith(".parquet"):
            response = requests.get(uri, timeout=180)
            response.raise_for_status()
            return spark.createDataFrame(pd.read_parquet(BytesIO(response.content)))
        return spark.createDataFrame(pd.read_csv(uri))
    if normalized.endswith(".csv") or normalized.endswith(".csv.gz"):
        return (
            spark.read.option("header", True)
            .option("escape", '"')
            .csv(uri)
        )
    return spark.read.parquet(uri)


raw = read_tabular(bronze_input_uri)

bronze = (
    raw.select(
        F.col("match_id").cast("long"),
        F.col("start_time").cast("long"),
        F.col("avg_rank_tier").cast("int"),
        F.lower(F.col("radiant_win").cast("string")).isin("true", "1").alias("radiant_win"),
        F.from_json("radiant_team", team_schema).alias("radiant_team"),
        F.from_json("dire_team", team_schema).alias("dire_team"),
        F.current_timestamp().alias("ingest_ts_utc"),
    )
    .dropDuplicates(["match_id"])
    .withColumn(
        "rank_band",
        F.when(F.col("avg_rank_tier").isNull(), F.lit("all"))
        .when(F.col("avg_rank_tier") < 30, F.lit("herald_guardian"))
        .when(F.col("avg_rank_tier") < 50, F.lit("crusader_archon"))
        .when(F.col("avg_rank_tier") < 70, F.lit("legend_ancient"))
        .otherwise(F.lit("divine_immortal")),
    )
    .withColumn("start_datetime_utc", F.to_timestamp(F.from_unixtime("start_time")))
)

bronze.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.bronze_opendota_public_turbo_matches")

# COMMAND ----------

silver_matches = bronze.where(
    (F.size(F.array_distinct("radiant_team")) == 5)
    & (F.size(F.array_distinct("dire_team")) == 5)
    & (F.size("radiant_team") == 5)
    & (F.size("dire_team") == 5)
)

team_structs = F.array(
    F.struct(
        F.lit("radiant").alias("side"),
        F.col("radiant_team").alias("hero_ids"),
        F.col("radiant_win").cast("int").alias("team_win"),
    ),
    F.struct(
        F.lit("dire").alias("side"),
        F.col("dire_team").alias("hero_ids"),
        (~F.col("radiant_win")).cast("int").alias("team_win"),
    ),
)

silver_teams = (
    silver_matches.withColumn("team", F.explode(team_structs))
    .select(
        "match_id",
        F.concat_ws(":", F.col("match_id").cast("string"), F.col("team.side")).alias("team_id"),
        "start_time",
        "start_datetime_utc",
        "avg_rank_tier",
        "rank_band",
        F.col("team.side").alias("side"),
        F.col("team.team_win").alias("team_win"),
        F.col("team.hero_ids").alias("hero_ids"),
    )
)

silver_heroes = silver_teams.select(
    "match_id",
    "team_id",
    "start_time",
    "rank_band",
    "side",
    "team_win",
    F.explode("hero_ids").alias("hero_id"),
)

left_pairs = silver_teams.select("*", F.posexplode("hero_ids").alias("pos_1", "hero_id_1"))
silver_pairs = (
    left_pairs.select("*", F.posexplode("hero_ids").alias("pos_2", "hero_id_2"))
    .where(F.col("pos_1") < F.col("pos_2"))
    .select(
        "match_id",
        "team_id",
        "start_time",
        "rank_band",
        "side",
        "team_win",
        F.least("hero_id_1", "hero_id_2").alias("hero_id_1"),
        F.greatest("hero_id_1", "hero_id_2").alias("hero_id_2"),
    )
)

silver_matches.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.silver_turbo_matches")
silver_teams.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.silver_turbo_team_matches")
silver_heroes.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.silver_turbo_hero_matches")
silver_pairs.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.silver_turbo_hero_pairs")

# COMMAND ----------

hero_eval = silver_heroes.unionByName(silver_heroes.withColumn("rank_band", F.lit("all")))
max_start = hero_eval.agg(F.max("start_time").alias("max_start")).collect()[0]["max_start"]
recent_cutoff = int(max_start) - recent_days * 24 * 60 * 60

hero_eval = hero_eval.withColumn("recent_match", (F.col("start_time") >= F.lit(recent_cutoff)).cast("int")).withColumn(
    "recent_win", F.col("recent_match") * F.col("team_win")
)

baseline = hero_eval.groupBy("rank_band").agg(
    F.count("*").alias("baseline_matches"),
    F.sum("team_win").alias("baseline_wins"),
).withColumn("baseline_win_rate", F.col("baseline_wins") / F.col("baseline_matches"))

hero_meta = (
    hero_eval.groupBy("rank_band", "hero_id")
    .agg(
        F.count("*").alias("matches"),
        F.sum("team_win").alias("wins"),
        F.sum("recent_match").alias("recent_matches"),
        F.sum("recent_win").alias("recent_wins"),
    )
    .join(baseline.select("rank_band", "baseline_win_rate"), "rank_band", "left")
    .withColumn("win_rate", F.col("wins") / F.col("matches"))
    .withColumn(
        "smoothed_win_rate",
        (F.col("wins") + F.lit(prior_strength) * F.col("baseline_win_rate"))
        / (F.col("matches") + F.lit(prior_strength)),
    )
    .withColumn(
        "recent_smoothed_win_rate",
        (F.col("recent_wins") + F.lit(prior_strength) * F.col("baseline_win_rate"))
        / (F.col("recent_matches") + F.lit(prior_strength)),
    )
    .withColumn("trend_pp", (F.col("recent_smoothed_win_rate") - F.col("smoothed_win_rate")) * F.lit(100.0))
    .withColumn(
        "confidence",
        F.when(F.col("matches") >= 500, F.lit("high"))
        .when(F.col("matches") >= 150, F.lit("medium"))
        .when(F.col("matches") >= 50, F.lit("low"))
        .otherwise(F.lit("thin")),
    )
)

pair_eval = silver_pairs.unionByName(silver_pairs.withColumn("rank_band", F.lit("all")))
pair_meta = (
    pair_eval.groupBy("rank_band", "hero_id_1", "hero_id_2")
    .agg(F.count("*").alias("pair_matches"), F.sum("team_win").alias("pair_wins"))
    .join(baseline.select("rank_band", "baseline_win_rate"), "rank_band", "left")
    .withColumn("pair_win_rate", F.col("pair_wins") / F.col("pair_matches"))
    .withColumn(
        "smoothed_pair_win_rate",
        (F.col("pair_wins") + F.lit(prior_strength) * F.col("baseline_win_rate"))
        / (F.col("pair_matches") + F.lit(prior_strength)),
    )
)

hero_1 = hero_meta.select(
    "rank_band", F.col("hero_id").alias("hero_id_1"), F.col("smoothed_win_rate").alias("hero_1_win_rate")
)
hero_2 = hero_meta.select(
    "rank_band", F.col("hero_id").alias("hero_id_2"), F.col("smoothed_win_rate").alias("hero_2_win_rate")
)
pair_meta = (
    pair_meta.join(hero_1, ["rank_band", "hero_id_1"], "left")
    .join(hero_2, ["rank_band", "hero_id_2"], "left")
    .withColumn("expected_pair_baseline", (F.col("hero_1_win_rate") + F.col("hero_2_win_rate")) / F.lit(2.0))
    .withColumn("synergy_delta_pp", (F.col("smoothed_pair_win_rate") - F.col("expected_pair_baseline")) * F.lit(100.0))
)

hero_meta.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.gold_hero_meta")
pair_meta.write.format("delta").mode("overwrite").saveAsTable(f"{table_prefix}.gold_hero_pair_synergy")

# COMMAND ----------

if observed_positions_uri:
    observed_raw = read_tabular(observed_positions_uri)

    observed_positions = (
        observed_raw.select(
            F.col("match_id").cast("long"),
            F.col("start_time").cast("long"),
            F.col("rank_band").cast("string"),
            F.col("hero_id").cast("int"),
            F.col("team_win").cast("int"),
            F.col("lane").cast("string"),
            F.col("role").cast("string"),
            F.col("role_basic").cast("string"),
            F.col("position").cast("string"),
            F.col("lane_style").cast("string"),
            F.col("source").cast("string"),
            F.current_timestamp().alias("ingest_ts_utc"),
        )
        .where(F.col("match_id").isNotNull() & F.col("hero_id").isNotNull() & F.col("lane_style").isNotNull())
        .dropDuplicates(["match_id", "hero_id", "lane_style"])
    )
    observed_positions.write.format("delta").mode("overwrite").saveAsTable(
        f"{table_prefix}.bronze_stratz_observed_positions"
    )

    observed_eval = observed_positions.select(
        "match_id",
        "start_time",
        "rank_band",
        "hero_id",
        "team_win",
        "lane_style",
    ).unionByName(
        observed_positions.select(
            "match_id",
            "start_time",
            F.lit("all").alias("rank_band"),
            "hero_id",
            "team_win",
            "lane_style",
        )
    )

    style_baseline = (
        observed_eval.groupBy("rank_band", "lane_style")
        .agg(
            F.count("*").alias("style_rows"),
            F.sum("team_win").alias("style_wins"),
        )
        .withColumn("style_baseline_win_rate", F.col("style_wins") / F.col("style_rows"))
    )
    total_by_band_hero = observed_eval.groupBy("rank_band", "hero_id").agg(
        F.count("*").alias("hero_observed_rows")
    )
    observed_fit = (
        observed_eval.groupBy("rank_band", "hero_id", "lane_style")
        .agg(
            F.count("*").alias("observed_matches"),
            F.sum("team_win").alias("observed_wins"),
        )
        .join(style_baseline.select("rank_band", "lane_style", "style_baseline_win_rate"), ["rank_band", "lane_style"])
        .join(total_by_band_hero, ["rank_band", "hero_id"])
        .withColumn("observed_win_rate", F.col("observed_wins") / F.col("observed_matches"))
        .withColumn(
            "observed_smoothed_win_rate",
            (F.col("observed_wins") + F.lit(prior_strength) * F.col("style_baseline_win_rate"))
            / (F.col("observed_matches") + F.lit(prior_strength)),
        )
        .withColumn("observed_pick_share", F.col("observed_matches") / F.col("hero_observed_rows"))
        .withColumn(
            "observed_position_delta_pp",
            (F.col("observed_smoothed_win_rate") - F.col("style_baseline_win_rate")) * F.lit(100.0),
        )
        .withColumn(
            "lane_style_confidence",
            F.when(F.col("observed_matches") >= 250, F.lit("high"))
            .when(F.col("observed_matches") >= 100, F.lit("medium"))
            .when(F.col("observed_matches") >= 40, F.lit("low"))
            .otherwise(F.lit("thin")),
        )
    )
    observed_fit.write.format("delta").mode("overwrite").saveAsTable(
        f"{table_prefix}.gold_observed_position_fit"
    )
else:
    print("observed_positions_uri not provided; skipping STRATZ observed-position tables.")

# COMMAND ----------

for table in [
    "bronze_opendota_public_turbo_matches",
    "silver_turbo_matches",
    "silver_turbo_team_matches",
    "silver_turbo_hero_matches",
    "silver_turbo_hero_pairs",
    "gold_hero_meta",
    "gold_hero_pair_synergy",
]:
    count = spark.table(f"{table_prefix}.{table}").count()
    print(f"{table}: {count:,}")

if observed_positions_uri:
    for table in [
        "bronze_stratz_observed_positions",
        "gold_observed_position_fit",
    ]:
        count = spark.table(f"{table_prefix}.{table}").count()
        print(f"{table}: {count:,}")
