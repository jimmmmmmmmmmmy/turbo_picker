# Turbo Meta Picker Architecture

```text
OpenDota public Turbo matches
  -> AWS S3 bronze CSV/Parquet
  -> Databricks Spark bronze/silver/gold Delta or Parquet tables
  -> MLflow logistic validation model
  -> exported gold app bundle
  -> AWS EC2 FastAPI app
  -> browser UI and test_project.py
```

The Databricks lakehouse is the project database/storage layer. The EC2 app serves from a read-only exported gold artifact bundle so prediction requests remain fast and do not depend on Databricks being online during grading.

The product is a Turbo quick-pick meta recommender, not a draft assistant.

