CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT, title TEXT, description TEXT, category TEXT,
  salary TEXT, location TEXT, skills TEXT, experience TEXT
);
CREATE TABLE IF NOT EXISTS model_predictions (
  prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, input_text TEXT,
  predicted_category TEXT, confidence REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS evaluation_metrics (
  metric_id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT, metric_name TEXT,
  metric_value REAL, evaluated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

