from __future__ import annotations

import argparse
import json
import sqlite3

from src.load_data import load_jobs
from src.utils import ensure_parent, load_config, project_path


def initialize_database(config: dict) -> None:
    database_path = ensure_parent(config["database"]["path"])
    schema_path = project_path("sql/schema.sql")
    jobs, _, _ = load_jobs(config)
    with sqlite3.connect(database_path) as connection:
        connection.executescript(schema_path.read_text(encoding="utf-8"))
        jobs[["job_id", "title", "description", "category", "salary", "location", "skills", "experience"]].to_sql(
            "jobs", connection, if_exists="replace", index=False)
    print(f"Initialized {database_path} with {len(jobs)} jobs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the SQLite analytics database.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--init", action="store_true", help="Create schema and load jobs.")
    args = parser.parse_args()
    if args.init:
        initialize_database(load_config(args.config))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

