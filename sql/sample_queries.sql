-- Job count and category distribution
SELECT category, COUNT(*) AS job_count FROM jobs GROUP BY category ORDER BY job_count DESC;
-- Salary distribution (stored as source text; parse numeric salary in a production ETL step)
SELECT category, salary, COUNT(*) AS job_count FROM jobs WHERE salary IS NOT NULL AND salary <> '' GROUP BY category, salary;
-- Top locations
SELECT location, COUNT(*) AS job_count FROM jobs GROUP BY location ORDER BY job_count DESC LIMIT 10;
-- Missing values per selected column
SELECT SUM(title IS NULL OR title='') AS missing_title, SUM(description IS NULL OR description='') AS missing_description,
       SUM(category IS NULL OR category='') AS missing_category, SUM(location IS NULL OR location='') AS missing_location FROM jobs;
-- Prediction count and average confidence by predicted category
SELECT predicted_category, COUNT(*) AS prediction_count, AVG(confidence) AS average_confidence
FROM model_predictions GROUP BY predicted_category ORDER BY prediction_count DESC;

