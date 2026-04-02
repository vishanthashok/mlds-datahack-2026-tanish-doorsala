# DataHack2026 - VTR Consulting

Post-hackathon summary of our project analyzing music streaming and user engagement data.

## Team Information

* **Team Name:** VTR Consulting
* **Team Number:** Team 13
* **Members:** Vishanth, Tanish, Rohan

## Project Overview

* Predict **user skip behavior** on streaming sessions (Task 1).
* Identify **at-risk users** for promotions based on CLV and engagement (Task 2).

## Our Approach

* Cleaned and explored `streaming_sessions_train.csv`, `users_train.csv`, and `tracks.csv`.
* Engineered features capturing user behavior, session patterns, and track metadata.
* Built predictive models:

  * **Task 1:** Random Forest and Gradient Boosting for skip prediction.
  * **Task 2:** Logistic Regression and XGBoost for promotion selection under constraints.
* Generated final predictions for holdout datasets.

## Contributions & Learnings

* Designed feature pipelines for sequential session and user-level data.
* Tuned models to optimize skip prediction accuracy and promotion selection.
* Developed reproducible scripts for preprocessing, modeling, and submission generation.
* Learned strategies for handling class imbalance, sequential data, and feature engineering.

## Results

* Task 1: [86.71%] accuracy on skip prediction.
* Task 2: Selected 125 users for promotion while respecting constraints.
* Insights: Sequential patterns and user engagement metrics are key for prediction.

## File Structure

* `data/` – Original and processed datasets.
* `code/` – Scripts and notebooks for preprocessing, modeling, and analysis.
* `submission/` – Final CSV predictions and presentation slides.
* `README.md` – Project summary and documentation.

## Next Steps

* Explore deep learning for session sequence modeling.
* Incorporate audio features for richer user behavior modeling.
* Further optimize promotion strategy with more advanced risk modeling.
