# Submission Notes (DSAP Final Project)

## Project
Title: Predicting Student Exam Success with Interpretable Machine Learning  
Repository: student-performance-project

## How to run (fresh environment)
1) Create environment (conda):
   - conda env create -f environment.yml
   - conda activate student-performance-project
   (Alternative: pip install -r requirements.txt)

2) Run tests:
   - pytest -q

3) Run full pipeline:
   - python main.py

## Expected outputs
Running `python main.py` regenerates:
- results/metrics/ (classification + regression CSV metrics)
- results/figures/ (EDA + evaluation plots)

Note: Generated outputs are intentionally not tracked by git (see `.gitignore`).

## Deliverables included in repository
- Source code: main.py, src/student_performance/
- Unit tests: tests/
- Dataset: data/StudentsPerformance_clean.csv
- Report PDF: project_report.pdf
- AI usage disclosure: AI_USAGE.md
