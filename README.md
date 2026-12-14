# MediFlow AI V3.0 | Thesis Research Edition
Independent educational research software. No clinical decisions or actual patient data in the web application. This is not an awarded or completed graduation thesis.

## Deploy a separate demo on Render
1. Extract the ZIP. Upload all contents at repository root to a new GitHub repository `mediflow-thesis-v3` (keep V2).
2. Create a Python Web Service on Render, branch main, root directory empty, free plan if available. Set PYTHON_VERSION=3.11.11 and OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
3. Build: `pip install -r requirements.txt && python research.py --synthetic && python -m unittest -v test_app`
4. Start: `gunicorn --workers 1 --bind 0.0.0.0:$PORT app:app`
5. Health check `/health`. Visit `/` and verify dashboard and demo cases. HTML is served at root, not a Flask template. No external AI API required. Render free filesystem is ephemeral; browser sessions expire after one day; no accounts or production security.

## Local use
Python 3.11 virtual environment recommended. Install requirements, run `python research.py --synthetic`, then `python app.py`. Visit http://localhost:5000. Run `python -m unittest -v test_app` to reproduce API tests. Do not open HTML directly. `synthetic-results.json` is a snapshot of the completed experiment; a fresh deployment regenerates `metrics.json` and `model.joblib`. Never load untrusted joblib files.

## Real-data experiments (local only)
Download from https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008 ; extract diabetic_data.csv and the accompanying ID mappings. Verify file provenance and license, check disposition codes and data dictionary against the protocol. Run `python research.py --csv /path/to/diabetic_data.csv --output real-results`. Keep raw records and the resulting model local; public demo defaults to synthetic. This branch has not been executed on actual UCI data due to network restrictions. Aggregate reports are generated in real-results/metrics.json; never publish patient identifiers. If local research dashboard is desired, train into a separate local copy of the project directory, not the public repo. 

## Research and implementation
See RESEARCH_PROTOCOL.md. Candidate models use fixed hyperparameters; their 0.5 threshold metrics are for comparison. Selected model is calibrated and threshold-tuned on separate groups. Global permutation importance and local median perturbations are not SHAP or causal. No external or temporal validation; subgroup audit is descriptive only. API uses WSGI, SQLite, random bearer-cookie demo isolation, SameSite and JSON request restrictions. This is not authentication or a complete security solution. No personal names or clinical notes are collected. Free hosting can reset cases and the demo is not designed for high traffic. 

## Verification
Local synthetic training, two automated test suites (multiple assertions covering CRUD, session isolation, export, prediction, invalid input, split counts and health), and JavaScript syntax checks passed. Browser interactions, exact Render Python 3.11 environment, deployment, actual UCI training and clinical validation remain unverified. See test-results.txt and synthetic-results.json for evidence.
