.PHONY: install fetch pipeline test api dashboard
install:
	pip install -e ".[dev,embeddings,dashboard]"
fetch:
	python scripts/fetch_snapshot.py
pipeline:
	python -m research_trends.pipeline
test:
	pytest -q
api:
	uvicorn research_trends.api:app --port 8000
dashboard:
	streamlit run app/streamlit_app.py
