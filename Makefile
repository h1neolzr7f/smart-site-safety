.PHONY: serve test audit bench docker-up clean

serve:
	streamlit run app.py

test:
	pytest -q

audit:
	python3 -m safety_engine.cli audit-dataset

bench:
	python3 -m safety_engine.cli bench

docker-up:
	docker build -t smart-site-safety . && docker run --rm -p 127.0.0.1:8501:8501 smart-site-safety

clean:
	rm -rf .pytest_cache __pycache__
