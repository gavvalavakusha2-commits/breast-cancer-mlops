.PHONY: install train test run-app docker-build docker-run k8s-deploy k8s-clean

install:
	pip install -r requirements.txt
	pip install -e .

train:
	python src/train.py

test:
	pytest

run-app:
	streamlit run app/app.py

docker-build:
	docker build -t breast-cancer-predictor:latest .

docker-run:
	docker run -p 8501:8501 breast-cancer-predictor:latest

k8s-deploy:
	kubectl apply -f k8s/deployment.yaml
	kubectl apply -f k8s/service.yaml

k8s-clean:
	kubectl delete -f k8s/service.yaml
	kubectl delete -f k8s/deployment.yaml
