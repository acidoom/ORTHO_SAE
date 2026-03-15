.PHONY: dataset extract train analyze classify dashboard all clean

dataset:
	python scripts/01_build_dataset.py

extract:
	python scripts/02_extract_activations.py

train:
	python scripts/03_train_sae.py

analyze:
	python scripts/04_analyze_features.py

classify:
	python scripts/05_train_classifier.py

dashboard:
	streamlit run scripts/06_dashboard.py

all: dataset extract train analyze classify

clean:
	rm -rf outputs/models/* outputs/features/* outputs/figures/*
