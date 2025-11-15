.PHONY: setup train-lightgbm train-nn train-pc evaluate

setup:
	pip install -r requirements.txt

train-lightgbm:
	python -m credit_risk_pgm.cli.train_lightgbm

train-nn:
	python -m credit_risk_pgm.cli.train_nn

train-pc:
	python -m credit_risk_pgm.cli.train_pc

evaluate:
	python -m credit_risk_pgm.cli.evaluate_all
