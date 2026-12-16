.PHONY: test demo benchmark eval-hc3 train-baseline

test:
	PYTHONPATH=src python -m pytest -q

demo:
	PYTHONPATH=src python -m aidetect.cli examples/sample_ai_like.txt

benchmark:
	PYTHONPATH=src python scripts/benchmark.py --markdown docs/BENCHMARK.md

eval-hc3:
	PYTHONPATH=src python scripts/evaluate_hc3.py --markdown docs/HC3_EVALUATION.md

train-baseline:
	python scripts/train_baseline.py --markdown docs/BASELINE_HC3.md
