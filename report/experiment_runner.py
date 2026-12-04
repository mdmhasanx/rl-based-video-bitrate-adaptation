"""Run experiments using the existing training and evaluation functions."""

from copy import deepcopy
from pathlib import Path
import time

from train import train, load_model
from .evaluate import evaluate
from utils import save_json


def run_experiment(cfg, train_from_scratch=False):
    settings = deepcopy(cfg)

    print(
        f"\nExperiment: {settings['experiment_name']} | "
        f"Deadline: "
        f"{settings['environment']['deadline_seconds'] * 1000:g} ms",
        flush=True,
    )

    start = time.perf_counter()

    if train_from_scratch:
        model = train(settings)
        operation = "training"
    else:
        model = load_model(settings, checkpoint="best")
        operation = "loading"

    model_seconds = time.perf_counter() - start

    start = time.perf_counter()
    results = evaluate(model, settings)
    evaluation_seconds = time.perf_counter() - start

    runtime = {
        "experiment": settings["experiment_name"],
        "seed": model.project_seed,
        "deadline_ms": (
            settings["environment"]["deadline_seconds"] * 1000
        ),
        "operation": operation,
        "training_or_loading_seconds": model_seconds,
        "evaluation_seconds": evaluation_seconds,
        "total_seconds": model_seconds + evaluation_seconds,
        "checkpoint": model.project_checkpoint,
    }

    output = Path(results["output"])
    save_json(output / "runtime.json", runtime)

    print(
        f"{operation.capitalize()}: {model_seconds / 60:.2f} min | "
        f"Evaluation: {evaluation_seconds / 60:.2f} min",
        flush=True,
    )

    return {
        "model": model,
        "results": results,
        "runtime": runtime,
    }
