"""Start the planned training if its day has come. The CI runs it every day
(.github/workflows/schedule.yml): the frequency an Administrator chose is in the registry, so
changing it does not change the CI.

It starts the same workflow as the admin page's button, for both models: each result becomes a
Candidate, nothing is published.

Usage: uv run scripts/scheduled_training.py
  needs GITHUB_TOKEN (permissions Contents and Actions, read and write)
"""

import os

import registry as registries
import trainings
from paths import MODEL_NAMES


def run_if_due() -> None:
    registry = registries.fetch()
    frequency, planned = registry.schedule.frequency, registry.schedule.next_training
    if not registries.training_due(registry):
        print(f"No training today. Frequency: {frequency}, next training: {planned or 'none'}")
        return
    # In this order, a training that could not be started keeps its date: it is tried again the next day.
    # If GitHub started it without confirming, or refuses the new date, the next day repeats it: extra
    # Candidates, rather than no training for a month.
    trainings.start(list(MODEL_NAMES))
    registry = registries.update(registries.plan_next_training, f"Start the training planned on {planned}")
    print(f"Training planned on {planned} started. Next training: {registry.schedule.next_training or 'none'}")


def main() -> None:
    os.environ.setdefault("MODEL_REGISTRY", registries.DEFAULT_REPOSITORY)
    try:
        run_if_due()
    except (registries.RegistryError, trainings.TrainingError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
