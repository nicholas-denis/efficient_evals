from pathlib import Path

from prime_bench.mmlu_inspect import build_mmlu_task, load_mmlu_dataset

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mmlu_fixture.jsonl"


def test_load_mmlu_fixture_dataset_filters_and_limits_samples():
    dataset = load_mmlu_dataset(fixture_path=FIXTURE_PATH, subject="biology", limit=2)

    assert len(dataset) == 2
    assert dataset[0].metadata["subject"] == "biology"
    assert dataset[0].target == "B"
    assert dataset[0].choices[0] == "Nucleus"


def test_build_mmlu_task_uses_multiple_choice_solver():
    task = build_mmlu_task(fixture_path=FIXTURE_PATH, limit=2)

    assert task.dataset is not None
    assert len(task.dataset) == 2
    assert task.solver is not None
    assert task.scorer is not None


def test_load_mmlu_fixture_dataset_supports_full_fixture_range():
    dataset = load_mmlu_dataset(fixture_path=FIXTURE_PATH)

    assert len(dataset) == 20
    assert {sample.metadata["subject"] for sample in dataset} == {"biology", "computer_science"}
