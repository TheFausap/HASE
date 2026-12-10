"""End-to-end tests for S2D Guidance-Harness Evolution & Protocol Controls (§4.2.1, Appendix A & G)."""

from hase.cli import make_demo_scripted_s2d_policy
from hase.orchestrator import HASEConfig, HASEOrchestrator
from hase.tasks.text_classification import TextClassificationTask


def test_s2d_splits_and_leakage_isolation() -> None:
    task = TextClassificationTask(seed=42)
    assert len(task.label_set) == 22
    assert len(task.train_data) == 200
    assert len(task.val_data) == 50
    assert len(task.test_data) == 212

    # Ensure zero test-set instances are injected into ClassificationTools.knowledge_base
    inst, err = task._instantiate_tools(task.initial_harness())
    assert err is None and inst is not None
    kb_texts = {x["text"] for x in inst.knowledge_base}
    test_texts = {x["text"] for x in task.test_data}
    assert len(kb_texts & test_texts) == 0


def test_s2d_discounted_attempts_and_guidance_evolution() -> None:
    task = TextClassificationTask(seed=42)
    policy = make_demo_scripted_s2d_policy()

    init_test = task.evaluate_test_accuracy(task.initial_harness(), policy, limit=80)

    orch = HASEOrchestrator(
        task=task,
        policy=policy,
        config=HASEConfig(
            num_phases=2,
            epochs_per_phase=1,
            prompts_per_epoch=3,
            group_size=2,
            max_turns=5,
        ),
    )
    result = orch.run()

    # Phase 0 should shortlist positive-PoC tool edit and commit `classification_tools.py`
    assert "classification_tools.py" in result.phase_metrics[0].committed_guidance
    assert "TfidfVectorizer" in result.final_harness.files["classification_tools.py"]

    final_test = task.evaluate_test_accuracy(result.final_harness, policy, limit=80)
    # Naive recency-only retrieval gets <15% accuracy; evolved TF-IDF guidance harness jumps dramatically!
    assert init_test["accuracy"] < 0.20
    assert final_test["accuracy"] > init_test["accuracy"] + 0.50
