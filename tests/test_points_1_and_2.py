"""Unit tests for Point 1 (Semantic `judge_rubric` + Held-Out Replay Validation)
and Point 2 (Live PyTorch `NeuralPolicyAdapter` + Zero-Copy PyTorch LoRA GRPO PEFT Exporter)."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from safetensors.torch import load_file as load_safetensors

from hase.agent.lora_trainer import LoRAGRPOTrainer, disable_lora
from hase.agent.neural_head import NeuralPolicyAdapter
from hase.agent.repl import BrainstormREPL
from hase.agent.store import BrainstormMismatch, EpisodeRecord, HASEBrainstormStore, LoggedTrajectory
from hase.backends.scripted import ScriptedPolicyBackend


def test_semantic_judge_rubric_and_caching(tmp_path: Path) -> None:
    calls = {"n": 0}

    def mock_judge(messages: list[dict[str, str]], _state: dict[str, Any]) -> str:
        calls["n"] += 1
        user_blob = messages[-1]["content"]
        if "missing latency" in user_blob.lower() or "vague handwaving" in user_blob.lower():
            return '{"score": 0.20, "reasons": ["Missing latency budget"]}'
        return '{"score": 0.88, "reasons": ["Includes concrete us latency and CRC recovery"]}'

    pol = ScriptedPolicyBackend(responder=mock_judge)
    store = HASEBrainstormStore(tmp_path, judge_policy=pol)

    semantic_critic = '''\
RUBRIC = "Must state worst-case interrupt latency in microseconds and CRC brownout recovery."

def score_response(query: str, response: str, memories: list[dict]) -> dict:
    if not (response or "").strip():
        return {"score": 0.0, "reasons": ["Empty"]}
    return judge_rubric(RUBRIC, query, response, memories)
'''
    h = store.load_harness().apply_patch({"critic.py": semantic_critic})

    s_bad, r_bad, err1 = store.run_critic("MCU log", "Vague handwaving design", harness=h)
    assert err1 is None and abs(s_bad - 0.20) < 1e-4
    assert "Missing latency" in r_bad[0]

    # Second identical call hits content-addressed SHA-256 cache without invoking LLM again!
    prev_calls = calls["n"]
    s_bad_cached, _, _ = store.run_critic("MCU log", "Vague handwaving design", harness=h)
    assert s_bad_cached == s_bad
    assert calls["n"] == prev_calls

    s_good, _, err2 = store.run_critic("MCU log", "12 us ISR + CRC-16 recovery", harness=h)
    assert err2 is None and abs(s_good - 0.88) < 1e-4


def test_held_out_replay_validation_splits_queries(tmp_path: Path) -> None:
    seen_replay_queries: list[str] = []

    def responder(messages: list[dict[str, str]], _state: dict[str, Any]) -> str:
        sys_txt = messages[0]["content"]
        usr_txt = messages[-1]["content"]
        seen_replay_queries.append(usr_txt)
        # Reward candidate prompt that includes 'LATENCY_GUARD'
        if "LATENCY_GUARD" in sys_txt:
            return (
                "- Concrete 15 us ISR budget, trade-off analysis, and CRC failure mode recovery "
                + " ".join(["with deterministic static SRAM bounds and sector wear rotation"] * 8)
            )
        return "Short vague note."

    pol = ScriptedPolicyBackend(responder=responder)
    repl = BrainstormREPL(
        workspace_root=tmp_path, policy=pol, console=Console(file=StringIO())
    )
    # Seed 3 distinct historical queries: query #0 becomes challenge, queries #1 & #2 become held-out validation!
    for idx, q in enumerate(["Query_Challenge_0", "Query_HeldOut_1", "Query_HeldOut_2"]):
        repl.store.add_episode(
            EpisodeRecord(
                episode_id=f"ep_{idx}",
                session_id="s0",
                query=q,
                response="old",
                action_trace=["reply"],
                proxy_score=0.4,
            )
        )

    challenge_q, val_qs = repl.evolver._split_challenge_and_validation_queries()
    assert challenge_q == "Query_Challenge_0"
    assert val_qs == ["Query_HeldOut_1", "Query_HeldOut_2"]

    base_h = repl.store.load_harness()
    improved_h = base_h.apply_patch(
        {"prompt.md": base_h.files["prompt.md"] + "\n- Enforce LATENCY_GUARD trade-off & failure mode checks.\n"}
    )
    v0, rep0, _ = repl.evolver.evaluate_guidance_validation(base_h, run_replay=True)
    v1, rep1, _ = repl.evolver.evaluate_guidance_validation(improved_h, run_replay=True)
    assert rep1 > rep0 + 0.25
    assert v1 > v0 + 0.10


def test_live_pytorch_neural_policy_head_learns_preferences(tmp_path: Path) -> None:
    torch.manual_seed(7)
    store = HASEBrainstormStore(tmp_path)

    good_txt = "- Lock-free 16 KB ring buffer with 8.5 us ISR latency, trade-off table, and CRC-16 failure mode recovery."
    bad_txt = "Leverage AI synergy cloud blockchain paradigm shift!"

    store.add_episode(
        EpisodeRecord("e1", "s1", "Embedded ring buffer", good_txt, ["reply"], 0.9, oracle_score=1.0, lens="Failure-Mode & Stress-Test")
    )
    store.add_episode(
        EpisodeRecord("e2", "s1", "Embedded ring buffer", bad_txt, ["reply"], 0.8, oracle_score=0.0, lens="Pragmatic & Minimalist")
    )
    store.add_mismatch(
        BrainstormMismatch(
            case_id="M_001",
            kind="pairwise_inversion",
            query="Embedded ring buffer",
            response=bad_txt,
            better_response=good_txt,
            user_critique="Prefer concrete us latency over buzzwords",
            proxy_score_at_detection=0.85,
            oracle_score=0.0,
        )
    )

    adapter = NeuralPolicyAdapter(store, lr=5e-3)
    stats = adapter.train_from_store(epochs=30)
    assert stats["updated"] is True
    assert stats["final_loss"] < stats["init_loss"]
    assert store.neural_head_file.exists()

    # Reload from disk and verify V_φ strongly prefers `good_txt` over `bad_txt`
    reloaded = NeuralPolicyAdapter(store)
    assert reloaded.is_trained
    v_good = reloaded.score_candidate("Embedded ring buffer", good_txt, "Failure-Mode & Stress-Test")
    v_bad = reloaded.score_candidate("Embedded ring buffer", bad_txt, "Pragmatic & Minimalist")
    assert v_good > v_bad + 0.40


def test_zero_copy_lora_grpo_trainer_and_peft_safetensors_export(tmp_path: Path) -> None:
    torch.manual_seed(42)
    store = HASEBrainstormStore(tmp_path)

    prompt_msgs = [{"role": "system", "content": "Brainstorm"}, {"role": "user", "content": "Design cache"}]
    good_ans = "Segmented LRU with 50 us p99 latency."
    bad_ans = "Generic cloud buzzword soup."

    store.add_trajectory(
        LoggedTrajectory(
            episode_id="t_good",
            group_id="grp_1",
            session_id="s1",
            query="Design cache",
            lens="Pragmatic",
            steps=[{"prompt_messages": prompt_msgs, "assistant_text": good_ans}],
            final_response=good_ans,
            proxy_score=0.9,
            oracle_score=1.0,
        )
    )
    store.add_trajectory(
        LoggedTrajectory(
            episode_id="t_bad",
            group_id="grp_1",
            session_id="s1",
            query="Design cache",
            lens="Pragmatic",
            steps=[{"prompt_messages": prompt_msgs, "assistant_text": bad_ans}],
            final_response=bad_ans,
            proxy_score=0.2,
            oracle_score=0.0,
        )
    )

    trainer = LoRAGRPOTrainer(
        store=store,
        model_name_or_path="tiny",
        r=8,
        lora_alpha=16,
        lr=3e-3,
        epochs=4,
    )
    p_ids, good_r_ids = trainer._encode_pair(prompt_msgs, good_ans)
    _, bad_r_ids = trainer._encode_pair(prompt_msgs, bad_ans)

    # Initially B=0, so LoRA-enabled output equals `disable_lora` reference output exactly!
    trainer.model.eval()
    with torch.no_grad():
        lp_with_lora_0 = trainer._forward_logprobs(p_ids, good_r_ids)
        with disable_lora(trainer.model):
            lp_ref_0 = trainer._forward_logprobs(p_ids, good_r_ids)
        assert torch.allclose(lp_with_lora_0, lp_ref_0, atol=1e-6)
        init_margin = float((lp_with_lora_0.mean() - trainer._forward_logprobs(p_ids, bad_r_ids).mean()).item())

    res = trainer.train_and_export()
    assert res["updated"] is True

    # Base reference log-probs must remain bit-identical (base weights 100% frozen!)
    trainer.model.eval()
    with torch.no_grad():
        with disable_lora(trainer.model):
            lp_ref_after = trainer._forward_logprobs(p_ids, good_r_ids)
        assert torch.allclose(lp_ref_0, lp_ref_after, atol=1e-6)

        post_good = float(trainer._forward_logprobs(p_ids, good_r_ids).mean().item())
        post_bad = float(trainer._forward_logprobs(p_ids, bad_r_ids).mean().item())
        post_margin = post_good - post_bad

    assert post_margin > init_margin + 0.05

    # Verify exported PEFT `.safetensors` & `adapter_config.json`
    latest_dir = store.adapters_dir / "latest"
    cfg = json.loads((latest_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA"
    assert cfg["r"] == 8
    tensors = load_safetensors(str(latest_dir / "adapter_model.safetensors"))
    assert any(k.endswith(".lora_A.weight") for k in tensors)
    assert any(k.endswith(".lora_B.weight") for k in tensors)
