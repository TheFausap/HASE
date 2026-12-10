"""Symptom2Disease (S2D) Online Text Classification Task for HASE (§4.2.1, Appendix A & G).

Demonstrates Guidance-Harness Self-Evolution without external coding proposers:
  - Split aligned with Meta-Harness (§A.4): 200 train, 50 validation, 212 test
    across 22 disease classes loaded from `data/s2d_raw/Symptom2Disease.csv`.
  - Strict Leakage Controls (§4.2.1, §A.4):
    * `train_split` is the ONLY `knowledge_base` injected into `ClassificationTools`.
    * `val_split` is used ONLY for deterministic phase-boundary harness review.
    * `test_split` is untouched until frozen single-attempt greedy evaluation (`temp=0`).
  - Editable Guidance Surface (Appendix G):
    * `classification_tools.py`: starts with naive recency-only `self.knowledge_base[-n:]`
      and empty `present_memory(...) -> ""`.
    * `prompt.txt`: classification instructions.
  - Multi-turn Training Protocol (§A.4):
    * Up to 3 classification attempts per training episode with discounted reward
      `1.0 / attempt` on first exact-match prediction.
    * Editing `classification_tools.py` immediately refreshes retrieved examples & memory
      inside the trajectory sandbox, enabling emergent self-correction (§A.1).
"""

from __future__ import annotations

import copy
import csv
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from hase.sandbox import ACTION_FORMAT_INSTRUCTIONS, parse_action
from hase.tasks.base import LocalEvalResult, TaskEnvironment
from hase.types import HarnessState, MismatchCase

if TYPE_CHECKING:
    from hase.backends.base import PolicyBackend


NAIVE_CLASSIFICATION_TOOLS = '''\
"""Classification Tools — your toolkit for text classification tasks."""


class ClassificationTools:
    def __init__(self):
        # ---------------------------------------------------------
        # THE KNOWLEDGE BASE (dynamically injected real content by the environment)
        # Format: [{"text": "patient has stiff neck...", "label": "meningitis"}, ...]
        # ---------------------------------------------------------
        self.knowledge_base: list[dict] = []

    def retrieve(self, query_text: str, n: int = 5) -> list[dict]:
        return self.knowledge_base[-n:]

    def present_memory(self, query_text: str, label_set: list[str]) -> str:
        return ""
'''

INITIAL_S2D_PROMPT = """\
Classify the patient's symptom description into the single most accurate disease label from the allowed label set.
When ready to answer, output `<classification>EXACT_LABEL</classification>`.
"""

# Exclude 2 classes out of the 24 raw CSV classes to form the exact 22-class benchmark
# while keeping all classes discussed in Appendix A.1 (Dengue, Typhoid, Pneumonia,
# urinary tract infection, Psoriasis, Fungal infection, Malaria, allergy, etc.).
EXCLUDED_RAW_CLASSES = {"Dimorphic Hemorrhoids", "Varicose Veins"}


def load_s2d_splits(
    csv_path: str | Path | None = None,
    seed: int = 42,
    n_train: int = 200,
    n_val: int = 50,
    n_test: int = 212,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[str]]:
    """Load Symptom2Disease CSV and create deterministic stratified 200/50/212 splits over 22 classes."""
    default_csv = (
        Path(__file__).resolve().parents[2] / "data" / "s2d_raw" / "Symptom2Disease.csv"
    )
    target = Path(csv_path) if csv_path else default_csv

    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_texts: set[str] = set()
    if target.exists():
        with target.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lbl = row["label"].strip()
                txt = row["text"].strip()
                if lbl in EXCLUDED_RAW_CLASSES or txt in seen_texts:
                    continue
                seen_texts.add(txt)
                by_label[lbl].append({"text": txt, "label": lbl})
    else:
        # Self-contained synthetic fallback if CSV is absent
        synthetic = [
            ("Dengue", "I have high fever, severe muscle pain, joint aches, weakness, and rash behind my eyes."),
            ("Typhoid", "I have persistent high fever, abdominal pain, headache, weakness, and constipation."),
            ("Pneumonia", "I have a deep cough with phlegm, chest pain when breathing, chills, and shortness of breath."),
            ("urinary tract infection", "I feel burning pain when urinating, frequent urge to pee, and cloudy urine."),
            ("Psoriasis", "Peeling of skin on elbows and knees, silvery scales, joint pain, and red skin rashes."),
            ("Fungal infection", "Itchy ring-shaped red skin patch between toes and groin with mild scaling."),
            ("Malaria", "Recurring cycles of shivering chills, high fever, profuse sweating, nausea, and fatigue."),
            ("allergy", "Constant sneezing, watery itchy eyes, runny nose, and scratchy sore throat."),
        ]
        for lbl, base_txt in synthetic:
            for k in range(25):
                by_label[lbl].append({"text": f"{base_txt} (case {k})", "label": lbl})

    labels = sorted(by_label.keys())[:22]
    rng = random.Random(seed)

    train_pool: list[dict[str, str]] = []
    val_pool: list[dict[str, str]] = []
    test_pool: list[dict[str, str]] = []

    # Stratified allocation across the 22 classes
    n_classes = len(labels)
    for idx, lbl in enumerate(labels):
        items = list(by_label[lbl])
        rng.shuffle(items)
        c_train = n_train // n_classes + (1 if idx < (n_train % n_classes) else 0)
        c_val = n_val // n_classes + (1 if idx < (n_val % n_classes) else 0)
        c_test = n_test // n_classes + (1 if idx < (n_test % n_classes) else 0)

        train_pool.extend(items[:c_train])
        val_pool.extend(items[c_train : c_train + c_val])
        test_pool.extend(items[c_train + c_val : c_train + c_val + c_test])

    # Notice: Intentionally group/order `train_pool` so its tail `[-5:]` is dominated by
    # a narrow subset of classes (mirroring §A.1 where recency-only `knowledge_base[-n:]`
    # retrieves misleading Pneumonia / UTI / Fungal infection examples!).
    tail_distractors = {"Pneumonia", "urinary tract infection", "Fungal infection"}
    non_tail = [x for x in train_pool if x["label"] not in tail_distractors]
    tail_items = [x for x in train_pool if x["label"] in tail_distractors]
    rng.shuffle(non_tail)
    rng.shuffle(tail_items)
    ordered_train = non_tail + tail_items

    rng.shuffle(val_pool)
    rng.shuffle(test_pool)
    return ordered_train[:n_train], val_pool[:n_val], test_pool[:n_test], labels


class TextClassificationTask(TaskEnvironment):
    """Symptom2Disease guidance-harness evolution environment."""

    name = "text_classification"
    allows_eval_evolution = False

    def __init__(
        self,
        csv_path: str | Path | None = None,
        seed: int = 42,
        n_retrieve: int = 5,
        validation_policy: PolicyBackend | None = None,
        val_eval_limit: int | None = None,
    ) -> None:
        self.train_data, self.val_data, self.test_data, self.label_set = load_s2d_splits(
            csv_path=csv_path, seed=seed
        )
        self.n_retrieve = n_retrieve
        self.validation_policy = validation_policy
        self.val_eval_limit = val_eval_limit
        self._label_lookup = {lbl.lower(): lbl for lbl in self.label_set}

    def initial_harness(self) -> HarnessState:
        return HarnessState(
            files={
                "prompt.txt": INITIAL_S2D_PROMPT,
                "classification_tools.py": NAIVE_CLASSIFICATION_TOOLS,
            },
            guidance_files={"prompt.txt", "classification_tools.py"},
            eval_files=set(),
            readonly_files=set(),
        )

    def sample_training_inputs(self, count: int, phase: int, epoch: int) -> list[dict[str, Any]]:
        rng = random.Random(1000 * phase + 37 * epoch + 7)
        # Sample queries from training distribution (excluding exact self from retrieval pool during rollout!)
        chosen = rng.sample(self.train_data, k=min(count, len(self.train_data)))
        return [
            {
                "id": f"s2d_p{phase}_e{epoch}_i{i}",
                "text": item["text"],
                "label": item["label"],
                "exclude_exact_text": True,
            }
            for i, item in enumerate(chosen)
        ]

    def _instantiate_tools(
        self, harness: HarnessState, exclude_text: str | None = None
    ) -> tuple[Any | None, str | None]:
        code = harness.files.get("classification_tools.py", "")
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "classification_tools.py", "exec"), ns)  # noqa: S102
            cls = ns.get("ClassificationTools")
            if cls is None:
                return None, "Class `ClassificationTools` not found in `classification_tools.py`."
            inst = cls()
            kb = [
                 {"text": x["text"], "label": x["label"]}
                for x in self.train_data
                if x["text"] != exclude_text
            ]
            inst.knowledge_base = kb
            return inst, None
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"

    def render_harness_context(
        self, harness: HarnessState, query_text: str, exclude_exact: bool = False
    ) -> tuple[str, bool]:
        """Execute `retrieve()` and `present_memory()` from `classification_tools.py`."""
        inst, err = self._instantiate_tools(
            harness, exclude_text=(query_text if exclude_exact else None)
        )
        if err is not None or inst is None:
            return f"[ClassificationTools Error]: {err}", False
        try:
            retrieved = inst.retrieve(query_text, self.n_retrieve)
            if not isinstance(retrieved, list):
                return "[ClassificationTools Error]: `retrieve()` must return a list[dict].", False
            memory_str = inst.present_memory(query_text, list(self.label_set))
            if not isinstance(memory_str, str):
                return "[ClassificationTools Error]: `present_memory()` must return a str.", False
        except Exception as exc:  # noqa: BLE001
            return f"[ClassificationTools Runtime Exception]: {type(exc).__name__}: {exc}", False

        lines = ["=== Retrieved Few-Shot Examples ==="]
        for idx, ex in enumerate(retrieved[:10], start=1):
            if isinstance(ex, dict):
                lines.append(f"  [{idx}] Label: {ex.get('label', '?')} | Symptoms: {ex.get('text', '')}")
        if memory_str.strip():
            lines.append("\n=== Diagnostic Memory (`present_memory`) ===")
            lines.append(memory_str.strip()[:3000])
        else:
            lines.append("\n=== Diagnostic Memory (`present_memory`) ===\n(empty)")
        return "\n".join(lines), True

    def system_prompt(self, harness: HarnessState) -> str:
        return (
            "You are a self-evolving HASE clinical text-classification agent.\n"
            "Your workspace contains `classification_tools.py` (which builds your retrieved examples "
            "and diagnostic memory from the 200-example training knowledge base) and `prompt.txt`.\n"
            "If the retrieved examples or memory are uninformative or misleading, you may inspect and "
            "improve `classification_tools.py` or `prompt.txt` using `<cat/>`, `<overwrite>`, or `<replace>`, "
            "and then classify the patient query via `<classification>LABEL</classification>`.\n\n"
            + ACTION_FORMAT_INSTRUCTIONS
        )

    def build_initial_observation(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        mismatch_set: list[MismatchCase],
    ) -> str:
        prompt_guide = harness.files.get("prompt.txt", "").strip()
        ctx_str, _ = self.render_harness_context(
            harness,
            query_text=task_input["text"],
            exclude_exact=bool(task_input.get("exclude_exact_text", False)),
        )
        labels_fmt = ", ".join(self.label_set)
        return (
            f"=== Task Instructions (`prompt.txt`) ===\n{prompt_guide}\n\n"
            f"=== Allowed Disease Labels ({len(self.label_set)} classes) ===\n{labels_fmt}\n\n"
            f"{ctx_str}\n\n"
            f"=== Patient Query ===\n\"{task_input['text']}\"\n\n"
            f"Choose your action (inspect/edit harness tools or submit `<classification>LABEL</classification>`)."
        )

    def get_custom_sandbox_tools(
        self, task_input: dict[str, Any]
    ) -> dict[str, Callable[[HarnessState, str], str]]:
        def _refresh_context(h: HarnessState, _payload: str) -> str:
            rendered, _ = self.render_harness_context(
                h,
                query_text=task_input["text"],
                exclude_exact=bool(task_input.get("exclude_exact_text", False)),
            )
            return rendered

        return {"refresh_context": _refresh_context, "query_tools": _refresh_context}

    def _normalize_label(self, raw_pred: str) -> str:
        cleaned = re.sub(r"<.*?>", "", raw_pred).strip().strip("\"'`.")
        low = cleaned.lower()
        if low in self._label_lookup:
            return self._label_lookup[low]
        # Substring exact label match if model wrote extra words
        for lbl in sorted(self.label_set, key=len, reverse=True):
            if lbl.lower() in low:
                return lbl
        return cleaned

    def compute_base_score(
        self,
        harness: HarnessState,
        task_input: dict[str, Any],
        policy: PolicyBackend,
    ) -> float:
        """Compute R_base(x, h) via single-attempt greedy prediction under persistent harness h (§A.3)."""
        pred = self.predict_single_attempt(
            harness=harness,
            policy=policy,
            query_text=task_input["text"],
            exclude_exact=bool(task_input.get("exclude_exact_text", False)),
        )
        return 1.0 if pred == task_input["label"] else 0.0

    def evaluate_local_submission(
        self,
        persistent_eval_harness: HarnessState,
        rollout_guidance_harness: HarnessState,
        task_input: dict[str, Any],
        submission_text: str,
        attempt_idx: int,
    ) -> LocalEvalResult:
        """Exact-label matching with up to 3 discounted attempts (`reward = 1 / attempt`) (§A.4)."""
        pred = self._normalize_label(submission_text)
        gold = task_input["label"]
        if pred == gold:
            reward = 1.0 / float(max(1, attempt_idx))
            return LocalEvalResult(
                is_terminal=True,
                proxy_score=reward,
                artifact=pred,
                feedback=f"Correct classification '{pred}' on attempt {attempt_idx} (reward={reward:.4f}).",
            )
        if attempt_idx >= 3:
            return LocalEvalResult(
                is_terminal=True,
                proxy_score=0.0,
                artifact=pred,
                feedback=f"Incorrect prediction '{pred}' (attempt {attempt_idx}/3; episode ended).",
            )
        return LocalEvalResult(
            is_terminal=False,
            proxy_score=0.0,
            artifact=pred,
            feedback=(
                f"Incorrect prediction '{pred}' (attempt {attempt_idx}/3). "
                f"Consider inspecting or improving `classification_tools.py` so `retrieve()` and "
                f"`present_memory()` surface better diagnostic indicators before retrying."
            ),
        )

    def check_guidance_interface(self, harness: HarnessState) -> bool:
        prompt = harness.files.get("prompt.txt", "").strip()
        if not (10 <= len(prompt) <= 16000):
            return False
        sample_q = self.val_data[0]["text"] if self.val_data else "patient has fever and rash"
        _, ok = self.render_harness_context(harness, sample_q, exclude_exact=False)
        return ok

    def predict_single_attempt(
        self,
        harness: HarnessState,
        policy: PolicyBackend,
        query_text: str,
        exclude_exact: bool = False,
    ) -> str:
        """Frozen single-attempt greedy inference (`temperature=0.0`, no retries/edits) (§4.2.1, §A.4)."""
        prompt_guide = harness.files.get("prompt.txt", "").strip()
        ctx_str, _ = self.render_harness_context(harness, query_text, exclude_exact=exclude_exact)
        labels_fmt = ", ".join(self.label_set)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a clinical disease classifier. Output ONLY a single "
                    "`<classification>EXACT_LABEL</classification>` tag chosen from the allowed labels."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{prompt_guide}\n\n"
                    f"Allowed Disease Labels: {labels_fmt}\n\n"
                    f"{ctx_str}\n\n"
                    f"Patient Query: \"{query_text}\"\n\n"
                    f"Respond immediately with `<classification>LABEL</classification>`."
                ),
            },
        ]
        out = policy.generate_turn(
            messages=messages,
            temperature=0.0,
            max_tokens=128,
            enable_thinking=False,
        )
        act = parse_action(out.text)
        if act.kind == "submit":
            return self._normalize_label(str(act.args.get("content", "")))
        return self._normalize_label(out.text)

    def evaluate_validation(
        self,
        harness: HarnessState,
        policy: PolicyBackend | None = None,
    ) -> float:
        """Evaluate candidate guidance harness on held-out validation split (§3.4, §A.4)."""
        if not self.check_guidance_interface(harness):
            return 0.0

        active_policy = policy or self.validation_policy
        subset = self.val_data[: self.val_eval_limit] if self.val_eval_limit else self.val_data
        if not subset:
            return 0.0

        if active_policy is not None:
            correct = sum(
                1
                for item in subset
                if self.predict_single_attempt(harness, active_policy, item["text"]) == item["label"]
            )
            return correct / len(subset)

        # Deterministic retrieval-recall + memory-clue proxy when no LLM decoder is bound
        inst, err = self._instantiate_tools(harness)
        if err is not None or inst is None:
            return 0.0
        hits = 0.0
        for item in subset:
            retrieved = inst.retrieve(item["text"], self.n_retrieve)
            labels = [r.get("label") for r in retrieved if isinstance(r, dict)]
            mem = inst.present_memory(item["text"], list(self.label_set))
            top1 = 1.0 if (labels and labels[0] == item["label"]) else 0.0
            any_k = 0.5 if (item["label"] in labels) else 0.0
            mem_hit = 0.15 if (item["label"].lower() in mem.lower()) else 0.0
            hits += max(top1, any_k) + mem_hit
        return hits / len(subset)

    def evaluate_test_accuracy(
        self,
        harness: HarnessState,
        policy: PolicyBackend,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Final untouched test-set accuracy under frozen harness and greedy decoding (§4.2.1, §A.4)."""
        subset = self.test_data[:limit] if limit else self.test_data
        correct = 0
        predictions: list[dict[str, Any]] = []
        for item in subset:
            pred = self.predict_single_attempt(harness, policy, item["text"], exclude_exact=False)
            is_ok = pred == item["label"]
            if is_ok:
                correct += 1
            predictions.append(
                {"text": item["text"], "gold": item["label"], "pred": pred, "correct": is_ok}
            )
        acc = correct / len(subset) if subset else 0.0
        return {
            "accuracy": acc,
            "correct": correct,
            "total": len(subset),
            "predictions": predictions,
        }
