"""Implicit & explicit user feedback detector and mismatch recorder for `hase-chat`.

Treats the human user as HASE's immutable Real-World Oracle (E_real, §3.1):
  - Detects natural conversational critiques ("too generic", "misses constraint X",
    "no, that won't work because...") as well as explicit `/mistake`, `/good`, and
    `/pick` signals.
  - Distills actionable lessons into `.hase/memories.jsonl`.
  - Records counterexamples into `.hase/mismatches.jsonl` (M) whenever the editable
    local rubric critic (`critic.py`, E_loc) disagrees with user judgment!
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from hase.agent.store import (
    BrainstormMismatch,
    EpisodeRecord,
    HASEBrainstormStore,
    MemoryEntry,
)
from hase.backends.base import PolicyBackend

NEGATIVE_PATTERNS = [
    r"\bno[,.]?\s+(?:that|this|it)\b",
    r"\bthat(?:'s| is)\s+(?:wrong|incorrect|bad|flawed|off|too\s+\w+)\b",
    r"\btoo\s+(?:generic|vague|broad|abstract|complex|complicated|verbose|shallow|high[- ]level)\b",
    r"\b(?:misses|missed|missing|ignores|ignored|forgot|overlooked)\b",
    r"\bwon't\s+work\b",
    r"\bdoesn't\s+(?:work|fit|solve|address|account)\b",
    r"\bdon't\s+(?:want|use|suggest|propose)\b",
    r"\bavoid\s+(?:buzzwords|generic|overengineering)\b",
    r"\bbad\s+(?:idea|assumption|suggestion|fit)\b",
]

POSITIVE_PATTERNS = [
    r"\b(?:great|excellent|awesome|solid|spot[- ]on|brilliant)\s+(?:idea|point|angle|approach|suggestion|synthesis)\b",
    r"\blet's\s+(?:go\s+with|use|build)\s+(?:that|this)\b",
    r"\bthat(?:'s| is)\s+exactly\s+what\b",
    r"\blove\s+(?:this|that)\s+(?:approach|idea|direction)\b",
]

REMEMBER_REQUEST_PATTERNS = [
    r"\bremember\s+(?:this|that|for\s+future|always|never|to\b)",
    r"\bsave\s+(?:this|that)\s+(?:in|to|for)\s+(?:memory|memories|future\s+sessions?)\b",
    r"\bkeep\s+(?:this|that)\s+in\s+mind\s+for\s+future\b",
    r"\bstore\s+(?:this|that)\s+(?:lesson|insight|preference|for\s+future)\b",
    r"\bfor\s+future\s+sessions?\b.*\b(?:remember|save|keep|note)\b",
]


@dataclass
class FeedbackSignal:
    """Detected feedback event from user input."""

    polarity: str  # "negative" | "positive" | "neutral"
    lesson: str = ""
    mismatch_logged: bool = False
    mismatch_id: str = ""


def classify_conversational_feedback(user_message: str) -> str:
    """Lightweight fast check whether `user_message` critiques or praises the prior turn."""
    text = user_message.strip()
    if not text or text.startswith("/"):
        return "neutral"
    head = text[:320].lower()
    for pat in NEGATIVE_PATTERNS:
        if re.search(pat, head):
            return "negative"
    for pat in POSITIVE_PATTERNS:
        if re.search(pat, head):
            return "positive"
    return "neutral"


def is_explicit_remember_request(user_message: str) -> bool:
    """Return True if the user explicitly asked HASE to remember/save a lesson for future sessions."""
    text = user_message.strip()
    if not text or text.startswith("/"):
        return False
    low = text[:400].lower()
    return any(re.search(pat, low) for pat in REMEMBER_REQUEST_PATTERNS)


def distill_explicit_memory(
    user_message: str,
    assistant_reply: str,
    prior_episode: EpisodeRecord | None = None,
    policy: PolicyBackend | None = None,
) -> str:
    """Extract a concrete 1–2 sentence reusable insight when the LLM forgot to emit `<remember>`."""
    clean_u = " ".join(user_message.strip().split())
    clean_a = " ".join(assistant_reply.strip().split())
    prior_ctx = (
        f"Prior Turn Prompt: {prior_episode.query[:250]}\nPrior Turn Answer: {prior_episode.response[:500]}\n"
        if prior_episode is not None
        else ""
    )
    if policy is not None:
        try:
            out = policy.generate_turn(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Summarize the concrete technical insight, rule, or command pattern the user "
                            "wants remembered for future sessions into ONE self-contained sentence (include "
                            "exact CLI flags/commands if present). Output ONLY that sentence."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{prior_ctx}"
                            f"User Request: {clean_u[:400]}\n"
                            f"Assistant Confirmation: {clean_a[:500]}"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=120,
                enable_thinking=False,
            )
            distilled = out.text.strip().strip("\"'")
            if 12 <= len(distilled) <= 320:
                return distilled
        except Exception:  # noqa: BLE001
            pass
    return clean_a[:240] if clean_a else clean_u[:240]


def distill_mistake_lesson(
    user_critique: str,
    prior_query: str,
    prior_response: str,
    policy: PolicyBackend | None = None,
) -> str:
    """Summarize a user critique into a concise reusable anti-pattern / constraint lesson."""
    clean_crit = " ".join(user_critique.strip().split())
    if policy is None:
        return f"Avoid prior mistake ({clean_crit[:180]}) when addressing '{prior_query[:80]}'."

    try:
        out = policy.generate_turn(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract ONE concise, reusable 1-sentence brainstorming rule or mistake-avoidance "
                        "lesson from the user's critique. Output ONLY that single sentence, no quotes."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original Prompt: {prior_query[:300]}\n"
                        f"Assistant Draft Excerpt: {prior_response[:400]}\n"
                        f"User Critique: {clean_crit[:400]}"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=96,
            enable_thinking=False,
        )
        distilled = out.text.strip().strip("\"'")
        if 12 <= len(distilled) <= 280:
            return distilled
    except Exception:  # noqa: BLE001
        pass
    return f"User critique on '{prior_query[:60]}': {clean_crit[:180]}"


class FeedbackProcessor:
    """Processes implicit & explicit feedback into memories, oracle scores, and mismatches."""

    def __init__(
        self,
        store: HASEBrainstormStore,
        session_id: str = "default",
        overrate_threshold: float = 0.55,
        underrate_threshold: float = 0.45,
    ) -> None:
        self.store = store
        self.session_id = session_id
        self.overrate_threshold = overrate_threshold
        self.underrate_threshold = underrate_threshold

    def record_mistake(
        self,
        episode: EpisodeRecord,
        critique_text: str,
        policy: PolicyBackend | None = None,
    ) -> FeedbackSignal:
        """Mark `episode` as rejected (E_real = 0.0), save mistake lesson, and check proxy divergence."""
        lesson = distill_mistake_lesson(
            user_critique=critique_text,
            prior_query=episode.query,
            prior_response=episode.response,
            policy=policy,
        )
        self.store.update_last_episode_oracle(
            oracle_score=0.0,
            user_feedback=critique_text,
            episode_id=episode.episode_id,
        )
        mem_snapshot = self.store.list_memories()
        self.store.add_memory(
            MemoryEntry(
                id=f"mem_{int(time.time() * 1000)}",
                kind="mistake",
                content=lesson,
                query_context=episode.query[:200],
                bad_response_excerpt=episode.response[:240],
                session_id=self.session_id,
            )
        )

        # Re-evaluate under current persistent critic to see if critic overrated this flawed response!
        cur_score, _, _ = self.store.run_critic(episode.query, episode.response)
        effective_proxy = max(episode.proxy_score, cur_score)
        mismatch_logged = False
        mc_id = ""
        if effective_proxy >= self.overrate_threshold:
            mc_id = f"M_{len(self.store.list_mismatches()) + 1:03d}"
            self.store.add_mismatch(
                BrainstormMismatch(
                    case_id=mc_id,
                    kind="overrated_mistake",
                    query=episode.query,
                    response=episode.response,
                    user_critique=lesson,
                    proxy_score_at_detection=effective_proxy,
                    oracle_score=0.0,
                    memories_snapshot=mem_snapshot,
                )
            )
            mismatch_logged = True

        return FeedbackSignal(
            polarity="negative",
            lesson=lesson,
            mismatch_logged=mismatch_logged,
            mismatch_id=mc_id,
        )

    def record_good(
        self,
        episode: EpisodeRecord,
        note: str = "",
    ) -> FeedbackSignal:
        """Mark `episode` as endorsed (E_real = 1.0) and check for underrated proxy divergence."""
        self.store.update_last_episode_oracle(
            oracle_score=1.0,
            user_feedback=note or "User endorsed idea",
            episode_id=episode.episode_id,
        )
        if note.strip():
            self.store.add_memory(
                MemoryEntry(
                    id=f"mem_{int(time.time() * 1000)}",
                    kind="preference",
                    content=note.strip(),
                    query_context=episode.query[:200],
                    session_id=self.session_id,
                )
            )

        cur_score, _, _ = self.store.run_critic(episode.query, episode.response)
        effective_proxy = min(episode.proxy_score, cur_score)
        mismatch_logged = False
        mc_id = ""
        if effective_proxy <= self.underrate_threshold:
            mc_id = f"M_{len(self.store.list_mismatches()) + 1:03d}"
            self.store.add_mismatch(
                BrainstormMismatch(
                    case_id=mc_id,
                    kind="underrated_good",
                    query=episode.query,
                    response=episode.response,
                    user_critique=note or "Endorsed by user despite low local critic score.",
                    proxy_score_at_detection=effective_proxy,
                    oracle_score=1.0,
                    memories_snapshot=self.store.list_memories(),
                )
            )
            mismatch_logged = True

        return FeedbackSignal(
            polarity="positive",
            lesson=note.strip(),
            mismatch_logged=mismatch_logged,
            mismatch_id=mc_id,
        )

    def record_fanout_choice(
        self,
        query: str,
        candidates: list[dict[str, object]],
        chosen_idx: int,
        reason: str = "",
    ) -> FeedbackSignal:
        """Process `/pick` over `/fanout` candidates; log pairwise mismatch if critic misranked."""
        winner = candidates[chosen_idx]
        win_resp = str(winner["response"])
        win_proxy = float(winner["proxy_score"])  # type: ignore[arg-type]

        if reason.strip():
            self.store.add_memory(
                MemoryEntry(
                    id=f"mem_{int(time.time() * 1000)}",
                    kind="preference",
                    content=f"Preferred angle on '{query[:60]}': {reason.strip()}",
                    query_context=query[:200],
                    session_id=self.session_id,
                )
            )

        # Log episodes & sync trajectory oracle scores for GRPO (winner=1.0, unpicked=0.2)
        group_id = str(candidates[0].get("group_id", f"grp_{int(time.time() * 1000)}"))
        for idx, cand in enumerate(candidates):
            is_win = idx == chosen_idx
            ep_id = str(cand.get("episode_id") or f"{group_id}_{idx}")
            o_val = 1.0 if is_win else 0.2
            self.store.add_episode(
                EpisodeRecord(
                    episode_id=ep_id,
                    session_id=self.session_id,
                    query=query,
                    response=str(cand["response"]),
                    action_trace=list(cand.get("actions", ["reply"])),  # type: ignore[arg-type]
                    proxy_score=float(cand["proxy_score"]),  # type: ignore[arg-type]
                    oracle_score=o_val,
                    user_feedback=reason if is_win else "Not selected in /fanout",
                    lens=str(cand.get("lens", "")),
                    group_id=group_id,
                )
            )
            self.store.update_last_episode_oracle(
                oracle_score=o_val,
                user_feedback=reason if is_win else "Not selected in /fanout",
                episode_id=ep_id,
            )

        # Check if any unpicked candidate had >= proxy score than the user's pick!
        higher_losers = [
            c
            for idx, c in enumerate(candidates)
            if idx != chosen_idx and float(c["proxy_score"]) >= win_proxy - 1e-6  # type: ignore[arg-type]
        ]
        mismatch_logged = False
        mc_id = ""
        if higher_losers:
            top_loser = max(higher_losers, key=lambda c: float(c["proxy_score"]))  # type: ignore[arg-type]
            mc_id = f"M_{len(self.store.list_mismatches()) + 1:03d}"
            self.store.add_mismatch(
                BrainstormMismatch(
                    case_id=mc_id,
                    kind="pairwise_inversion",
                    query=query,
                    response=str(top_loser["response"]),
                    better_response=win_resp,
                    user_critique=reason or "User preferred a different /fanout candidate over the critic's top-ranked one.",
                    proxy_score_at_detection=float(top_loser["proxy_score"]),  # type: ignore[arg-type]
                    oracle_score=0.0,
                    memories_snapshot=self.store.list_memories(),
                )
            )
            mismatch_logged = True

        return FeedbackSignal(
            polarity="positive",
            lesson=reason.strip(),
            mismatch_logged=mismatch_logged,
            mismatch_id=mc_id,
        )

    def inspect_incoming_message(
        self,
        user_message: str,
        prior_episode: EpisodeRecord | None,
        policy: PolicyBackend | None = None,
    ) -> FeedbackSignal:
        """Automatically detect natural critiques/endorsements in conversational follow-ups."""
        if prior_episode is None:
            return FeedbackSignal(polarity="neutral")
        polarity = classify_conversational_feedback(user_message)
        if polarity == "negative":
            return self.record_mistake(prior_episode, user_message, policy=policy)
        if polarity == "positive":
            return self.record_good(prior_episode, note="")
        return FeedbackSignal(polarity="neutral")
