# HASE Prototype: Harness-Aware Self-Evolving

Implementation of **Harness-Aware Self-Evolving: Co-Evolving Model Weights, Harness, and Task Solutions** (*Luo et al., 2026 — [arXiv:2607.03935](https://arxiv.org/abs/2607.03935)*), extended with **`hase-chat`**, an interactive self-evolving coding & brainstorming CLI agent with native **Agent Plugins 1.0.0 / Google EGM (Elephant-Goldfish Model)** support.

HASE places **object-level solution generation** and **selected harness modification** inside a single unified multi-turn action space, governed by phase-boundary deterministic review to prevent reward hacking.

---

## Architecture & Paper Mapping

| Paper Mechanism | Module | Key Implementation Details |
| :--- | :--- | :--- |
| **Two Types of Harness (§3.1)** | `hase/types.py` | Separates whitelisted `guidance_files` (prompts, retrieval, memory) from `eval_files` (local validators/scorers) and `readonly_files`. |
| **Unified Action Space (§3.2)** | `hase/sandbox.py` | Per-rollout isolated workspace exposing `<ls/>`, `<cat/>`, `<grep/>`, `<overwrite>`, `<replace>`, `<run_tool>`, `<submit>` / `<classification>`, and `<done/>` with live Python AST syntax feedback. |
| **Algorithm 1 & Reward Design (§3.3)** | `hase/orchestrator.py` | Scores object-level solutions with the **persistent** local evaluator $E_{\text{loc}}(\tau, h)$ (preventing in-rollout validator weakening), computes PoC & mismatch-agreement rewards, updates $\pi_\theta$, and runs phase-boundary review. |
| **GRPO + Entropic Adaptive-$\beta$ (§3.3, §D)** | `hase/grpo.py` | Solves for inverse temperature $\beta > 0$ matching target normalized Shannon entropy $H(w)/\log G$, plus clipped surrogate objective and Schulman $k_3$ KL penalty against frozen $\pi_{\text{ref}}$. |
| **Guidance Evolution & PoC Shortlisting (§3.4, §A.3)** | `hase/reviewer.py` | Shortlists guidance edits with $R_{\text{PoC}}(\tau) = \max\{0, R_{\text{task}}(\tau; h') - R_{\text{base}}(x, h)\} > 0$, deduplicates by SHA-256 fingerprint, verifies interfaces, and commits only validation-improving patches. |
| **Evaluation Repair via Oracle Anchor (§3.5)** | `hase/reviewer.py` | Queries immutable oracle $E_{\text{real}}$ sparsely at phase boundaries, records divergences in mismatch set $\mathcal{M}$, and commits evaluator patches only when they pass non-regression checks and strictly increase agreement on $\mathcal{M}$. |
| **Circle Packing (§4.1.1, Fig. 2, App. E)** | `hase/tasks/circle_packing.py` | Starts from an incomplete `validator.py` (missing $[0,1]^2$ boundary and $10^{-12}$ overlap checks) + minimal `prompt.txt`; supports both evaluator repair and guidance evolution. |
| **Heilbronn Triangles (§4.1.2, Fig. 3, App. A.5)** | `hase/tasks/heilbronn.py` | Places $N=11$ points in the unit equilateral triangle to maximize normalized minimum triangle area; starts from the paper's weak `validator.py` (omitting triangle boundary checks) and repairs via barycentric coordinate verification. |
| **Text Classification (§4.2.1, App. A & G)** | `hase/tasks/text_classification.py` | Deduplicated Symptom2Disease 22-class split (`200` train / `50` val / `212` test), training-only `knowledge_base`, 3 discounted training attempts ($1/\text{attempt}$), and frozen single-attempt greedy (`temp=0`) test evaluation. |
| **Alpha Factor Mining + Leakage Screen (§4.2.2, App. B & F)** | `hase/tasks/alpha_mining.py` | Co-evolves `compute_alpha(data)` OHLCV factor programs alongside `pool_viewer.py` (`query_pool`) and `prompt.txt`; enforces Appendix B.2's two-layer future-perturbation & array-truncation causal leakage detector ($10^{-10}$) and cost/limit-aware `IC`/`RankIC`/`ICIR`/`RankICIR`/`AER`/`IR` backtester. |
| **Online vLLM Sleep/Wake + LoRA GRPO (§4.1.2, App. D)** | `hase/backends/vllm_sleep_lora.py` | Cycles vLLM `POST /sleep` $\to$ zero-copy PyTorch LoRA GRPO update + CPU offload $\to$ guaranteed `POST /wake_up` + `/reset_prefix_cache` + `/v1/load_lora_adapter` (`load_inplace=True`), plus Appendix D's 22,000-token rollout cap and optional zero-SSH `hase-lora-worker` HTTP split mode. |

---

## Pluggable Policy Backends (`hase/backends/`)

1. **`StrataAPIBackend` (`--backend strata`)**: Connects to any OpenAI-compatible `/v1` server (vLLM, `llama-server`, Strata, etc. configured via `STRATA_BASE_URL` / `OPENAI_BASE_URL` or `.env`), auto-resolves `/v1/models`, supports native OpenAI `tools` function-calling + automatic outage recovery, and adapts an internal GRPO advantage-weighted behavioral prior across epochs (or disables updates under `--freeze-policy` for the §4.1.2 FREEZE ablation).
2. **`VLLMSleepWakeLoRABackend` (`--backend vllm_lora`)**: Online in-loop weight co-evolution against a dev-mode vLLM server (`VLLM_SERVER_DEV_MODE=1`, `--enable-sleep-mode`, `--enable-lora`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`). Captures behavior-policy token `logprobs`, puts vLLM to `/sleep`, runs PyTorch LoRA GRPO updates (with CUDA $\to$ CPU offload before wake-up), guarantees `/wake_up` via `try...finally`, hot-loads PEFT `.safetensors` in-place via `/v1/load_lora_adapter`, and switches subsequent rollouts to the updated adapter — either co-located in-process or across two LAN machines with zero SSH via `hase-lora-worker` (`--lora-worker-url`).
3. **`TorchGRPOBackend` (`--backend torch`)**: Performs genuine PyTorch gradient updates (`loss.backward()`, `AdamW`) using `grpo_surrogate_loss` over multi-turn token log-probabilities on either a built-in lightweight causal transformer (`--torch-model tiny`) or any local HuggingFace `AutoModelForCausalLM`.
4. **`ScriptedPolicyBackend` (`--backend scripted`)**: Deterministic multi-phase policies reproducing the paper's exact two-stage Circle Packing repair cycle (`broken -> 1e-8 -> re-exploit -> 1e-12`), Heilbronn `FULL` vs `FREEZE` dynamics, Alpha Mining `pool_viewer.py` evolution, and S2D TF-IDF self-correction in seconds.

---

## Live Experimental Results (`qwen3.8-flash-next` on Strata)

### 1. Guidance-Harness Self-Evolution: Symptom2Disease (`runs/strata_s2d/`)
Starting from the verbatim naive seed harness from Appendix G (`self.knowledge_base[-n:]` recency-only retrieval and empty `present_memory`), `qwen3.8-flash-next` autonomously inspected `classification_tools.py`, replaced `retrieve()` with a custom sublinear-TF + smoothed-IDF cosine similarity ranker (`poc = 1.0000`), passed validation review in Phase 0, and raised untouched single-attempt greedy test accuracy by **+37.50 percentage points**:

| Metric | Score |
| :--- | :--- |
| **Initial Seed Harness Test Accuracy** (`temp=0`, 1-attempt) | **47.50%** (`19/40`) |
| **Committed Guidance Patch (Phase 0)** | `runs/strata_s2d/phase_0/classification_tools.py` |
| **Final Evolved Harness Test Accuracy** (`temp=0`, 1-attempt) | **85.00%** (`34/40`) |

### 2. Evaluation-Harness Repair: Circle Packing (`runs/strata_circle_packing/`, $N=12$)
Starting from the broken initial `validator.py` (which omitted boundary and pairwise overlap checks):
- **Phase 0**: `qwen3.8-flash-next` produced a packing accepted by the broken proxy (`1.4158`) but rejected by the real-world oracle (`0.0000`, 19 overlapping pairs), populating mismatch set $\mathcal{M}$. Unanchored Phase 0 validator edits received `r_eval = 0.0` and were not committed (§3.3).
- **Phase 1**: Triggered by $\mathcal{M}$, all 3 rollouts repaired `validator.py` (`r_eval = 1.0000`); the phase-boundary reviewer verified non-regression checks and committed `runs/strata_circle_packing/phase_1/validator.py` (vectorized $[0,1]^2$ boundary + $10^{-12}$ pairwise overlap verification).
- **Phase 2**: Under the hardened local validator, the agent self-corrected a rejected first submission in-rollout (`submit -> submit`) to reach a valid oracle score of **1.765978** (`100.0%` mismatch agreement, `0.0000` exploit gap, vs `1.5000` regular grid baseline).

---

## Quickstart Usage

```bash
# 1. Run unit tests (sandbox, PyTorch GRPO updates, 2-stage Circle Packing repair, S2D protocol)
.venv/bin/pytest -v tests

# 2. Run live Symptom2Disease HASE on Strata (qwen3.8-flash-next)
.venv/bin/python -m hase.cli \
  --task text_classification \
  --backend strata \
  --phases 2 --epochs-per-phase 1 --prompts-per-epoch 4 --group-size 2 \
  --max-turns 8 --val-limit 25 --test-limit 40 \
  --output-dir runs/strata_s2d

# 3. Run live Circle Packing HASE on Strata (evaluator repair + solver optimization)
.venv/bin/python -m hase.cli \
  --task circle_packing \
  --backend strata \
  --n-circles 12 --phases 3 --epochs-per-phase 1 --prompts-per-epoch 1 --group-size 3 \
  --max-turns 8 \
  --output-dir runs/strata_circle_packing

# 4. Run offline deterministic demos (reproduces Fig. 2 Circle Packing, Fig. 3 Heilbronn FULL vs FREEZE, & S2D evolution)
.venv/bin/python -m hase.cli --task circle_packing --backend scripted --n-circles 12 --phases 4
.venv/bin/python -m hase.cli --task heilbronn --backend scripted --n-points 11 --phases 4
.venv/bin/python -m hase.cli --task heilbronn --backend scripted --n-points 11 --phases 4 --freeze-policy
.venv/bin/python -m hase.cli --task text_classification --backend scripted --phases 2
.venv/bin/python -m hase.cli --task alpha_mining --backend scripted --phases 2

# 5. Run live Heilbronn Triangles & Alpha Factor Mining HASE on OpenAI-compatible vLLM / Strata (§4.1.2, §4.2.2)
.venv/bin/python -m hase.cli --task heilbronn --backend strata --n-points 11 --phases 4 --output-dir runs/strata_heilbronn
.venv/bin/python -m hase.cli --task heilbronn --backend strata --n-points 11 --phases 4 --freeze-policy --output-dir runs/strata_heilbronn_freeze
.venv/bin/python -m hase.cli --task alpha_mining --backend strata --phases 3 --output-dir runs/strata_alpha_mining

# 6. Online In-Loop vLLM Sleep/Wake + PyTorch LoRA GRPO Weight Co-Evolution (§4.1.2, App. D)
#    See dedicated section below for Mode A (co-located) and Mode B (two-machine zero-SSH via port 9101).
.venv/bin/python -m hase.cli \
  --task heilbronn --backend vllm_lora \
  --strata-url http://localhost:9100/v1 \
  --lora-model Qwen/Qwen4-35B-A3B-FP8 \
  --vllm-lora-path /shared/lora/online_lora_adapter \
  --sleep-level 1 --max-turns 15 --max-conv-tokens 22000 \
  --phases 8 --output-dir /shared/lora
```

---

## Online In-Loop vLLM Sleep/Wake + PyTorch LoRA Co-Evolution (§4.1.2, Appendix D)

`VLLMSleepWakeLoRABackend` (`--backend vllm_lora` in `hase/backends/vllm_sleep_lora.py`) closes the full in-loop RL weight-update cycle against a live vLLM server without requiring VeRL or multi-node Ray clusters.

### 1. vLLM Server Prerequisites
Launch vLLM with dev-mode sleep/wake and runtime dynamic LoRA updating enabled (if vLLM runs in Docker, bind-mount a host directory such as `-v /shared/lora:/shared/lora` so vLLM can read exported `.safetensors` files):

```bash
VLLM_SERVER_DEV_MODE=1 \
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --port 9100 \
  --enable-sleep-mode \
  --enable-lora \
  --max-lora-rank 16
```

### 2. Mode A — Single-Host / Co-Located on the GPU Server (No Port `9101` Needed)
When `hase` runs directly on the same GPU machine hosting vLLM (e.g., an NVIDIA GB10), everything runs in a single Python process talking directly to `localhost:9100`:

```bash
.venv/bin/python -m hase.cli \
  --task heilbronn \
  --backend vllm_lora \
  --strata-url http://localhost:9100/v1 \
  --lora-model Qwen/Qwen4-35B-A3B-FP8 \
  --vllm-lora-path /shared/lora/online_lora_adapter \
  --sleep-level 1 \
  --max-turns 15 \
  --max-conv-tokens 22000 \
  --phases 8 \
  --output-dir /shared/lora
```

### 3. Mode B — Two-Machine LAN Setup with Zero SSH (`hase-lora-worker` on Port `9101`)
Why port `9101` exists: vLLM on `:9100` exposes `/sleep`, `/wake_up`, and `/v1/load_lora_adapter` (which loads an *already-trained* `adapter_model.safetensors` from the GPU host's local filesystem), but vLLM itself does not run PyTorch `loss.backward()`. If your client workstation has a small GPU (or no GPU) and **no SSH access** to the vLLM GPU server, run the lightweight `hase-lora-worker` HTTP helper on the vLLM GPU host (default port `9101`, configurable via `--port`):

1. **On the vLLM GPU host** (alongside the vLLM container on `:9100`, pointing `--adapter-dir` at the host folder mounted into vLLM at `/shared/lora`):
   ```bash
   .venv/bin/python -m hase.backends.vllm_sleep_lora \
     --host 0.0.0.0 \
     --port 9101 \
     --vllm-url http://localhost:9100/v1 \
     --api-key "$STRATA_API_KEY" \
     --model Qwen/Qwen4-35B-A3B-FP8 \
     --adapter-dir /shared/lora \
     --rank 8 --alpha 16 --lr 1e-4 \
     --latent-model Qwen/Qwen3-4B \
     --latent-steps 16 \
     --preload-latent
   ```
   *(Once installed via `pip install -e .`, `.venv/bin/hase-lora-worker ...` is an equivalent shortcut. Passing `--latent-model` also enables training-free **LatentMAS** continuous multi-agent collaboration on `POST :9101/latent_collaborate`; on 128 GB unified-memory hosts such as NVIDIA GB10, a 4B–8B `bfloat16` PyTorch collaborator stays resident alongside `:9100` vLLM without sleeping vLLM! Pass `--sleep-vllm-for-latent` only if you configure a large 35B+ `--latent-model`.)*

2. **On your client workstation** (runs the sandbox rollouts against `:9100` and delegates only the end-of-epoch gradient step over HTTP JSON to `:9101/step`):
   ```bash
   # Either run benchmark discovery (`hase`):
   .venv/bin/python -m hase.cli \
     --task heilbronn \
     --backend vllm_lora \
     --strata-url http://<vllm-host-ip>:9100/v1 \
     --lora-worker-url http://<vllm-host-ip>:9101 \
     --vllm-lora-path /shared/lora \
     --max-turns 15 \
     --max-conv-tokens 22000 \
     --phases 8 \
     --output-dir runs/heilbronn_online_lora

   # Or launch interactive `hase-chat` (automatically runs online sleep/wake LoRA on `/evolve`, `/train-lora`, or `--auto-evolve`):
   .venv/bin/hase-chat \
     --workspace /path/to/your/project \
     --backend vllm_lora \
     --lora-worker-url http://<vllm-host-ip>:9101 \
     --vllm-lora-path /shared/lora \
     --auto-evolve
   ```
   *(Tip: You can also store `HASE_LORA_WORKER_URL` and `HASE_VLLM_LORA_PATH` in `.env` so `.venv/bin/hase-chat --backend vllm_lora --auto-evolve` picks them up automatically.)*

### Per-Epoch Sleep/Wake Lifecycle
At the end of every GRPO epoch (`Algorithm 1, Line 12`), both Mode A and Mode B execute the exact same atomic sequence:
1. **`POST /sleep?level=1&mode=wait`** + poll `GET /is_sleeping` until `true` (drains in-flight requests, releases vLLM KV-cache blocks, and offloads vLLM weights).
2. **PyTorch LoRA GRPO Step**: Computes zero-copy reference log-probs (`disable_lora`), optimizes `grpo_surrogate_loss` with entropic adaptive-$\beta$ advantages, atomically writes `adapter_model.safetensors` + `adapter_config.json`, and offloads PyTorch tensors back to CPU (`torch.cuda.empty_cache()`) before waking vLLM.
3. **Guaranteed `POST /wake_up`**: Wrapped in `try ... finally` so vLLM is never left asleep even if an error occurs mid-step.
4. **`POST /reset_prefix_cache` + `POST /v1/load_lora_adapter`**: Hot-loads the adapter (`load_inplace=False` on Epoch 0, `load_inplace=True` on subsequent epochs, with automatic `unload -> load` fallback), and routes all subsequent `/v1/chat/completions` rollouts to `model="hase-online-lora"`.

### Continuous Multi-Agent Latent Collaboration on Port `9101` (`LatentMAS`, `arXiv:2511.20639`)
`hase-lora-worker` (`:9101`) also embeds `LatentMASCollaborator` (`hase/latent_mas.py`), bringing training-free continuous hidden-state and layer-wise KV-cache multi-agent collaboration (`Gen-Verse/LatentMAS`) to both `--backend strata` and `--backend vllm_lora`:
- **Closed-Form Input-Output Ridge Alignment ($W_a$)**: Computes $W_a = (W_{\text{out}}^\top W_{\text{out}} + \lambda I)^{-1} W_{\text{out}}^\top W_{\text{in}}$ in `float32` and projects each continuous thought step $e_{t+1} = \frac{h_t W_a}{\|h_t W_a\|_2} \cdot \mathbb{E}[\|W_{\text{in}}[v]\|_2]$ onto the input-embedding norm sphere to prevent multi-step drift.
- **Sequential LatentMAS (`/latent seq [--steps N] <prompt>`)**: Runs `Planner → Critic → Refiner → Judger`, transferring layer-wise `past_key_values` (`DynamicCache`) directly across agents and decoding text tokens only once at `Judger`.
- **Hierarchical LatentMAS (`/latent hier [--steps N] <prompt>`)**: Runs isolated fresh-context specialists (`FirstPrinciples`, `AdversarialAuditor`, `SystemsPragmatist`, preserving EGM Goldfish isolation) and splices their aligned continuous thought matrices $E^{(k)} \in \mathbb{R}^{m \times d}$ directly into `Judger`'s `inputs_embeds` prefill.
- **Agent Tool & REPL Access**: In `hase-chat` (with `--lora-worker-url http://<vllm-host-ip>:9101` or `HASE_LORA_WORKER_URL` in `.env`, or local `--latent-model`), invoke `/latent [seq|hier] [--steps 16] <question>` directly or let the Elephant agent call the `latent_collaborate` tool mid-trajectory.

---

## Interactive Self-Evolving Brainstorming Agent (`hase-chat`)

`hase-chat` (`hase/agent/`) turns HASE into a persistent, project-aware CLI brainstorming partner that learns from your critiques and evolves its own `.hase/` harness across sessions:

- **Persistent `.hase/` State (`hase/agent/store.py`)**:
  - `.hase/harness/prompt.md` (*editable guidance*): Brainstorming persona, framing rules, and anti-patterns.
  - `.hase/harness/memory_tools.py` (*editable guidance*): Python retrieval script (`build_memory_context(query, memories)`) formatting past mistakes, constraints, and preferences into context.
  - `.hase/harness/critic.py` (*editable local evaluator $E_{\text{loc}}$*): Local rubric scorer (`score_response(query, response, memories)`), anchored by your feedback ($E_{\text{real}}$) via `.hase/mismatches.jsonl` ($\mathcal{M}$).
  - `.hase/memories.jsonl`, `.hase/episodes.jsonl`, `.hase/priors.json`, and `.hase/snapshots/` (versioned backups for `/rollback`).
- **Project-Aware & Note-Drafting Tools (`hase/agent/workspace_tools.py`)**:
  - Safely inspects project files (`ws_ls`, `ws_read`, `ws_grep`), drafts Markdown design docs into `notes/` (`write_note`), and records durable constraints (`remember`).
- **Hybrid Interaction & Self-Evolution (`hase/agent/repl.py`, `hase/agent/evolver.py`)**:
  - **1-on-1 chat** automatically detects natural critiques in your follow-ups (*"too generic"*, *"misses constraint X"*), distills reusable mistake lessons, and logs critic mismatches when `critic.py` overrated a flawed turn.
  - **Semantic + Programmatic `critic.py` (`judge_rubric`)**: Pre-injects a SHA-256 cached `judge_rubric(rubric, query, response, memories)` helper inside `critic.py` so HASE can evolve structured semantic rubrics alongside deterministic Python checks to resolve subtle domain mismatches in $\mathcal{M}$.
  - **True Held-Out Replay Validation**: Splits historical queries in `.hase/episodes.jsonl` into a rollout challenge prompt and a held-out validation slice, regenerates answers (`temp=0`) under candidate (`prompt.md`, `memory_tools.py`) patches, and scores them with the aligned `critic.py`.
  - **Live PyTorch Neural Policy Head (`hase/agent/neural_head.py`)**: Trains a residual MLP `PolicyValueNet` (`.hase/neural_head.pt`) via Smooth-L1 GRPO reward regression + Bradley-Terry pairwise preference loss, routing 1-on-1 lenses and re-weighting `/fanout` candidates immediately alongside remote Strata inference.
  - **Zero-Copy PyTorch LoRA GRPO Trainer & PEFT Exporter (`hase/agent/lora_trainer.py`)**: Optimizes `LoRALinear` adapters on `.hase/trajectories.jsonl` using `disable_lora` zero-copy reference log-probs and exports standard PEFT `adapter_model.safetensors` + `adapter_config.json` to `.hase/adapters/latest/`, with hot-swap reload hooks for vLLM, `llama-server`, or Strata webhooks (`--lora-reload-url`).
  - **Native Agent Plugin & EGM Goldfish Support (`hase/agent/plugins.py`)**: Automatically discovers plugins under `~/.gemini/config/plugins/` and `<workspace>/.agents/plugins/` (including Google's **Elephant-Goldfish Model** `egm`), exposes skill workflows (`/egm-brainstorm`, `/egm-draft`, `/egm-review`, `/egm-review-loop`, `/egm-resolve`, `/egm-lite`, `/egm-drift-report`, `/egm-bootstrap` and `/egm:*` aliases), resolves plugin-root standards (`resources/document_standards/*.md`), and executes parallel, fresh-context, strictly read-only **Goldfish** subagents via `<invoke_subagent>`.

### Installation & Launching `hase-chat` / `hase-lora`

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Configure your OpenAI-compatible vLLM / llama-server / Strata endpoint:
cp .env.example .env
# Edit .env (or ~/.config/hase/env) with STRATA_BASE_URL, STRATA_API_KEY, and STRATA_MODEL

# Launch interactive self-evolving REPL in any project workspace:
.venv/bin/hase-chat --workspace /path/to/your/project --auto-evolve

# Optional: Install Google's Elephant-Goldfish Model (EGM) plugin (auto-discovered by hase-chat):
git clone https://github.com/google/elephant-goldfish-model ~/.gemini/config/plugins/egm
# (or via Antigravity CLI: `agy plugin install https://github.com/google/elephant-goldfish-model`)

# Standalone offline PyTorch LoRA GRPO export from logged session trajectories:
.venv/bin/hase-lora --workspace /path/to/your/project --model gpt2 --rank 8 --epochs 3
```

Key REPL features & slash commands: multi-line copy/paste at `🧠 you>` (bracketed + burst paste, `Alt+Enter`/`Ctrl+J`, trailing `\`, `"""..."""`, or `/paste`), `/plugins`, `/skill [off|<name>]`, `/egm-brainstorm`, `/egm-draft`, `/egm-review`, `/fanout`, `/latent [seq|hier] [--steps N]`, `/pick`, `/mistake`, `/good`, `/evolve [optional_lora_model]`, `/train-lora [model]`, `/history`, `/remember`, `/shell`, `/harness`, `/memories`, `/mismatches`, `/save <file.md>`, `/notes`, `/rollback`, `/status`, `/help`, `/quit`.

