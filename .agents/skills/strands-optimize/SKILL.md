---
name: strands-optimize
description: Optimize specialist prompts, models, effort, and config knobs in this repo offline using `strands-evals optimize` (@tunable factories, 20+ case experiments, quality guards, and best.diff promotion).
---

# strands-optimize

Use this skill to systematically tune a specialist's `system_prompt`, model choice, or configuration against an evaluation experiment using `strands-agents-evals[optimization]` instead of hand-editing prompts by guesswork.

Reference upstream skill: https://github.com/strands-agents/evals/tree/main/.agents/skills/optimize

## Steps

1. **Install the optimization extra in your dev environment**
   ```bash
   uv pip install 'strands-agents-evals[optimization]>=1.12.0'
   strands-evals optimize run --help
   ```
   *(Keep evaluation scripts and run outputs out of `src/`, e.g., under `optimization/`, and add `optimization/runs/` to `.gitignore`.)*

2. **Create a `@tunable` factory for the specialist you want to optimize**
   - Put the factory in `optimization/optimize_agents.py`. Because Strands agents run in-process and emit OpenTelemetry GenAI spans natively, usage metrics and trace-level evaluators work without an extra instrumentor.
   ```python
   from strands import Agent
   from strands_evals.optimization import OneOf, TextValue, tunable

   from multi_agent_setup.agents.specialists.task_agent import build_task_agent_spec
   from multi_agent_setup.config import Settings
   from multi_agent_setup.models.factory import ModelProviderFactory

   _BASE_SPEC = build_task_agent_spec()

   @tunable(
       system_prompt=TextValue(),
       model_id=OneOf("us.anthropic.claude-sonnet-4-20250514-v1:0", "gemini-2.5-flash"),
   )
   def create_task_agent(
       system_prompt: str = _BASE_SPEC.system_prompt,
       model_id: str = "gemini-2.5-flash",
   ) -> Agent:
       settings = Settings(specialist_model_id=model_id)
       model = ModelProviderFactory(settings).build(role="specialist")
       return Agent(system_prompt=system_prompt, model=model, callback_handler=None)
   ```
   - Use `JsonField(path, pointer, Int|Float|OneOf)` when tuning values in a JSON config file.

3. **Build an experiment with at least 20 representative cases**
   - Save an `Experiment(cases=[...], evaluators=[...])` with `experiment.to_file("optimization/experiment.json")`.
   - Use **20+ cases** so train/validation/test splits have enough signal to compare candidates reliably.
   - When optimizing for cost or latency (fewer tokens / faster turns), always add a **relative quality guard** (e.g., keep Helpfulness within 0.1 of baseline) so a cheaper but lower-quality variant cannot win.

4. **Run (and optionally resume) the optimization**
   ```bash
   strands-evals optimize run optimization/experiment.json \
     --agent optimization/optimize_agents.py:create_task_agent \
     --rich
   ```
   - Browse results live or afterward with `strands-evals ui`.
   - If a run is interrupted or hits a proposer error, resume without re-running completed trials:
     ```bash
     strands-evals optimize resume <RUN_DIR> --rich
     ```

5. **Promote winning changes into `src/`**
   - Inspect `<RUN_DIR>/best.diff`, `<RUN_DIR>/best.values.json`, and the held-out test 90% confidence interval.
   - Only apply changes when the test interval shows a real gain (above 0). Copy the winning prompt or model choice back into `src/multi_agent_setup/agents/specialists/<specialist>.py` or `.env.example`, then re-run `uv run pytest -v`.
