# Strands Capabilities Not Yet Used in This Template

This template deliberately keeps the core small: one orchestrator, pluggable specialists
(`SubagentRegistry`), loop hooks/middleware, decision gates, cloud storage, and memory/RAG.
This guide lists the remaining Strands capabilities you can opt into, explains how each one
works, and shows **where it plugs into this repo**.

> Verified against `strands-agents==1.69.0` (installed in `.venv`) and the official Strands docs
> (via the `strands-agents-mcp-server` configured in `.mcp.json`). Re-check APIs when you upgrade.

| # | Capability | Skill | Package / module | Typical plug-in point in this repo |
|---|---|---|---|---|
| 1 | [Sandbox](#1-sandbox) | [`strands-sandbox`](.agents/skills/strands-sandbox/SKILL.md) | `strands.sandbox` | `Agent(sandbox=...)` in `agents/registry.py` / `agents/orchestrator.py` |
| 2 | [Vended (built-in) tools](#2-vended-built-in-tools) | [`strands-vended-tools`](.agents/skills/strands-vended-tools/SKILL.md) | `strands.vended_tools` | `SubagentSpec.tools_builder` |
| 3 | [Vended plugins](#3-vended-plugins) | [`strands-vended-plugins`](.agents/skills/strands-vended-plugins/SKILL.md) | `strands.vended_plugins` | `SubagentSpec.plugins_builder` |
| 4 | [Swarm & Graph](#4-swarm--graph-multi-agent-patterns) | [`strands-swarm-graph`](.agents/skills/strands-swarm-graph/SKILL.md) | `strands.multiagent`, `vended_tools.swarm/graph` | New specialist, or tool on the orchestrator |
| 5 | [Self-improving agents](#5-self-improving-agents) | [`strands-self-improving`](.agents/skills/strands-self-improving/SKILL.md) | `Agent(load_tools_from_directory=...)` + custom tools | Dedicated, sandboxed specialist |
| 6 | [Strands Stash](#6-strands-stash) | [`strands-stash`](.agents/skills/strands-stash/SKILL.md) | `strands-stash-memory-manager` | `SubagentSpec.memory_manager_builder` |
| 7 | [Optimization (Strands Evals)](#7-optimization-with-strands-evals) | [`strands-optimize`](.agents/skills/strands-optimize/SKILL.md) | `strands-agents-evals[optimization]` | Offline, against a factory that builds a specialist |
| 8 | [Strands Harness](#8-strands-harness-create_harness) | [`strands-harness`](.agents/skills/strands-harness/SKILL.md) | `strands-harness` | Alternative to hand-built `Agent(...)` |

---

## 1. Sandbox

### What it is
A `Sandbox` (`strands.sandbox.base.Sandbox`) is an **execution backend** with six operations:
`execute_streaming`, `execute_code_streaming`, `read_file`, `write_file`, `remove_file`,
`list_files`. Sandbox-aware tools call these instead of touching the OS directly, so the same
tool can run on the host, in a container, or on a remote machine.

### Key facts
- **Every agent always has a sandbox.** `Agent.__init__` resolves
  `sandbox or NotASandboxLocalEnvironment()`. The default runs commands and file operations
  **directly on the host with no isolation**, using the process's permissions and `os.environ`.
- **A sandbox doesn't grant or remove capabilities.** It only decides *where* sandbox-aware
  tools run. An agent can only touch the filesystem or shell if you register a tool that does so.
- **Only sandbox-aware tools are routed:** `shell`, `read`, `write`, `edit`, `python_repl`
  (and the deprecated `file_editor`/`bash`). Your own `@tool` functions that call `open()`,
  `subprocess`, or cloud SDKs **bypass the sandbox** unless they call
  `tool_context.agent.sandbox.<op>(...)` explicitly.
- Tools resolve the sandbox either **at creation** (`make_shell(sandbox=box)`) or **at call time**
  (`tool_context.agent.sandbox`).

### Implementations shipped in the SDK
| Class | Behaviour |
|---|---|
| `NotASandboxLocalEnvironment` | Default host pass-through. Local, trusted development only. |
| `strands.sandbox.docker.DockerSandbox(container, working_dir=None, user=None)` | `docker exec` into an **already running** container. `get_tools()` auto-registers `sandbox_shell` and `sandbox_file_editor`. |
| `strands.sandbox.ssh.SshSandbox(host, working_dir=..., identity_file=None, port=22, ...)` | Runs commands on a remote host via OpenSSH, with an allowlist of SSH options. |
| `PosixShellSandbox` (abstract) | Subclass and implement only `execute_streaming` to wrap your own runtime (microVM, Cloud Run job, code interpreter service, ...). |

```python
from strands import Agent
from strands.sandbox.docker import DockerSandbox
from strands.vended_tools import read, shell

agent = Agent(
    sandbox=DockerSandbox("session-1234", working_dir="/workspace", user="1000"),
    tools=[shell, read],  # both now run inside the container
)
```

### Where it fits here
- Today no agent passes `sandbox=` and none registers shell/file tools, so the host default is harmless.
- When you add shell/file/code tools for multi-tenant traffic, create a **per-session sandbox**
  (for example a short-lived container per `session_id`), add it to `SubagentBuildContext`, and pass
  `sandbox=ctx.sandbox` in `SubagentRegistry._build_single_tool`. Follow the existing
  `create_storage` / `create_knowledge_memory_manager` factory pattern
  (`MAS_SANDBOX_BACKEND=none|docker|ssh`).

---

## 2. Vended (built-in) tools

Pre-built tools that ship with `strands-agents` under `strands.vended_tools`. Each has a ready
instance and a `make_<tool>(...)` factory for limits, allowlists, names, or a bound sandbox.

| Tool | Purpose | Notes |
|---|---|---|
| `shell` / `make_shell` | Run a command (fresh shell per call, default timeout 120 s) | Sandbox-routed |
| `read` / `make_read` | Read a file as numbered lines, or images/PDF/Office files as media | Sandbox-routed |
| `write` / `make_write` | Create or overwrite a file | Sandbox-routed |
| `edit` / `make_edit` | Replace an exact string that appears exactly once | Sandbox-routed |
| `python_repl` / `make_python_repl` | Run Python (fresh process per call) | Sandbox-routed |
| `http_request` / `make_http_request` | Raw HTTP calls; factory accepts a configured `httpx.AsyncClient` | |
| `web_fetch` / `make_web_fetch` | Fetch a URL and return cleaned content | Extra: `strands-agents[web-fetch]` |
| `make_mcp_router` | Connect to MCP servers on a developer-set allowlist at runtime | Alternative to eager `MCPClient`s |
| `make_a2a_client` | Discover and message remote A2A-protocol agents | Extra: `strands-agents[a2a]` |
| `notebook` / `make_notebook` | Session-scoped scratchpad backed by `Agent.state` | |
| `handoff_to_user` / `make_handoff_to_user` | Interrupt the loop for human-in-the-loop input | |
| `stop` / `make_stop` | Model ends the loop cooperatively (`stop_reason == "cancelled"`) | |
| `sleep` / `make_sleep` | Bounded, cancellable pause | |
| `subagent` / `make_subagent` | Delegate a task to an isolated child agent | See section 4 |
| `swarm` / `make_swarm` | Model builds and runs a handoff-based team | See section 4 |
| `graph` / `make_graph` | Model builds and runs a DAG of agents | See section 4 |
| `file_editor`, `bash` | **Deprecated.** Use `read`/`write`/`edit` and `shell` | |

```python
from strands.vended_tools import handoff_to_user, make_http_request, notebook

# agents/specialists/task_agent.py
tools_builder=lambda ctx: [
    read_working_memory,
    write_working_memory,
    notebook,
    handoff_to_user,
    make_http_request(),
    *ctx.mcp_clients,
],
```

> The older `strands-agents-tools` PyPI package is **deprecated**. Use `strands.vended_tools`.

---

## 3. Vended plugins

Plugins change *how* the loop behaves rather than adding a callable tool. Attach them via
`SubagentSpec.plugins_builder` (specialists) or the `plugins=[...]` list in
`AgentSystemFactory.build_orchestrator`.

| Module | Exports (selection) | What it does |
|---|---|---|
| `strands.vended_plugins.skills` | `AgentSkills`, `Skill`, `SkillSource` | Loads [AgentSkills.io](https://agentskills.io)-style `SKILL.md` folders and exposes them to the agent on demand |
| `strands.vended_plugins.todos` | `Todos`, `TodoItem` | Task checklist (`todo_write`) for multi-step work |
| `strands.vended_plugins.context_offloader` | `ContextOffloader`, `FileStorage`, `InMemoryStorage`, `S3Storage` | Moves bulky tool results out of the context window into storage |
| `strands.vended_plugins.context_injector` | `ContextInjector`, `InjectionTrigger` | Injects extra context at chosen points in the loop |
| `strands.vended_plugins.goal` | `GoalLoop`, `Validator`, `JudgeConfig` | Iterative refinement against a validator or LLM judge |
| `strands.vended_plugins.steering` | `SteeringHandler`, `LLMSteeringHandler`, `Proceed`, `Guide`, `Interrupt` | Steers or blocks tool and model actions with policies |
| `strands.vended_plugins.cost_estimator` | `GenAIPricesEstimator`, `CostEstimate` | Estimates per-call cost. Extra: `strands-agents[cost-estimator]` |

`context_offloader` and `cost_estimator` pair well with the existing `AgentLoopTracerPlugin`
telemetry when you load-test on AWS/GCP. `steering` and `goal` complement the decision gates in
`decisions/plugin.py`.

---

## 4. Swarm & Graph (multi-agent patterns)

This template uses the **agents-as-tools** pattern: the orchestrator calls specialists as tools
and stays in control. Strands has two other patterns.

| Pattern | Control flow | Best for |
|---|---|---|
| Agents-as-tools (current) | Orchestrator decides every delegation | Predictable routing, easy tracing |
| **Swarm** (`strands.multiagent.Swarm`) | Agents **hand off** to each other autonomously | Open-ended collaboration (research → write → review) |
| **Graph** (`strands.multiagent.GraphBuilder`) | Explicit DAG with edges and conditions | Deterministic pipelines, fan-out/fan-in |

### Developer-defined swarm / graph
```python
from strands.multiagent import GraphBuilder, Swarm

swarm = Swarm(
    [researcher, writer, reviewer],     # nodes
    entry_point=researcher,
    max_handoffs=10,
    max_iterations=15,
    execution_timeout=300.0,
    node_timeout=120.0,
)
result = await swarm.invoke_async("Write a brief on vector databases")

builder = GraphBuilder()
builder.add_node(researcher, "research")
builder.add_node(writer, "write")
builder.add_edge("research", "write")
builder.set_entry_point("research")
graph = builder.build()
```

### Model-defined swarm / graph / subagent (vended tools)
The model designs the team at runtime. You restrict its freedom with **axis policies** from
`strands.multiagent`: `Inherit()` (copy the parent's value, hidden from the model), `Fixed(value)`
(pinned, hidden), `Open()` (model writes free text), `Choice([...])` (model picks), plus `Preset`
bundles.

```python
from strands.multiagent import Choice, Fixed, Inherit, Preset
from strands.vended_tools import make_swarm

team = make_swarm(
    presets={
        "researcher": Preset(instructions="You gather information.", description="Research"),
        "writer": Preset(instructions="You write clear prose.", description="Writing"),
    },
    default_preset="researcher",
    tools=Inherit(),
    model=Fixed("us.amazon.nova-pro-v1:0"),
    max_agents=5,
    max_handoffs=10,
    max_iterations=15,
    execution_timeout=300.0,
    node_timeout=120.0,
)
```

### Where it fits here
- **Swarm as a specialist:** write a `SubagentSpec` whose tool wraps `Swarm.invoke_async(...)`.
  The orchestrator then delegates complex collaborative tasks to the swarm like any other specialist.
- **Model-defined teams:** add `make_swarm(...)` / `make_graph(...)` / `make_subagent(...)` to a
  specialist's `tools_builder`. Always set the caps (`max_agents`, `max_handoffs`, timeouts) and use
  `Fixed(...)` for the model and tools in production to keep cost and blast radius bounded.

---

## 5. Self-improving agents

Source: [Self-Improving Agent Workshop (Python)](https://strandsagents.com/examples/python/self-improving-agents/)
(adapted from AWS Summit session AIM308). It grows a 20-line agent in six steps:

| Step | Capability | Mechanism |
|---|---|---|
| 0 | Baseline | `Agent` + one tool |
| 1 | **Self-extending:** writes its own tools | `Agent(load_tools_from_directory=True)` hot-reloads `./tools/*.py` |
| 2 | **Self-modifying:** rewrites its own prompt | Custom `system_prompt` tool persists a new prompt to disk |
| 3 | **Self-learning:** remembers across sessions | Amazon Bedrock AgentCore Memory (semantic, per actor) |
| 4 | **Autonomous:** works while idle | Ambient background loop + scheduler that injects findings |
| 5 | **Deployed** | Amazon Bedrock AgentCore Runtime |

### How it maps onto this template
- **Self-learning** is already supported: `MAS_USER_MEMORY_BACKEND` wires a Strands `MemoryManager`
  per user (`memory/factory.py`). Swap in AgentCore Memory as another backend if needed.
- **Self-extending / self-modifying** need write access to code and prompts. Run them only in a
  **dedicated specialist with a per-session sandbox** (section 1), never on the shared API process.
  Persist prompt changes to `Storage` (DynamoDB/Firestore) rather than local disk so they survive
  container restarts and scale-out.
- **Autonomous** loops belong in a separate worker (Cloud Run job, ECS task, AgentCore Runtime), not in
  the request/response FastAPI service.

> **Prefer measured improvement:** combine self-modification with section 7 (Evals Optimizer) so
> changes are kept only when they score better on an experiment, rather than trusting the agent's
> own judgement.

---

## 6. Strands Stash

Source: [Stash overview](https://strandsagents.com/docs/user-guide/stash/overview/) and
[Stash for Strands Agents](https://strandsagents.com/docs/user-guide/stash/integrations/strands-agents/).

### What it is
A **stateful workspace** that mounts your context sources as **one directory of files**:
AgentCore Memory, knowledge bases, web search, AWS Context, MCP servers, or plugin-served stores.
A small local daemon writes records and results as Markdown/JSON under a mount point. The agent reads
them with familiar file tools (`ls`, `cat`, `grep`, `jq`, `read`), so full results stay **outside**
the context window until needed.

| Capability | Effect |
|---|---|
| One interface | Every source is a folder plus a `_sources/` page explaining how to search it |
| Hydration | Each source chooses what a session starts with |
| Progressive disclosure | Compact previews first; full result files stay on disk within mount limits |
| Managed workspace | Refresh, expiry, and compaction keep the mount bounded |
| Local memory | Agent notes that survive compaction and sessions |
| Feedback loops | Turns and notes are written back to a writable source |

### Using it with Strands
```bash
pip install strands-stash-memory-manager
stash create ops --config stash.toml && stash status ops   # wait for state: ready
```
```python
from stash_strands import StrandsStash
from strands import Agent
from strands.vended_tools import read

agent = Agent(
    tools=[read],  # needed so the agent can open files that a search returns
    memory_manager=StrandsStash(config_path="stash.toml", session_id="inc-4412", mount_name="ops"),
)
```
`StrandsStash` adds steering and a mount digest to the system prompt, provides the `search`,
`status`, and `save_note` tools (plus one tool per source), and writes turns back.

### Where it fits here, and the constraint
- Plugs in as a `MemoryManager` through `SubagentSpec.memory_manager_builder`, the same seam the
  `retrieval_agent` uses for Bedrock KB / Vertex RAG.
- **Stash runs on single-tenant compute** (laptop, container, AgentCore Runtime session, Strands Box
  sandbox). *One shared instance for many users isn't supported.* That conflicts with this template's
  shared multi-tenant FastAPI process, so use it in per-session runtimes (AgentCore Runtime, or one
  container per session), not in the shared API pod.
- Use it when tasks are long, results are large, or the agent revisits earlier results. For short tasks
  with small results, direct tools/RAG (the current setup) are simpler.

---

## 7. Optimization with Strands Evals

Sources: the [`optimize` agent skill](https://github.com/strands-agents/evals/tree/main/.agents/skills/optimize)
and [optimization entry routes](https://strandsagents.com/docs/user-guide/evals-sdk/optimization/entry_routes/).

### What it is
`strands-evals optimize` tunes an agent the way you'd train a model. It runs rollouts of candidate
configurations (instructions, model, effort, caching, context manager, skills, JSON config fields)
against an **experiment** (cases + evaluators), proposes new versions, and reports which one wins.
The winner is checked on held-out test cases with a 90% interval. It doesn't edit your code: it writes
`best.diff` and `best.values.json` for you to apply.

### Route for this template: a tunable factory
```python
from strands import Agent
from strands_evals import Case, Experiment
from strands_evals.evaluators import HelpfulnessEvaluator
from strands_evals.optimization import Optimizer, TextValue, tunable

@tunable(system_prompt=TextValue())
def create_task_agent(system_prompt="You are a focused task-execution specialist."):
    return Agent(system_prompt=system_prompt, callback_handler=None)

experiment = Experiment(
    cases=[Case(name=f"q{i}", input=f"Representative request {i}") for i in range(20)],
    evaluators=[HelpfulnessEvaluator()],
)
optimizer = Optimizer(experiment, create_task_agent)
```
```bash
python -m pip install 'strands-agents-evals[optimization]>=1.12.0'
strands-evals optimize run experiment.json --agent optimize_agents.py:create_task_agent
strands-evals ui   # browse runs
```

Other markers include `OneOf(...)` (choices), and `JsonField(path, pointer, Int|Float|OneOf)` for
fields in a JSON config. Factories can also take a custom **rollout** (multi-turn or simulated users)
and an **environment** (per-trial resources such as a sandbox).

### Practical guidance (from the skill)
- Use **20+ cases**. Fewer cases make version comparisons unreliable.
- Set **guards**, for example "Helpfulness no more than 0.1 below today's score", when optimizing
  for fewer tokens or lower latency, so a cheaper but worse version can't win.
- Usage metrics and trace-level evaluators need a **Strands agent running in-process**. Strands emits
  the OpenTelemetry GenAI spans the optimizer reads, so no extra instrumentor is needed.
- Runs can be **resumed** (`strands-evals optimize resume <RUN_DIR>`) after a kill or a proposer error.

### Where it fits here
Optimize each specialist **offline**: expose a `@tunable` factory that builds it with the same model
and tools as `SubagentSpec`, then copy the winning `system_prompt` back into the spec
(`agents/specialists/*.py`). Keep experiments and run folders out of `src/`, for example under
`optimization/` (add `optimization/runs/` to `.gitignore`).

---

## 8. Strands Harness (`create_harness`)

`strands-harness` is a fully assembled agent on top of the SDK. It returns a standard Strands `Agent`
with benchmarked defaults:

- **Built-in tools (on by default):** `shell`, `read`, `write`, `edit`, `web_fetch`, `web_search`,
  `programmatic_tool_caller`, `subagent`. Select them with `builtin_tools=[...]`; `[]` disables all.
- **Built-in plugins:** `environment` (platform, date, working directory, `AGENTS.md`); `todos` is opt-in.
- Context management/offloading, prompt caching, file-based memory, sessions, and Agent Skills loading.

```python
from strands_harness import create_harness

agent = create_harness(
    instructions="You are a support assistant.",
    tools=[get_ticket],
    builtin_tools=["read", "web_fetch"],
)
```

**Relation to this template:** this repo builds agents by hand with the SDK so every layer stays explicit
and cloud-portable. The harness is a good fit for a single, coding- or research-style specialist. Build
it inside a `SubagentSpec` and expose it as a tool. Remember its shell and file tools run on the host
unless you pass a sandbox (section 1).

---

## Further reading
- Vended tools: https://strandsagents.com/docs/user-guide/sdk/tools/vended-tools/
- Sandbox: https://strandsagents.com/docs/user-guide/sdk/sandbox/
- Swarm tool: https://strandsagents.com/docs/user-guide/sdk/tools/vended-tools/swarm/
- Self-improving agents: https://strandsagents.com/examples/python/self-improving-agents/
- Stash: https://strandsagents.com/docs/user-guide/stash/overview/
- Evals optimize skill: https://github.com/strands-agents/evals/tree/main/.agents/skills/optimize
- Strands harness: https://strandsagents.com/docs/user-guide/harness/
