# Changelog

## 0.5.10 — 2026-12-30

- After updating, run `falcon migrate` to copy your Hugging Face models into
  the shared team cache. Later updates offer this automatically.
- Jobs use the team's shared Hugging Face and uv caches on BeeGFS by default.
  Falcon sets `HF_HOME`, `HF_XET_CACHE`, `UV_CACHE_DIR` and
  `UV_LINK_MODE=copy` when you are in the `ai-team` group and the job mounts
  `/media/beegfs-new`.
- Your own cache settings still win. If `~/.falconrc` sets `HF_HOME`,
  `HUGGINGFACE_HUB_CACHE` or `UV_CACHE_DIR`, `falcon migrate` shows the lines and
  offers to remove them so your jobs use the shared cache. Set `runtime.shared_caches: false` to opt out.
- `falcon migrate` can also point your zsh and bash terminals at the shared
  caches. It shows the lines first, backs up your files, and is optional.
  Afterwards open a new terminal, or `source` your `.zshrc` or `.bashrc`.
- `falcon migrate` lists the models it found, their sizes and where they would
  go, and copies nothing until you approve. Gated models are asked about
  separately. Private models, datasets and your login token are never copied.
- `falcon migrate` can then delete your own copies to free space. It asks first
  and checks the team copies in full. Run it when no job is using your cache; it
  refuses while you have unfinished Falcon jobs. Scripts with an old cache path
  written in them stop working, so load those models by name.
- `falcon migrate` reads caches written by any `huggingface_hub` version.
- Your Hugging Face login stays personal. Falcon points `HF_TOKEN_PATH` at
  `~/.cache/huggingface/token`. `huggingface_hub` older than 0.23 ignores that
  setting: do not log in from such an environment, because the token would be
  saved in the shared cache. Pass `HF_TOKEN` or upgrade instead.

## 0.5.9 — 2026-12-21

- Eviction warnings follow the cluster's new policy. H100 and PRO6000 GPUs
  are at risk below 75% GPU utilization or below 60 GiB of VRAM in use per
  GPU. A6000 and 2080 Ti GPUs are at risk only below 10% GPU utilization;
  their VRAM no longer counts. Before, VRAM was judged as a percentage of the
  card against the same floor as utilization.
- Dashboard shows VRAM as GiB per GPU in job details and in the eviction
  warning, for example `VRAM 48.0 GiB/GPU < 60 GiB`.
- The VRAM floor is a new GPU preset setting, `minimum_vram_gib`. Existing
  configurations pick up the defaults automatically; no setup is needed.
- Fixed resource service downtime. The shared service on node1 now restarts
  on its own after a reboot, crash or hang, and comes back within seconds.
  Before, a restarted service could fail with "Address already in use" for
  up to a minute.
- If you read Falcon's JSON in scripts: `falcon metrics` now reports
  `utilization.vram_gib_per_gpu`, and `eviction_policy` reports
  `minimum_average_vram_gib_per_gpu` (null for A6000 and 2080 Ti) in place of
  `minimum_average_vram_utilization_percent`. The agent `job_metrics` tool
  reports `vram_average_gib`, `vram_ema_gib`, `gpu_floor_percent` and
  `vram_floor_gib` in place of `vram_average_percent` and `vram_ema_percent`.

Run `falcon update` to refresh the agent skills, then reconnect Falcon MCP in
your coding agent.

## 0.5.8 — 2026-12-15

- Resources: when the shared resource service on node1 stops responding, the
  header now shows "RESOURCE SERVICE DOWN: data from <time>, please report it"
  in red, instead of silently showing an old snapshot. It clears by itself
  once the service is back.
- The resource service no longer slowly piles up stuck connections from
  clients that have gone away, which could eventually make it hang. Ctrl+C
  and `kill` now stop it straight away, and `kill -USR1` prints what it is
  doing for troubleshooting.

Update the resource service on node1 before upgrading clients. Older
services make the new warning flash briefly during quiet periods.

## 0.5.7 — 2026-11-25

- Jobs whose command or environment contains values like `2e-3` or `1e5` now
  submit correctly. Before, Kubernetes read them as numbers and refused the
  Job.
- When Kubernetes refuses a request, your agent now sees Kubernetes' actual
  error and can fix the request, instead of being told "Kubernetes is
  unavailable".

Reconnect Falcon MCP in your coding agent after upgrading.

## 0.5.6 — 2026-11-23

- Resources: press `p` to see the pending queue. The Namespace/Workload table
  switches to Jobs waiting for each GPU type (H100, A6000, 2080Ti, …) in
  estimated order, so you can see where your Job is in line. Your Jobs are
  marked `▸`. Press `p` again to go back. Pies and history are unchanged.
- Resources: each press of `c` now gives namespaces a new random set of
  colours.

The pending queue needs the updated resource service on node1. Until it is
redeployed, the queue view shows "Queue unavailable".

## 0.5.5 — 2026-11-23

- Ask your agent to run a Job on a specific node, or ask which GPUs are free
  right now across all GPU types. By default, Jobs still go to any matching
  node.
- Cancel several Jobs in one request, for example "cancel all my sweep-* jobs".
- Mistakes such as an unknown GPU name now get a clear explanation instead of
  "Kubernetes is unavailable".
- Dashboard opens faster and feels more responsive, and stays smooth over slow
  or laggy SSH connections because it sends far less screen data.
- Dashboard: press `v` to see how much GPU memory each namespace has reserved
  instead of GPU counts, and `c` to change namespace colours.
- `--pin-node` is replaced by `--node NAME`. Update any scripts that use it.

Reconnect Falcon MCP in your coding agent after upgrading.

## 0.5.4 — 2026-11-17

- Coding agents can now restart running and queued Jobs directly, keeping the
  same Job name. Falcon saves available logs, stops the old run, and launches
  its replacement with a new run ID. Agents can include a short issue/fix
  summary, and Dashboard keeps the earlier run's captured logs available.
- Long commands and inline scripts no longer disconnect Falcon MCP when a
  submission exceeds 64 KiB. The connection remains usable for later calls.
- Internal tool failures now produce a short, actionable message instead of
  exposing lengthy diagnostics to your agent. Temporary Kubernetes failures
  still retry internally for up to 60 seconds; if recovery fails, the agent
  receives an unavailable/try-again-later message. Invalid requests and missing
  resources retain concise explanations.
- Updated the Falcon agent skill to describe restarting active Jobs.
  `falcon update` refreshes existing Falcon-managed skills automatically.

After upgrading, reconnect Falcon MCP in your coding agent to load the fixes.
Retry interrupted submissions with the original submission key so an accepted
Job is not accidentally duplicated.

## 0.5.3 — 2026-11-04

- Dashboard uses less CPU when watching many Jobs, especially while Jobs are
  waiting for resources. Repeated scheduler updates no longer rebuild unchanged
  Job rows, and reading the inventory avoids unnecessary copying. Job status
  changes and new events still update the dashboard.
- Fixed a timing-sensitive dashboard test that could fail CI on Python 3.11
  and 3.12 before Job data finished loading.

Reopen Dashboard after upgrading to use the performance improvements.

## 0.5.2 — 2026-11-03

- Share a server running in a Falcon Job with other workloads inside your
  cluster. Your coding agent can create an internal address for an inference
  API or web app, inspect it, or remove the address without stopping the Job.
  These endpoints are internal-only, never public. Your agent checks whether
  the application is responding separately.
- Temporary Kubernetes connection problems no longer immediately interrupt
  your agent's work. Falcon retries for up to 60 seconds before asking the
  agent to tell you the cluster is unavailable. A connection problem does not
  mean your Job failed, and retries do not create duplicate Jobs.
- Type less and let Tab fix command typos: use `falcon dash` or `falcon res`,
  and press Tab after `falcon resuo` to complete `falcon resources`. Any unique
  command prefix works. **Shortcut change:** use `cl` for clean and `me` for
  metrics; `c` and `m` now match multiple commands, so type more letters or
  press Tab to choose.
- Progress bars no longer fill your agent's log responses with repeated lines.
  Falcon shows the latest progress update while keeping ordinary messages,
  making both current and archived logs easier to read.
- Dashboard is less distracting: the Job name in Resource Usage stays visible
  when you click between panes, and Pod details appear once on the Logs border.
  Reading older terminal output no longer unexpectedly jumps you back to the
  bottom when new output arrives.
- Coding agents now have instructions for internal server addresses and a
  simpler CPU-only workflow: submit directly with the CPU and memory needed,
  without a separate planning step or GPU settings.

After upgrading, open a new terminal or reload Falcon's shell completion,
reconnect Falcon in your coding agent, and reopen Dashboard to load the changes.
`falcon update` also refreshes your existing Falcon-managed agent skills.

## 0.5.1 — 2026-10-29

- Fixed an MCP event-loop freeze while preparing failure logs: when log metadata
  exceeded the remaining response budget, trimming could loop forever, consume
  a CPU core, and prevent all later tools, cancellations, and watches from
  progressing. Trimming now drops entries and oversized metadata when necessary
  and includes its truncation marker in the response budget. Restart your MCP
  connection after upgrading so the running server uses the fix.
- Updated MCP and legacy agent skills to encourage maximizing GPU compute and
  VRAM utilization through workload tuning while keeping CPU and host-memory
  requests appropriate to the task. The MCP skill explicitly recommends one
  `wait_for_events` call for multiple Jobs sharing filters and scheduling policy,
  with a shared cursor for continuation.
- `falcon update` automatically refreshes existing Falcon-managed skills with
  this guidance, preserving MCP or legacy mode. User-edited and unmanaged skills
  remain protected. Run `falcon setup` to install agent integration if you have
  not configured it yet.
- Fixed parsing of Kubernetes log timestamps with nanosecond precision on
  Python 3.10 while retaining precise incremental log cursors.
- Fresh configurations now include `/media/beegfs-new` as a default mount at the
  same container path. Existing explicit mount lists remain unchanged; add the
  path through `falcon setup` if needed.
- Reorganized the README around installation, workloads, Dashboard, Resources,
  and coding agents, with detailed controls in the documentation and an updated
  TODO checklist for Falcon Sandbox and shared vLLM.

## 0.5.0 — 2026-10-26

This release consolidates the agent-managed Job lifecycle, event-driven
Dashboard updates, and MCP setup work merged since `0.4.7`. It is the first
release where Falcon's MCP support is part of the normal installation and is
intended to be used as the primary interface for coding agents that manage
long-running Jobs.

### MCP setup and agent workflow

- Falcon now includes the MCP SDK in the normal installation. The MCP server
  runs as a local stdio process, uses the user's existing kubeconfig and
  configured namespace, and does not reserve cluster resources or grant extra
  Kubernetes permissions.
- `falcon setup` can configure Falcon MCP for Codex, Claude Code, and OpenCode,
  with safe config merges, timestamped backups, dry-run support, and a prompt
  before client files are changed. The MCP-first skill is installed by default;
  `--skill-mode legacy` remains available for users who intentionally want the
  direct-CLI workflow.
- After upgrading to `0.5.0`, run `falcon setup` again so Falcon can install or
  refresh the MCP entry and the managed agent skill. Setup preserves edited or
  unmanaged files and records whether each existing agent uses MCP or legacy
  mode. `falcon update` refreshes already-managed skills without opting new
  agents in unexpectedly.
- Added `falcon mcp config` snippets for all supported clients and retained
  configurable MCP execution windows for long-running Jobs. Claude Code setup
  checks whether the installed client can background long MCP calls and warns
  when an upgrade is needed.
- Hardened the local MCP stdio transport for Python environments where a
  completed worker-pool file operation can fail to wake the event loop. MCP
  initialization, tool discovery, and synchronous operations now remain
  responsive without leaving a shared executor running after the client exits.
- Agent guidance now recommends task-sized CPU and memory requests, using
  Falcon's node-aware GPU allocation as a baseline instead of requesting
  speculative resources. CPU-only smoke tests default to a small 1 CPU/1Gi
  footprint, while larger requests require a concrete workload reason.

### Planning, submission, and restart lifecycle

- Added MCP tools to plan, submit, inspect, list, measure, follow, cancel, and
  restart Jobs. `plan_job` can be resource-only and returns node-specific
  availability, same-node CPU/RAM pairs, exact shortfalls, maximum requestable
  GPU counts, recommendations, and alternatives before a Job is created.
- `submit_job` is deliberately separate from monitoring: it submits once,
  returns a compact `{name, uid}` reference, and does not silently start a
  watcher. Agents explicitly call `wait_for_events` when the user wants the
  Job followed. Namespace is taken from Falcon configuration rather than
  repeated in every tool argument or response.
- MCP-created Jobs use idempotency keys and disable automatic Kubernetes
  retries, returning failures to the agent for an explicit decision. Generated
  names are readable `falcon-<word>-<word>-<number>` names. Reusing a name with
  a different Falcon key remains safely rejected, but the error now explains
  whether the name belongs to another Falcon submission or has no Falcon
  marker, without revealing keys or hashes.
- Restarts keep the logical Job name, delete the old Job/Pods safely, and
  create a replacement with a new UID. Restart identity is tracked internally,
  so interrupted restart calls can resume without another agent-generated key.
  UID and resource-version guards prevent stale warnings or unrelated
  finalizers from affecting a replacement.
- Restarted attempts archive their old Pod logs locally and accept a short
  issue/fix summary. Dashboard users can switch between attempts, inspect
  failed-only logs, and select/copy the summary below the failed Pod logs.
  Cancelled Jobs are still deleted normally and are not treated as archived
  restart attempts.

### Long-running monitoring and scheduling policy

- `wait_for_events` is a server-side Kubernetes watch rather than agent-side
  polling. It retains a cursor and records events while the agent answers a
  user. Codex uses one async host wait that can be reattached with
  `functions.wait`; only a killed or lost call is replaced. Claude Code and
  OpenCode use their supported background/report-only workflows.
- The agent-facing wait does not expose a short timeout that encourages
  polling. The packaged Codex workflow requests a seven-day host wait and can
  continue from the returned cursor for another seven days. Monitoring can be
  stopped without cancelling the workload.
- Added `scheduling_policy="wait_for_capacity"` for “schedule/queue and follow”
  requests. Recognized resource shortages remain quiet while Kubernetes
  schedules the Job; completion, failures, placement errors, image/mount
  failures, and eviction risk still wake the agent. The default
  `report_blocked` policy reports scheduling blockers for “run now” requests.
- GPU eviction risk is evaluated per physical GPU using GPU and VRAM floors,
  with a 120-second minimum startup grace and a rolling window that begins at
  30 seconds and grows to five minutes. Sampling gaps and irregular intervals
  no longer leave a risk permanently stuck in qualification.
- Monitor health transitions are kept internal, outages retry until recovery,
  persistent failures are debounced, and re-armed waits avoid repeating
  namespace-wide baseline lists. Fixed watcher recovery on kubectl versions
  that do not support `get --resource-version` by resuming through the raw
  Kubernetes API with the resource version in the query.

### Dashboard and resource observability

- Dashboard Job, Pod, and Event inventory is now event-driven through
  Kubernetes watches, reducing repeated full inventory downloads while keeping
  metrics sampling at its existing cadence. Resource and Dashboard views share
  the live inventory projection and recover cleanly from expired resource
  versions or temporary API interruptions.
- Hardened Dashboard and MCP shutdown paths so watch/list workers are cancelled
  and closed cleanly instead of leaving stale executor state in a long-lived
  client process or a subsequent terminal session.
- Dashboard agent-managed Jobs retain their normal status colours. While an
  active `wait_for_events` connection is monitoring a Job, its status cell
  displays the animated `◴◷◶◵` symbol. This symbol means “Falcon is actively
  monitoring this Job”; it does not indicate remaining model quota or a new
  workload state. Pending and eviction-risk colours remain unchanged. When the
  wait disconnects, the animation disappears and the ordinary status dot
  returns. Failed Jobs retain `✕`, and succeeded Jobs retain `✓`.
- Added local, expiring agent-presence state scoped by Kubernetes context,
  namespace, and Job UID. Presence expires after a crashed MCP process and is
  cleared immediately on normal wait cancellation or return, so a stale agent
  indicator does not persist indefinitely.
- Preserved the existing Resources visual language while adding combined CPU,
  memory, and GPU allocation views, system-wide namespace charts, shared
  sorting, compact Job ages, namespace/workload filtering, and individually
  selectable expanded panels.
- Dashboard logs and terminal panes support text search, highlighted matches,
  mouse selection, edge auto-scroll, clipboard copying, selectable restart
  summaries, and atomic tqdm carriage-return updates that avoid delete/repaint
  flicker.

### Compatibility and safety

- Existing CLI launches, retry settings, Coder-owned Jobs, mounts, and
  Kubernetes permissions remain unchanged. MCP operations use the configured
  namespace and compact Job references, while exact UIDs remain available for
  historical attempts and archived logs.
- Added broad unit coverage for MCP service validation, event cursors,
  scheduling policies, watch recovery, GPU/VRAM risk, restart archives,
  dashboard inventory, agent presence, client setup, skill refreshes, and
  snapshot behavior.

## 0.4.7 — 2026-10-13

- Added Ctrl+F search in Dashboard logs and terminals, with highlighted
  matches, next/previous navigation, and isolated search input.
- Added quoted wildcard patterns and `--dry-run` to `falcon kill`, with
  namespace-scoped matching, deduplication, and preserved Coder handling.
- Added compact Job ages to Resources tables and fixed GPU namespace pies
  switching between GPU count and VRAM with `v`.

## 0.4.6 — 2026-10-01

- Added interactive Dashboard terminals: Ctrl+T opens shells, arrows switch
  windows, Ctrl+D closes, and 200-line scrollback supports selection-aware
  copying. Click outside the terminal to restore Dashboard controls.
- Added Resources namespace/workload filters with `f`, single-pane focus,
  contextual filter hints, and cleaner combined/expanded views without
  redundant Nodes/Allocations selectors.
- Added uv-aware `falcon update` and uv installation instructions; Dashboard
  `k` now opens Job actions from any non-terminal pane.

## 0.4.5 — 2026-09-29

- Added mouse text selection, edge auto-scroll, and clipboard copy for
  Dashboard logs.
- Replaced tqdm progress rows atomically to remove the delete-and-repaint
  flicker during carriage-return updates.
- Made `falcon update` show up to three concise “What’s new” entries after a
  successful upgrade.

## 0.4.4 — 2026-09-28

- Added the combined Resources view with shared sorting and CPU, memory, and
  GPU allocation visualizations.
- Added expanded system-wide namespace charts and refreshed the Resources
  documentation and captures.

## 0.4.3 — 2026-09-22

- Added an interactive `falcon setup` confirmation before copying an external
  `kubectl` into `$HOME/.local/bin`; pressing Enter accepts the default Yes.
- Documented that the shared-home copy makes `kubectl` and Falcon available in
  Coder sessions for scheduling Jobs, while retaining the kubeconfig and RBAC
  prerequisites.

## 0.4.2 — 2026-09-18

- Added tqdm-compatible log capture: carriage-return progress updates replace
  the active bar, newline-normalized updates collapse to the latest bar, and
  ANSI terminal controls are removed from the rendered text.
- Preserved natural wrapping for bars that genuinely exceed the available
  widget width while keeping ordinary log text behavior unchanged.

## 0.4.1 — 2026-09-18

- Made Dashboard log scrolling smoother with a virtualized, incrementally
  updated log viewport that retains line wrapping and auto-follow behavior.
- Removed the log widget's gray surface by restoring Falcon's black background
  and white foreground in both normal and focused states.
- Coalesced rapid Jobs scrolling and selection changes into one render per
  terminal frame, avoiding unnecessary full-dashboard rebuilds.

## 0.4.0 — 2026-09-18

- Added the responsive Resources layout, with Nodes and Selected Node on the
  left and GPU Allocations on the right at `160×30` and above.
- Added shared Namespace, CPU, memory, and GPU sorting for GPU-requesting Jobs
  and Selected Node workloads, including expanded panes.
- Added GPU, requested-memory, and requested-CPU allocation modes and the
  aspect-correct GPU-by-namespace chart layout, including a toggleable
  logarithmic Allocation History scale.
- Kept GPU request and mark columns visible in narrow Dashboard tables and
  refreshed deterministic TUI captures and documentation.

## 0.3.0 — 2026-09-17

- Added `falcon update` and `falcon update --check` for GitHub-based upgrades.
- Added a once-per-24-hour interactive update prompt for human-facing TTY
  commands, with JSON/non-interactive safety and `FALCON_NO_UPDATE_CHECK=1`
  opt-out support.
- Centralized the package version in `falcon/__init__.py` and made setuptools
  derive wheel metadata from it.
- Added update/versioning documentation, shell completion, and test coverage.
- Fixed expanded Selected Job metadata overlap that caused Eviction risk text
  to jitter when the pane was clicked.
