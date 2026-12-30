# CLI reference

All commands accept `--help`; `falcon --help` is the authoritative option list.

## Launch

```text
falcon PRESET[xN] [options] -- COMMAND...
falcon --gpu MODEL --gpus N [options] -- COMMAND...
falcon -c CPU -m MEMORY [options] -- COMMAND...
```

CPU-only Jobs require `--cpu` and `--memory`. GPU Jobs are sized against
schedulable matching nodes. Automatic GPU memory sizing leaves a 1 GiB safety
buffer. CPU and memory may be overridden independently; an explicit `-m`
replaces the buffered automatic memory value. `--environment auto` honors
`VIRTUAL_ENV` before `CONDA_PREFIX`;
`--environment none` disables environment mounting; a path selects explicitly.

A memory value containing only a number is treated as GiB, so `-m 5` means
`-m 5Gi`. The same applies independently to request/limit pairs: `-m 5:8`
means `5Gi:8Gi`. Explicit Kubernetes quantities such as `512Mi`, `5Gi`, and
`6G` keep their stated units.

`--dry-run` performs no create operation. With `--output json`, it emits the
request, resource plan, and manifest as structured data.

Launches are detached by default. `-f`/`--follow` stays attached to the new
Job's logs; pressing Ctrl+C in that mode kills the Job Falcon just created.
`--follow` cannot be combined with JSON launch output.

Before a Job is created, human launches print a compact resolved request
summary (namespace, image, command, and CPU/RAM/GPU/shared-memory values).
With `--output json`, the same summary is sent to stderr so stdout remains
valid JSON.

When `COMMAND` is omitted, Falcon creates a bounded debug Job, waits for its
Pod, opens the invoking shell (`zsh` or `bash`) in the launch directory, and
prefixes its prompt with the preset, such as `(2080ti)` or `(2080tix2)`.
The waiting line shows the exact requested GPU, CPU, RAM, and shared memory.
Falcon sources the detected `.zshrc` or `.bashrc`, while restoring the selected
Conda/venv identity afterward so shell startup cannot replace the Job
environment. Falcon always deletes the Job when the shell exits or Falcon is
interrupted. Commandless debug sessions use zero retries and a six-hour safety
deadline.

## Inspect

```text
falcon jobs [--limit 50] [--status STATUS] [--gpu MODEL] [--node NODE]
falcon get JOB
falcon events JOB [--limit 50] [-f|--follow]
falcon logs [JOB] [--tail -1] [--follow|--no-follow] [--output human|json]
falcon metrics JOB [--interval 10]
falcon top [JOB]
```

`jobs`, `get`, `events`, and logs support `--output human|json`. Human `logs`
follows and stays attached by default;
`--no-follow` prints the complete existing log and exits. Both human and JSON
logs show the complete existing output by default; pass `--tail N` to request
a bounded tail (`--tail -1` means all lines).
`events -f` polls for new or updated Job/Pod events until interrupted.
`get` deliberately excludes events; use the dedicated `events` command.
`metrics` always returns JSON, observes one Job for the requested duration, and returns
current/minimum/maximum/average GPU, VRAM, CPU, and memory utilization. Every
percentage uses the Job's current active allocation as its denominator.
`top` opens interactive nvitop. Omitting `JOB` for logs/attach/top uses Falcon’s
last successful launch or inspected target when available.

## Mutate

```text
falcon kill JOB [JOB...]
falcon kill 'benchmark-*' '*-ascformer-*' --dry-run
falcon clean
```

`kill` accepts exact names and shell-style wildcard patterns (`*`, `?`, `[abc]`),
resolved against Jobs in the selected namespace. Quote patterns; shells may
expand unquoted globs locally or reject unmatched globs before Falcon runs.
All patterns resolve before deletion; an unmatched argument aborts a wildcard
command without deleting anything. Overlapping targets are deduplicated.
`--dry-run` prints the resolved targets and their deletion route without mutation
or Coder authentication; `--output json` includes `dry_run: true` and `killed: false`.
Without arguments, the existing last-Job behavior is retained, including in dry-run.

`falcon kill` recognizes Coder-owned Job names in the form
`coder-<current-user>-<workspace>`. It submits Coder's native workspace delete
transition instead of deleting the Kubernetes Job underneath Coder, so the
workspace record and template resources are cleaned up together. This also
works when that Job has already disappeared. Other Job names retain the normal
Kubernetes deletion path, including when both kinds are supplied together.
The dashboard applies the same ownership rule: deleting a Coder Job deletes
the workspace through Coder, while Restart uses Coder's native stop/start
lifecycle and waits for its agent to reconnect. The dashboard intentionally
offers no pod-only deletion action; its guarded operations are whole-Job
Delete and Restart.

## Coder workspaces

```text
falcon coder [GPU_PRESET] [-c CPU[:LIMIT]] [-m MEMORY[:LIMIT]]
             [--template NAME] [--name NAME]
             [--access all|terminal|vscode|cursor|jupyter|APP]
             [--parameter NAME=VALUE] [--timeout SECONDS]
falcon coder WORKSPACE_OR_JOB [--access APP]
```

Coder owns the Kubernetes Job and agent credential; Falcon calls its workspace
API, maps normalized CPU/RAM values to the template's rich parameters, waits
for the agent, and prints OSC 8 editor and terminal links. Generated workspace
names use `color-animal-number`, matching the Coder dashboard. VS Code,
Antigravity, and Cursor links open the directory from which `falcon coder` was
invoked. Use
`--access terminal` when only the web terminal is wanted. Extra template
parameters are repeatable. Antigravity 2.0 is printed only as an
`Antigravity 2.0 IDE` link using the `antigravity-ide` URL scheme. When an interactive run has no
credential, Falcon prints a clickable `/cli-auth` link, reads the pasted token
without echoing it, validates it, and saves it as the standard Coder CLI
session. Non-interactive runs use `CODER_SESSION_TOKEN` or an existing Coder
CLI login and never prompt.
Template-managed JupyterLab apps are included through Coder's authenticated
workspace-app proxy; `--access jupyter` and `--access notebook` select that link.
Falcon waits up to 30 seconds by default for a workspace agent to connect. If
that timeout is reached, restart the workspace in Coder and retry the command;
override the wait with `--timeout SECONDS` when a slower build is expected.

GPU presets use the same cluster-aware proportional CPU/RAM sizing as ordinary
Falcon Jobs and populate the template's GPU model and count parameters. For
example, `falcon coder 2080ti -j falcon` creates workspace `falcon`; Coder names
its Kubernetes Job `coder-<user>-falcon`.

Passing a non-preset positional value reconnects without creating anything.
Both `falcon coder falcon` and `falcon coder coder-<user>-falcon` wait for the
existing agent and print fresh links for the invocation directory.

## TUI

```text
falcon dashboard [--job JOB] [--demo [STATE]]
falcon resources [--node TEXT] [--gpu TEXT] [--limit 100] [--demo [STATE]]
```

Resources accounts for active requests from every namespace so node totals
reconcile, while hiding infrastructure Pods from consumer rows and Pod counts.
Pass `--namespace` only for a deliberately scoped view. JSON returns at most
100 visible workloads per node by default; raise that bound with
`--consumer-limit` when inspecting an unusually busy node.

Non-TTY processes should use the domain commands with `--output json` rather
than attempting to scrape either dashboard.

## Setup

```text
falcon setup [--non-interactive] [--no-shell] [--configure-mcp [AGENTS]]
             [--skill-mode mcp|legacy]
falcon setup --install-skills codex,claude,opencode
falcon setup --uninstall-skills codex
falcon completion [bash|zsh]
falcon config
```

Interactive setup offers to configure Falcon's MCP server for detected Codex,
Claude Code, and OpenCode installations. Use
`falcon setup --non-interactive --configure-mcp all` to configure all three
without prompting, `--mcp-dry-run` to preview changes, or `--skip-mcp` to
skip the offer. Existing client files are merged safely and backed up before
they are changed.

The MCP-first skill is the default. Use
`falcon setup --install-skills codex,claude,opencode --skill-mode legacy` to
retain the previous direct-CLI skill; legacy mode skips MCP configuration
unless `--configure-mcp` is explicitly supplied.

`falcon setup` detects the active `kubectl`. When the executable is installed
outside the user's home directory, setup copies it to
`$HOME/.local/bin/kubectl` and keeps it executable. Interactive setup asks for
confirmation and explains that this makes the Kubernetes client available
through shared home storage in Coder sessions, allowing a Coder terminal to
run Falcon and schedule Jobs. `--non-interactive` setup accepts the copy
automatically. It does not copy credentials or grant access: the session must
still have a usable kubeconfig/context and the Kubernetes permissions required
by the configured namespace.

## Updates

```text
falcon update
falcon update --check
falcon migrate
```

`falcon update` upgrades the current interpreter's Falcon installation from
the official `DivyamChandalia/falcon` GitHub repository. A virtualenv or Conda
environment is updated in place; a system interpreter uses the user site and
does not request administrator access. After a successful update, Falcon
refreshes existing Falcon-managed agent skills in their recorded mode (MCP or
legacy) without installing new skills or overwriting edited copies, and prints
up to three short entries from the latest `CHANGELOG.md` section. If
the changelog cannot be fetched, the update still succeeds. `--check` only
compares the installed semantic version with the version declared on the
repository's `main` branch.

`falcon migrate` looks for Hugging Face models that are only in your personal
cache and offers to copy them into the team cache. It lists
each model, its size, and the source and destination, and copies nothing until
you approve. Gated models need a second yes. Models that are private, missing
from Hugging Face, or could not be checked are listed but never copied, and
neither are datasets or your login token. Every file is verified against its
hash. An interrupted copy continues on the
next `falcon migrate`. It needs a terminal. `falcon update` makes the same offer
after installing, and says nothing if there is nothing to copy.

If `~/.falconrc` points jobs at a personal cache, `falcon migrate` shows the
lines it would remove and asks before changing them. It saves the old file as
`~/.falconrc.before-migrate`.

As another optional step, it offers to point new zsh and bash terminals at the
team caches. It prints the block it would add to `.zshrc` and `.bashrc`, lists
older lines the block overrides, and saves each file as `.before-migrate`. Where
the team caches are not mounted, the block does nothing. Afterwards open a new
terminal, or run `source ~/.zshrc` or `source ~/.bashrc` in the ones already open. Delete the block to undo
it.

`falcon migrate` then offers to delete your own copies of models that the team
cache fully contains. This is a separate question and defaults to no. Falcon
first rereads each team copy and checks it against its hashes. Loading a model by
name then uses the team copy; scripts with an old cache path written in them stop
working and should load the model by name. Run it when no job is using your cache.
Active jobs or programs reading those paths may be affected: Falcon checks only
your own Falcon jobs, and cannot see Coder workspaces, notebooks, other pods, or
teammates.
It deletes nothing while you have unfinished Falcon jobs or if it cannot check, and keeps a copy whose branch
points to a different version in the team cache. `falcon update` never offers
deletion.

Interactive commands perform the same remote check at most once every 24
hours and ask before installing. Set `FALCON_NO_UPDATE_CHECK=1` to suppress
the daily prompt. JSON and non-interactive commands never emit an update
prompt, so their output remains machine-readable.

Exit codes are `0` success, `2` input/config error, `3` Kubernetes unavailable
or operation failure, `4` object not found, `5` safe-install conflict, `6`
Coder API/configuration failure, `7` update check/install failure, and `130`
interrupted.

## Partial commands and completion

Every top-level command accepts any unambiguous prefix: `falcon dash`,
`falcon res`, `falcon l`, and `falcon k` mean `dashboard`, `resources`, `logs`,
and `kill`. Full names always work. Ambiguous prefixes require more letters:
`c` matches clean, coder, config, and completion; `m` matches metrics and mcp.
This replaces the former fixed one-letter aliases for `c` and `m`.

Tab expands prefixes and corrects command misspellings in Bash and Zsh:
`falcon dasboard<Tab>` becomes `falcon dashboard`, and
`falcon resoures<Tab>` becomes `falcon resources`. Prefix matches take priority;
otherwise completion offers the closest command names or prefixes within two
edits for words of at least four characters. Unfinished typos work too:
`falcon resuo<Tab>` completes to `falcon resources`. Typed misspellings show suggestions and do not
execute automatically. Job names, paths, GPU presets, and commands after `--`
are not fuzzily rewritten. Reload completion after updating:

```console
eval "$(falcon completion zsh)"  # use bash for Bash
```

Completion shows base GPU presets first; after a GPU preset, Tab completes only
the counts allowed by that preset (`h100x2` through `h100x8`, `2080tix2`
through `2080tix4`, and `a6000x2`/`pro6000x2`). `falcon coder <Tab>` lists only
short workspace names read from
live Coder Job labels—for example, `falcon` or `lime-gull-30`—and no presets or
options. Command suggestions show full names.
