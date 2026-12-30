"""Offer to copy a personal Hugging Face cache into the team cache.

``falcon migrate`` asks directly. ``falcon update`` runs this module in a fresh
interpreter, so the code that was just installed does the work, and it stays
quiet when there is nothing to offer. Nothing is copied without an explicit yes. Only
``falcon migrate`` offers to delete personal copies, as a separate question, and
only those whose shared copy has been verified.

Repositories are written in the classic hub layout (files in the repository's
own ``blobs``, relative links in ``snapshots``). Every ``huggingface_hub``
release reads it. Releases from 1.33 may instead keep a blob as a link into a
cache-wide store; those links are followed when reading.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import quote

import httpx
import yaml

from .config import _atomic_yaml, config_path, load_config
from .shared_caches import SHARED_CACHE_GROUP, SHARED_CACHE_ROOT, shared_cache_environment

SHARED_HUB = Path(SHARED_CACHE_ROOT) / "hf" / "hf-cache" / "hub"
_BLOB_NAME = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_CHUNK_BYTES = 16 * 1024 * 1024
_STALE_COPY_SECONDS = 24 * 60 * 60
_DELETING = ".falcon-delete-"

PUBLIC, GATED, PRIVATE, UNKNOWN = "public", "gated", "private", "unknown"


class MigrationError(RuntimeError):
    """A cached file could not be copied safely."""


@dataclass
class CachedModel:
    folder: str
    # Blob name -> file holding its content.
    blobs: Dict[str, Path] = field(default_factory=dict)
    # "<commit>/<file>" -> blob name.
    files: Dict[str, str] = field(default_factory=dict)
    refs: Dict[str, str] = field(default_factory=dict)
    size: int = 0  # Bytes missing from the team cache.

    @property
    def repo_id(self) -> str:
        return self.folder.removeprefix("models--").replace("--", "/")


def cache_directories(
    environ: Mapping[str, str], configured: Mapping[str, Any], home: Path, user: str
) -> List[Path]:
    """Return existing personal hub caches, without duplicates."""
    candidates: List[Path] = []
    for source in (environ, configured):
        for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_HOME"):
            if source.get(key):
                candidates.append(Path(str(source[key])).expanduser())
        if source.get("XDG_CACHE_HOME"):
            candidates.append(Path(str(source["XDG_CACHE_HOME"])).expanduser() / "huggingface")
    candidates.append(home / ".cache" / "huggingface")
    candidates.append(Path("/media/beegfs-new/users") / user / ".cache" / "huggingface")

    found: List[Path] = []
    shared = Path(SHARED_CACHE_ROOT).resolve()
    for candidate in candidates:
        for directory in (candidate, candidate / "hub"):
            try:
                resolved = directory.resolve()
                if resolved.is_dir() and not resolved.is_relative_to(shared):
                    if resolved not in found:
                        found.append(resolved)
            except OSError:
                continue
    return found


def _walk_files(root: Path) -> Iterable[Path]:
    # BeeGFS can report a wrong entry type in directory listings, so ask for
    # each entry's own type rather than trusting os.walk or os.scandir.
    for name in sorted(os.listdir(root)):
        path = root / name
        if path.is_dir() and not path.is_symlink():
            yield from _walk_files(path)
        else:
            yield path


def _read_model(directory: Path, model: CachedModel, cache: Path) -> bool:
    """Add one cached repository to ``model``; return False if unsupported."""
    blobs = directory / "blobs"
    for path in _walk_files(directory / "snapshots"):
        if path.parent.name == "__pycache__":
            continue  # Python writes this next to a model's own code.
        if not path.is_symlink():
            return False
        blob = Path(os.path.normpath(path.parent / os.readlink(path)))
        if blob.parent != blobs or not _BLOB_NAME.fullmatch(blob.name):
            return False
        content = blob.resolve()
        if not content.is_file():
            continue  # Interrupted or deleted download.
        if not content.is_relative_to(cache):
            return False
        model.blobs.setdefault(blob.name, content)
        model.files[str(path.relative_to(directory / "snapshots"))] = blob.name
    if (directory / "refs").is_dir():
        for path in _walk_files(directory / "refs"):
            commit = path.read_text(encoding="utf-8").strip()
            if any(name.startswith(f"{commit}/") for name in model.files):
                model.refs.setdefault(str(path.relative_to(directory / "refs")), commit)
    return True


def find_models(
    caches: Iterable[Path], shared_hub: Path
) -> Tuple[List[CachedModel], List[str]]:
    """Return models with files missing from the team cache, and unreadable ones."""
    models: Dict[str, CachedModel] = {}
    skipped: List[str] = []
    for cache in caches:
        for name in sorted(os.listdir(cache)):
            directory = cache / name
            if not name.startswith("models--") or not (directory / "snapshots").is_dir():
                continue
            if directory.is_symlink():
                continue  # A link to another copy, not a cache of its own.
            model = models.get(name) or CachedModel(name)
            try:
                supported = _read_model(directory, model, cache)
            except (OSError, UnicodeError):
                supported = False
            if not supported:
                skipped.append(str(directory))
            elif model.files:
                models[name] = model
    pending = []
    for model in models.values():
        target = shared_hub / model.folder
        # Without its branch pointer, a complete model cannot be loaded by name
        # offline, so a missing one also counts as something to copy.
        if all((target / "snapshots" / name).is_file() for name in model.files) and all(
            (target / "refs" / name).is_file() for name in model.refs
        ):
            continue
        model.size = sum(
            path.stat().st_size
            for name, path in model.blobs.items()
            if not (target / "blobs" / name).is_file()
        )
        pending.append(model)
    return sorted(pending, key=lambda item: -item.size), skipped


def visibility(repo_id: str, get: Callable[..., httpx.Response] = httpx.get) -> str:
    """Ask Hugging Face, without logging in, who may download a model."""
    try:
        response = get(
            f"https://huggingface.co/api/models/{quote(repo_id)}",
            headers={"User-Agent": "falcon-k8s-cache-migration"},
            follow_redirects=True,  # Renamed repositories.
            timeout=10,
        )
        if response.status_code in {401, 403, 404}:
            # Missing and private repositories look the same anonymously.
            return PRIVATE
        if response.status_code != 200:
            return UNKNOWN
        info = response.json()
    except (httpx.HTTPError, OSError, ValueError):
        return UNKNOWN
    if not isinstance(info, dict) or info.get("private") is not False:
        return PRIVATE
    if "gated" not in info:
        return UNKNOWN
    return PUBLIC if info["gated"] is False else GATED


def visibility_with_retry(repo_id: str, wait: float = 2.0) -> str:
    """Retry a lookup, so a brief network error does not leave a model out."""
    for attempt in range(3):
        state = visibility(repo_id)
        if state != UNKNOWN:
            break
        if attempt < 2:
            time.sleep(wait * (attempt + 1))
    return state


def _make_directory(path: Path, root: Path) -> None:
    if path != root:
        _make_directory(path.parent, root)
    try:
        path.mkdir()
    except FileExistsError:
        return
    # A strict umask must not lock teammates out of a shared repository.
    path.chmod(path.parent.stat().st_mode & 0o7777)


def _digest(name: str, size: int) -> Any:
    """Return the hash that Hugging Face names a blob after."""
    if len(name) == 64:
        return hashlib.sha256()
    return hashlib.sha1(b"blob %d\0" % size, usedforsecurity=False)


def _copy_blob(
    source: Path, target: Path, name: str, progress: Callable[[int], None]
) -> None:
    """Copy one blob, publishing it only after its content matches its name."""
    digest = _digest(name, source.stat().st_size)
    for abandoned in target.parent.glob(f"{name}.*.falcon-tmp"):
        # Left by a copy that was killed. A recent one may still be running.
        try:
            if time.time() - abandoned.stat().st_mtime > _STALE_COPY_SECONDS:
                abandoned.unlink()
        except OSError:
            pass
    temporary = target.with_name(f"{name}.{os.uname().nodename}.{os.getpid()}.falcon-tmp")
    try:
        with source.open("rb") as reader, temporary.open("wb") as writer:
            while chunk := reader.read(_CHUNK_BYTES):
                digest.update(chunk)
                writer.write(chunk)
                progress(len(chunk))
        if digest.hexdigest() != name:
            raise MigrationError(f"{source} is corrupt (its hash does not match)")
        temporary.chmod(0o664)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def copy_model(
    model: CachedModel, shared_hub: Path, progress: Callable[[int], None]
) -> None:
    """Copy missing files. Blobs come first, so links never dangle."""
    target = shared_hub / model.folder
    for name, source in model.blobs.items():
        blob = target / "blobs" / name
        if not blob.is_file():
            _make_directory(blob.parent, shared_hub)
            _copy_blob(source, blob, name, progress)
    for name, blob_name in model.files.items():
        link = target / "snapshots" / name
        if link.is_file():
            continue
        _make_directory(link.parent, shared_hub)
        try:
            link.symlink_to(os.path.relpath(target / "blobs" / blob_name, link.parent))
        except FileExistsError:
            if not link.is_file():
                raise MigrationError(f"{link} exists but is broken") from None
    for name, commit in model.refs.items():
        ref = target / "refs" / name
        _make_directory(ref.parent, shared_hub)
        try:
            # Never move a branch a teammate has already downloaded.
            with ref.open("x", encoding="utf-8") as handle:
                handle.write(commit)
            ref.chmod(0o664)
        except FileExistsError:
            pass


_CACHE_SETTINGS = (
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
    "HF_XET_CACHE", "UV_CACHE_DIR",
)


def _in_team_cache(value: Any) -> bool:
    return Path(str(value)).is_relative_to(SHARED_CACHE_ROOT)


def personal_cache_settings(config: Optional[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return ``.falconrc`` cache variables to remove, and ones to add.

    Without them, jobs get Falcon's team cache defaults. Returns nothing when
    those defaults would not apply to this user's jobs.
    """
    runtime = load_config(config)["runtime"]
    mounts = [volume.partition(":") for volume in runtime.get("volumes") or ()]
    if not shared_cache_environment(runtime, {}) or not any(
        _under(SHARED_CACHE_ROOT, mounted or host) for host, _, mounted in mounts
    ):
        return {}, {}
    environment = runtime.get("environment") or {}
    remove = {
        key: str(environment[key])
        for key in _CACHE_SETTINGS
        if environment.get(key) and not _in_team_cache(environment[key])
    }
    add = {}
    if "HF_HOME" in remove and not environment.get("HF_TOKEN_PATH"):
        # The login token lives inside HF_HOME, so keep pointing at it.
        token = Path(remove["HF_HOME"]) / "token"
        if token.is_file():
            add["HF_TOKEN_PATH"] = str(token)
    return remove, add


def _under(path: str, parent: str) -> bool:
    return Path(path).is_relative_to(parent)


def offer_settings(config: Optional[str], uncopied: int = 0) -> int:
    """Offer to remove personal cache locations from ``.falconrc``."""
    remove, add = personal_cache_settings(config)
    if not remove:
        return 0
    target = config_path(config)
    print(f"\n{target} keeps your jobs on your own cache. To use the team cache, Falcon would:")
    for key, value in remove.items():
        print(f"  remove  {key}: {value}")
    for key, value in add.items():
        print(f"  add     {key}: {value}  (keeps you logged in)")
    if uncopied:
        print(
            f"{uncopied} of your models are not in the team cache. Jobs would download them "
            "again, and offline jobs would not find them."
        )
    if not _confirm("\nMake these changes?"):
        print("Your settings were kept.")
        return 0
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    environment = raw["runtime"]["environment"]
    for key in remove:
        environment.pop(key, None)
    environment.update(add)
    backup = target.with_name(f"{target.name}.before-migrate")
    shutil.copy2(target, backup)
    _atomic_yaml(target, raw)
    print(f"Updated {target}. The old version is {backup}.")
    print("Reconnect Falcon MCP in your coding agent so its jobs use the new settings.")
    return 0


_SHELL_START = "# >>> falcon shared caches >>>"
_SHELL_END = "# <<< falcon shared caches <<<"
_HUB_OVERRIDES = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE")


def _team_cache_variables() -> Dict[str, str]:
    values = shared_cache_environment(
        {"shared_caches": True, "run_as_group": SHARED_CACHE_GROUP}, {}
    )
    values.pop("HF_TOKEN_PATH")
    return values


def shell_block(token: Path) -> str:
    """Return the lines that point a terminal at the team caches."""
    values = _team_cache_variables()
    exports = "".join(f"    export {k}={shlex.quote(v)}\n" for k, v in values.items())
    return (
        f"{_SHELL_START}\n"
        "# Team Hugging Face and uv caches, from 'falcon migrate'. Delete this block to undo.\n"
        "# Where they are not mounted, nothing changes.\n"
        f"if [ -w {shlex.quote(values['HF_HOME'])} ] && "
        f"[ -w {shlex.quote(values['UV_CACHE_DIR'])} ]; then\n"
        f"{exports}"
        "    # Keep the login token out of the shared HF_HOME.\n"
        f"    export HF_TOKEN_PATH={shlex.quote(str(token))}\n"
        "    # These would override HF_HOME.\n"
        f"    unset {' '.join(_HUB_OVERRIDES)}\n"
        "fi\n"
        f"{_SHELL_END}\n"
    )


def shell_environment(shell: str, home: Path) -> Optional[Dict[str, str]]:
    """Return the variables a new terminal would have, or None if unknown."""
    marker = "__falcon_environment__"
    clean = {
        key: os.environ[key]
        for key in ("PATH", "USER", "LOGNAME", "LANG", "TERM", "ZDOTDIR")
        if key in os.environ
    }
    try:
        result = subprocess.run(
            [shell, "-ic", f"echo {marker}; command env"],
            env={**clean, "HOME": str(home)}, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, errors="replace", timeout=30, check=False,
            start_new_session=True,  # Never take over the user's terminal.
        )
    except (OSError, subprocess.SubprocessError):
        return None
    _, found, output = result.stdout.rpartition(f"{marker}\n")
    if not found:
        return None
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def _uses_team_cache(environment: Optional[Mapping[str, str]]) -> bool:
    if environment is None:
        return False
    token = environment.get("HF_TOKEN_PATH")
    return (
        all(environment.get(key) == value for key, value in _team_cache_variables().items())
        and not any(environment.get(key) for key in _HUB_OVERRIDES)
        and bool(token)
        and not _in_team_cache(token)
    )


def _personal_token(environment: Mapping[str, str], home: Path) -> Path:
    """Return the login token this terminal uses, never one in the team cache."""
    default = Path(environment.get("XDG_CACHE_HOME") or home / ".cache") / "huggingface/token"
    candidates = [default, home / ".cache/huggingface/token"]
    if environment.get("HF_HOME"):
        candidates.insert(0, Path(environment["HF_HOME"]) / "token")
    if environment.get("HF_TOKEN_PATH"):
        candidates.insert(0, Path(environment["HF_TOKEN_PATH"]))
    candidates = [path.expanduser() for path in candidates]
    candidates = [path for path in candidates if not _in_team_cache(path)]
    return next((path for path in candidates if path.is_file()), candidates[0])


def offer_shell(config: Optional[str], home: Optional[Path] = None) -> int:
    """Offer to point new zsh and bash terminals at the team caches.

    Return 1 if a terminal would still use the user's own caches.
    """
    home = home or Path.home()
    values = _team_cache_variables()
    if not load_config(config)["runtime"].get("shared_caches") or not all(
        os.access(values[key], os.W_OK | os.X_OK) for key in ("HF_HOME", "UV_CACHE_DIR")
    ):
        return 0
    files = {"zsh": Path(os.environ.get("ZDOTDIR") or home) / ".zshrc", "bash": home / ".bashrc"}
    pending: List[Tuple[str, Path, str, str]] = []
    for shell, path in files.items():
        if not path.is_file() or not shutil.which(shell):
            continue
        environment = shell_environment(shell, home)
        if _uses_team_cache(environment):
            continue
        text = path.read_bytes().decode("utf-8", "surrogateescape")
        block = shell_block(_personal_token(environment or {}, home))
        pattern = re.compile(
            re.escape(_SHELL_START) + r".*?" + re.escape(_SHELL_END) + r"\n?", re.DOTALL
        )
        # Last in the file, so it wins over older lines.
        updated = pattern.sub("", text).rstrip("\n") + "\n\n" + block
        if updated != text:
            pending.append((shell, path, updated, block))
    if not pending:
        return 0

    names = " and ".join(str(path) for _, path, _, _ in pending)
    print("\nYour terminal still uses your own caches, for example for 'hf download' and 'uv'.")
    print(f"To use the team caches there too, Falcon would add this to the end of {names}:")
    shown = set()
    for _, path, _, block in pending:
        if block not in shown:
            shown.add(block)
            print("\n" + "".join(f"  {line}\n" for line in block.splitlines()))
    setting = re.compile(
        r"^\s*(?:export\s+)?(?:" + "|".join((*values, *_HUB_OVERRIDES)) + r")="
    )
    for _, path, _, _ in pending:
        lines = path.read_bytes().decode("utf-8", "replace").splitlines()
        inside = False
        for number, line in enumerate(lines, 1):
            inside = (inside or line == _SHELL_START) and line != _SHELL_END
            if not inside and setting.match(line):
                print(f"  overrides, without editing, {path}:{number}: {line.strip()}")
    if not _confirm("\nAdd it?"):
        print("Your shell files were kept.")
        return 1
    code = 0
    for shell, path, updated, _ in pending:
        backup = path.with_name(f"{path.name}.before-migrate")
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_bytes(updated.encode("utf-8", "surrogateescape"))
        if _uses_team_cache(shell_environment(shell, home)):
            print(f"Updated {path}. The old version is {backup}.")
        else:
            print(f"Updated {path}, but a new {shell} does not use the team caches yet.")
            print("Something in your shell setup may stop before the end of the file.")
            code = 1
    print("\nTerminals already open still use the old paths. Open a new one, or in each run:")
    for shell, path, _, _ in pending:
        print(f"  source {shlex.quote(str(path))}    # in {shell}")
    return code


@dataclass
class LocalCopy:
    """A personal repository that the team cache fully contains."""

    directory: Path
    cache: Path
    model: CachedModel
    store: List[Path]  # Files in the 1.33+ cache-wide store used only by it.
    size: int = 0


def find_local_copies(caches: Iterable[Path], shared_hub: Path) -> List[LocalCopy]:
    """Return personal repositories that the team cache can replace."""
    found = []
    for cache in caches:
        for name in sorted(os.listdir(cache)):
            directory = cache / name
            if (
                not name.startswith("models--")
                or directory.is_symlink()
                or not (directory / "snapshots").is_dir()
            ):
                continue
            model = CachedModel(name)
            try:
                if not _read_model(directory, model, cache) or not model.files:
                    continue
                if _is_replaceable(directory, model, shared_hub / name):
                    store = _own_store_files(directory, model, cache)
                    size = sum(path.stat().st_size for path in store) + sum(
                        path.lstat().st_size for path in _walk_files(directory)
                    )
                    found.append(LocalCopy(directory, cache, model, store, size))
            except (OSError, UnicodeError):
                continue
    return sorted(found, key=lambda item: -item.size)


def _is_replaceable(directory: Path, model: CachedModel, target: Path) -> bool:
    # Keep anything that is not part of a normal hub repository.
    if set(os.listdir(directory)) - {"blobs", "snapshots", "refs", ".no_exist", "trees"}:
        return False
    for name, blob_name in model.files.items():
        blob = target / "blobs" / blob_name
        link = target / "snapshots" / name
        if not blob.is_file() or not link.is_file() or not link.samefile(blob):
            return False
    # A branch that means another version in the team cache would silently change
    # what this user loads.
    return all(
        (target / "refs" / name).is_file()
        and (target / "refs" / name).read_text(encoding="utf-8").strip() == commit
        for name, commit in model.refs.items()
    )


def _own_store_files(directory: Path, model: CachedModel, cache: Path) -> List[Path]:
    """Return store files that no other repository in this cache links to."""
    store = {path for path in model.blobs.values() if not path.is_relative_to(directory)}
    if store:
        for name in os.listdir(cache):
            blobs = cache / name / "blobs"
            if "--" in name and cache / name != directory and blobs.is_dir():
                store -= {path.resolve() for path in _walk_files(blobs)}
    return sorted(store)


def verify_shared(model: CachedModel, target: Path, progress: Callable[[int], None]) -> None:
    """Read the team copy in full and check every file against its hash."""
    for name in model.blobs:
        blob = target / "blobs" / name
        digest = _digest(name, blob.stat().st_size)
        with blob.open("rb") as reader:
            while chunk := reader.read(_CHUNK_BYTES):
                digest.update(chunk)
                progress(len(chunk))
        if digest.hexdigest() != name:
            raise MigrationError(f"the team copy of {blob.name} is corrupt")


def delete_copy(copy: LocalCopy) -> None:
    """Delete a personal repository that the team cache replaces."""
    # Rename first, so an interrupted delete never leaves a half-empty model.
    old = copy.directory.with_name(f"{_DELETING}{copy.directory.name}")
    copy.directory.rename(old)
    for path in copy.store:
        for item in (path, Path(f"{path}.refs"), Path(f"{path}.lock")):
            item.unlink(missing_ok=True)
    shutil.rmtree(old)


def finish_interrupted_cleanup(caches: Iterable[Path]) -> None:
    """Finish deletes the user approved but that were stopped halfway."""
    for cache in caches:
        for name in sorted(os.listdir(cache)):
            if name.startswith(_DELETING):
                shutil.rmtree(cache / name)


def active_jobs(config: Optional[str]) -> Optional[List[str]]:
    """Return the user's unfinished Falcon Jobs, or None if that is unknown."""
    try:
        namespace = load_config(config)["cluster"]["namespace"]
        result = subprocess.run(
            [
                "kubectl", "get", "pods", "--namespace", namespace,
                "--selector", "falcon.dev/managed=true",
                "--field-selector", "status.phase!=Succeeded,status.phase!=Failed",
                "--output", "jsonpath={range .items[*]}{.metadata.name}{\"\\n\"}{end}",
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return result.stdout.split() if result.returncode == 0 else None


def offer_cleanup(
    caches: List[Path],
    shared_hub: Path = SHARED_HUB,
    jobs: Callable[[], Optional[List[str]]] = lambda: None,
    still_used: Iterable[str] = (),
) -> int:
    """Offer to delete personal copies that are also in the team cache.

    ``still_used`` says what would still look for models in the personal cache.
    """
    if not os.access(shared_hub, os.W_OK | os.X_OK):
        return 0
    finish_interrupted_cleanup(caches)
    copies = find_local_copies(caches, shared_hub)
    if not copies:
        return 0
    total = _size(sum(copy.size for copy in copies))
    print(f"\nThese models are in the team cache, and your own copies still use {total}:")
    for copy in copies:
        print(f"  {_size(copy.size):>9}  {copy.directory}")
    running = jobs()
    if running is None:
        print("Not deleting anything: could not check whether your jobs are using them.")
        return 0
    if running:
        print("Not deleting anything while you have unfinished jobs that may use them:")
        for name in running:
            print(f"  {name}")
        print("Run 'falcon migrate' again when they finish.")
        return 0
    print("\nFalcon can delete your copies. Each team copy is checked in full first. Loading a")
    print("model by name then uses the team copy. Scripts with one of the paths above written in")
    print("them will stop working, so change those to load the model by name.")
    for name in still_used:
        print(f"Your {name} would still look in your own cache, and download models again.")
    print("\nWARNING: active jobs or programs reading these paths may be affected or fail. Falcon")
    print("only checks your own Falcon jobs. It cannot see Coder workspaces, notebooks, other")
    print("pods, or teammates using your files. Stop those first. This cannot be undone.")
    if not _confirm(f"\nDelete your {len(copies)} local copies and free {total}?"):
        print("Your copies were kept.")
        return 0
    code = 0
    for copy in copies:
        target = shared_hub / copy.model.folder
        expected = sum((target / "blobs" / name).stat().st_size for name in copy.model.blobs)
        done = 0

        def progress(count: int, copy: LocalCopy = copy, expected: int = expected) -> None:
            nonlocal done
            done += count
            percent = 100 * done / max(expected, 1)
            print(f"\r  {copy.model.repo_id}: checking {percent:3.0f}%", end="", flush=True)

        try:
            verify_shared(copy.model, target, progress)
            if jobs() != []:
                print("\nStopped: a job has started, or your jobs could not be checked.")
                print("Your remaining copies were kept. Run 'falcon migrate' again later.")
                return 1
            delete_copy(copy)
        except (MigrationError, OSError) as exc:
            code = 1
            print(f"\r  {copy.model.repo_id}: stopped: {exc}")
        else:
            print(f"\r  {copy.model.repo_id}: deleted")
    return code


def _size(value: float) -> str:
    for unit in ("B", "KB", "MB"):
        if value < 1000:
            return f"{value:.0f} {unit}"
        value /= 1000
    return f"{value:.1f} GB"


def _confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        print()
        return False


def _print_models(title: str, models: List[CachedModel]) -> None:
    if models:
        print(f"\n{title}")
        for model in models:
            note = "" if model.size else "  (files already shared; adds the missing links)"
            print(f"  {_size(model.size):>9}  {model.repo_id}{note}")


def _copy_all(models: List[CachedModel], shared_hub: Path) -> bool:
    ok = True
    for model in models:
        done = 0

        def progress(count: int, model: CachedModel = model) -> None:
            nonlocal done
            done += count
            percent = 100 * done / max(model.size, 1)
            print(f"\r  {model.repo_id}: {percent:3.0f}%", end="", flush=True)

        try:
            copy_model(model, shared_hub, progress)
        except (MigrationError, OSError) as exc:
            ok = False
            print(f"\r  {model.repo_id}: not copied: {exc}")
        else:
            print(f"\r  {model.repo_id}: copied and verified")
    return ok


def offer_migration(
    caches: List[Path],
    shared_hub: Path = SHARED_HUB,
    check: Callable[[str], str] = visibility_with_retry,
    *,
    requested: bool = False,
) -> int:
    """Show what would be copied, ask, and copy only what was approved.

    ``requested`` explains why there is nothing to offer instead of staying quiet.
    """
    if not os.access(shared_hub, os.W_OK | os.X_OK):
        if requested:
            print(
                f"Cannot write to the team cache at {shared_hub}. It may not be mounted "
                "here, or you may not be in the ai-team group.",
                file=sys.stderr,
            )
        return int(requested)
    models, skipped = find_models(caches, shared_hub)
    if not models:
        if requested:
            print("Nothing to migrate: no Hugging Face models are only in your own cache.")
            for path in skipped:
                print(f"  Skipped, unrecognised cache layout: {path}")
        return 0
    print("\nChecking your Hugging Face models…")
    with ThreadPoolExecutor(8) as pool:
        states = list(pool.map(lambda model: check(model.repo_id), models))
    groups: Dict[str, List[CachedModel]] = {}
    for model, state in zip(models, states):
        groups.setdefault(state, []).append(model)
    public, gated = groups.get(PUBLIC, []), groups.get(GATED, [])
    if not public and not gated:
        if groups.get(UNKNOWN):
            print("Could not reach Hugging Face to see which models may be shared; nothing copied.")
        elif requested:
            print("Nothing to migrate: these are private or no longer on Hugging Face:")
            for model in groups[PRIVATE]:
                print(f"  {model.repo_id}")
        return 0

    print("\nYour jobs now use the team Hugging Face cache, but some models are only in yours.")
    print("Falcon can copy them so jobs find them without downloading again.")
    print("\nFrom:")
    for cache in caches:
        print(f"  {cache}")
    print(f"To:\n  {shared_hub}")
    _print_models("Public models:", public)
    _print_models("Gated models (each person must accept the licence; asked separately):", gated)
    _print_models("Not copied, private or no longer on Hugging Face:", groups.get(PRIVATE, []))
    _print_models("Not copied, could not check who may access them:", groups.get(UNKNOWN, []))
    if skipped:
        print("\nNot copied, unrecognised cache layout:")
        for path in skipped:
            print(f"  {path}")
    print("\nEveryone on the cluster will be able to read the copies. This step does not")
    print("change your own cache. Datasets and your login token are never copied.")

    approved: List[CachedModel] = []
    if public and _confirm(
        f"\nCopy {len(public)} public model(s), {_size(sum(m.size for m in public))}?"
    ):
        approved += public
    if gated and _confirm(
        f"\nAlso copy {len(gated)} gated model(s), {_size(sum(m.size for m in gated))}? "
        "People who have not accepted the licence could then use them."
    ):
        approved += gated
    if not approved:
        print("Nothing copied. Run 'falcon migrate' to be asked again.")
        return 0
    needed, free = sum(m.size for m in approved), shutil.disk_usage(shared_hub).free
    if needed > free / 2:
        print(f"Nothing copied: this needs {_size(needed)} and only {_size(free)} is free.")
        return 1
    print("\nCopying. Press Ctrl+C to stop; 'falcon migrate' continues where it left off.")
    if not _copy_all(approved, shared_hub):
        print("Some models were not copied. Run 'falcon migrate' to try again.")
        return 1
    print("Done. Your own copies are still in place.")
    return 0


def migrate(config: Optional[str] = None, *, requested: bool = False) -> int:
    """Find the user's caches and offer to migrate them."""
    configured: Mapping[str, Any] = {}
    try:
        raw = yaml.safe_load(config_path(config).read_text(encoding="utf-8"))
        configured = raw["runtime"]["environment"] or {}
        configured = dict(configured)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        configured = {}
    try:
        caches = cache_directories(
            os.environ, configured, Path.home(), pwd.getpwuid(os.getuid()).pw_name
        )
        if requested:
            print("Run this when no job or program is using your Hugging Face cache.")
        still_used: List[str] = []
        code = offer_migration(caches, requested=requested)
        if requested and os.access(SHARED_HUB, os.W_OK | os.X_OK):
            offer_settings(config, len(find_models(caches, SHARED_HUB)[0]))
            if offer_shell(config):
                still_used.append("terminals")
            if personal_cache_settings(config)[0]:
                still_used.append("Falcon jobs")
        if requested and code == 0:
            code = offer_cleanup(
                caches, jobs=lambda: active_jobs(config), still_used=still_used
            )
        return code
    except KeyboardInterrupt:
        print("\nStopped. Finished models are done; run 'falcon migrate' to continue.")
        return 130
    except (OSError, KeyError, ValueError) as exc:
        print(f"Could not check your Hugging Face cache: {exc}", file=sys.stderr)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="falcon.cache_migration")
    parser.add_argument("--config")
    return migrate(parser.parse_args(argv).config)


if __name__ == "__main__":
    raise SystemExit(main())
