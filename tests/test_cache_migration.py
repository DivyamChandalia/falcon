from __future__ import annotations

import hashlib
import io
import multiprocessing
import os
import shutil
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml

from falcon import cache_migration
from falcon.cache_migration import (
    GATED,
    PRIVATE,
    PUBLIC,
    UNKNOWN,
    cache_directories,
    find_models,
    offer_cleanup,
    offer_migration,
    offer_settings,
    offer_shell,
    shell_environment,
    visibility,
    visibility_with_retry,
)
from falcon.cli import main
from falcon.config import load_config

COMMIT = "a" * 40


def _migrate_quietly(mine: Path, shared: Path) -> None:
    with patch("builtins.input", return_value="y"), redirect_stdout(io.StringIO()):
        raise SystemExit(offer_migration([mine], shared, lambda repo: PUBLIC))


def _git_sha1(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


class CacheMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.mine = self.root / "mine"
        self.shared = self.root / "shared"
        self.mine.mkdir()
        self.shared.mkdir()

    def _add(self, repo: str, name: str, content: bytes, *, store: bool = False) -> Path:
        """Cache one file; ``store`` uses the 1.33+ cache-wide blob store."""
        folder = self.mine / ("models--" + repo.replace("/", "--"))
        blob_name = _git_sha1(content) if name.endswith(".json") else (
            hashlib.sha256(content).hexdigest()
        )
        blob = folder / "blobs" / blob_name
        blob.parent.mkdir(parents=True, exist_ok=True)
        if store:
            entry = self.mine / "blobs" / "ab" / ("ab" * 32)
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_bytes(content)
            blob.symlink_to(os.path.relpath(entry, blob.parent))
        else:
            blob.write_bytes(content)
        link = folder / "snapshots" / COMMIT / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
        (folder / "refs").mkdir(exist_ok=True)
        (folder / "refs" / "main").write_text(COMMIT)
        return blob

    def _offer(self, answers=(), states=None):
        output = io.StringIO()
        with patch("builtins.input", side_effect=list(answers)) as ask, redirect_stdout(output):
            code = offer_migration(
                [self.mine], self.shared, lambda repo: (states or {}).get(repo, PUBLIC)
            )
        return code, output.getvalue(), ask.call_count

    def _shared_files(self):
        return [path for path in self.shared.rglob("*") if not path.is_dir()]

    def test_approved_copy_reads_both_layouts_and_writes_the_classic_one(self) -> None:
        self._add("org/model", "config.json", b"{}")
        self._add("org/model", "unet/model.safetensors", b"weights", store=True)
        before = sorted(str(path) for path in self.mine.rglob("*"))
        code, output, _ = self._offer(["y"])
        self.assertEqual(code, 0, output)
        snapshot = self.shared / "models--org--model" / "snapshots" / COMMIT
        self.assertEqual((snapshot / "unet/model.safetensors").read_bytes(), b"weights")
        self.assertEqual((snapshot / "config.json").read_bytes(), b"{}")
        link = snapshot / "unet/model.safetensors"
        self.assertTrue(os.readlink(link).startswith("../../../blobs/"))
        self.assertFalse(link.resolve().is_symlink())
        self.assertEqual(
            (self.shared / "models--org--model/refs/main").read_text(), COMMIT
        )
        self.assertEqual(before, sorted(str(path) for path in self.mine.rglob("*")))
        # Nothing left to do, so the next update stays quiet.
        self.assertEqual(self._offer(), (0, "", 0))

    def test_python_bytecode_beside_model_code_is_ignored(self) -> None:
        blob = self._add("org/model", "modeling.py", b"pass")
        bytecode = blob.parent.parent / "snapshots" / COMMIT / "__pycache__/modeling.pyc"
        bytecode.parent.mkdir()
        bytecode.write_bytes(b"bytecode")
        self.assertEqual(self._offer(["y"])[0], 0)
        self.assertEqual(list(self.shared.rglob("*.pyc")), [])
        self.assertEqual(self._clean()[0], 0)
        self.assertFalse(os.path.lexists(self.mine / "models--org--model"))

    def test_nothing_is_copied_without_approval(self) -> None:
        self._add("org/model", "config.json", b"{}")
        for answer in ("", "n", EOFError()):
            with self.subTest(answer=answer):
                code, output, _ = self._offer([answer])
                self.assertEqual(code, 0)
                self.assertIn("org/model", output)
                self.assertIn(str(self.shared), output)
                self.assertEqual(self._shared_files(), [])

    def test_gated_models_need_their_own_yes_and_private_ones_never_copy(self) -> None:
        states = {"org/gated": GATED, "org/private": PRIVATE, "org/unknown": UNKNOWN}
        for repo in ("org/public", *states):
            self._add(repo, "config.json", repo.encode())
        _, output, asked = self._offer(["y", "n"], states)
        self.assertEqual(asked, 2)
        self.assertIn("org/private", output)
        self.assertEqual(
            [path.name for path in self.shared.iterdir()], ["models--org--public"]
        )
        self._offer(["y"], states)
        self.assertEqual(
            sorted(path.name for path in self.shared.iterdir()),
            ["models--org--gated", "models--org--public"],
        )

    def test_several_versions_branches_and_odd_names(self) -> None:
        self._add("org/model", "config.json", b"{}")
        self._add("org/model", "sub dir/m\u00f6del weights.bin", b"weights")
        folder = self.mine / "models--org--model"
        other = "c" * 40
        (folder / "snapshots" / other).mkdir()
        blob = folder / "blobs" / _git_sha1(b"[]")
        blob.write_bytes(b"[]")
        (folder / "snapshots" / other / "config.json").symlink_to(f"../../blobs/{blob.name}")
        (folder / "refs/pr").mkdir()
        (folder / "refs/pr/7").write_text(other)
        # Leftovers of interrupted downloads are ignored.
        (folder / "blobs/abc.incomplete").write_bytes(b"half")
        (folder / "snapshots" / COMMIT / "gone.bin").symlink_to("../../blobs/" + "d" * 64)
        (folder / "refs/stale").write_text("e" * 40)
        self.assertEqual(self._offer(["y"])[0], 0)
        team = self.shared / "models--org--model"
        self.assertEqual((team / "snapshots" / other / "config.json").read_bytes(), b"[]")
        odd = team / "snapshots" / COMMIT / "sub dir/m\u00f6del weights.bin"
        self.assertEqual(odd.read_bytes(), b"weights")
        self.assertEqual(
            sorted(str(p.relative_to(team / "refs")) for p in (team / "refs").rglob("*")),
            ["main", "pr", "pr/7"],
        )
        self.assertEqual(len(list((team / "blobs").iterdir())), 3)

    def test_same_model_in_two_caches_is_merged(self) -> None:
        self._add("org/model", "config.json", b"{}")
        first, self.mine = self.mine, self.root / "second"
        self.mine.mkdir()
        self._add("org/model", "config.json", b"{}")
        self._add("org/model", "model.bin", b"weights")
        models, _ = find_models([first, self.mine], self.shared)
        self.assertEqual([len(model.files) for model in models], [2])

    def test_strict_umask_and_private_source_are_readable_by_the_team(self) -> None:
        blob = self._add("org/model", "sub/model.bin", b"weights")
        blob.chmod(0o400)
        self.shared.chmod(0o2775)
        previous = os.umask(0o077)
        try:
            self.assertEqual(self._offer(["y"])[0], 0)
        finally:
            os.umask(previous)
        for path in self.shared.rglob("*"):
            if not path.is_symlink():
                need = 0o2770 if path.is_dir() else 0o660
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & need, need, path)

    def test_failed_copy_leaves_nothing_behind_and_resumes(self) -> None:
        self._add("org/model", "a.bin", b"first")
        self._add("org/model", "b.bin", b"second")
        real = cache_migration._copy_blob
        for error in (OSError(28, "No space left on device"), KeyboardInterrupt()):
            calls = iter([None, error])

            def flaky(source, target, name, progress, calls=calls):
                failure = next(calls)

                def stop(count):
                    raise failure

                return real(source, target, name, stop if failure else progress)

            shutil.rmtree(self.shared)
            self.shared.mkdir()
            with self.subTest(error=error), patch.object(
                cache_migration, "_copy_blob", side_effect=flaky
            ):
                if isinstance(error, KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self._offer(["y"])
                else:
                    self.assertEqual(self._offer(["y"])[0], 1)
            self.assertEqual(list(self.shared.rglob("*.falcon-tmp")), [])
            # No link may point at the file that is missing.
            self.assertEqual(list(self.shared.rglob("snapshots")), [])
            self.assertEqual(self._offer(["y"])[0], 0)
            self.assertEqual(self._offer(), (0, "", 0))

    def test_abandoned_temporary_files_are_removed_but_active_ones_kept(self) -> None:
        blob = self._add("org/model", "model.bin", b"weights")
        blobs = self.shared / "models--org--model/blobs"
        blobs.mkdir(parents=True)
        old, active = (blobs / f"{blob.name}.{x}.falcon-tmp" for x in ("old", "active"))
        old.write_bytes(b"x")
        active.write_bytes(b"x")
        os.utime(old, (0, 0))
        self.assertEqual(self._offer(["y"])[0], 0)
        self.assertFalse(old.exists())
        self.assertTrue(active.exists())

    def test_people_migrating_the_same_model_at_once(self) -> None:
        contents = [bytes([n]) * 300_000 for n in range(12)]
        for number, content in enumerate(contents):
            self._add("org/model", f"{number}.bin", content)
        context = multiprocessing.get_context("spawn")
        people = [
            context.Process(target=_migrate_quietly, args=(self.mine, self.shared))
            for _ in range(4)
        ]
        for person in people:
            person.start()
        for person in people:
            person.join(60)
        self.assertEqual([person.exitcode for person in people], [0] * 4)
        snapshot = self.shared / "models--org--model/snapshots" / COMMIT
        for number, content in enumerate(contents):
            self.assertEqual((snapshot / f"{number}.bin").read_bytes(), content)
        self.assertEqual(list(self.shared.rglob("*.falcon-tmp")), [])

    def test_full_disk_and_datasets(self) -> None:
        self._add("org/model", "model.bin", b"weights")
        (self.mine / "models--org--model").rename(self.mine / "datasets--org--data")
        self.assertEqual(self._offer(), (0, "", 0))
        self._add("org/model", "model.bin", b"weights")
        with patch.object(shutil, "disk_usage") as usage:
            usage.return_value.free = 8
            code, output, _ = self._offer(["y"])
        self.assertEqual(code, 1)
        self.assertIn("free", output)
        self.assertEqual(self._shared_files(), [])

    def test_corrupt_files_are_not_published(self) -> None:
        self._add("org/model", "model.bin", b"good").write_bytes(b"evil")
        code, output, _ = self._offer(["y"])
        self.assertEqual(code, 1)
        self.assertIn("corrupt", output)
        self.assertEqual(self._shared_files(), [])

    def test_missing_branch_pointer_is_added_to_a_complete_model(self) -> None:
        self._add("org/model", "config.json", b"{}")
        self._offer(["y"])
        ref = self.shared / "models--org--model/refs/main"
        ref.unlink()
        code, output, _ = self._offer(["y"])
        self.assertEqual(code, 0)
        self.assertIn("files already shared", output)
        self.assertEqual(ref.read_text(), COMMIT)

    def test_existing_team_files_are_kept(self) -> None:
        self._add("org/model", "config.json", b"{}")
        ref = self.shared / "models--org--model/refs/main"
        ref.parent.mkdir(parents=True)
        ref.write_text("b" * 40)
        self.assertEqual(self._offer(["y"])[0], 0)
        self.assertEqual(ref.read_text(), "b" * 40)

    def test_links_out_of_the_cache_and_plain_files_are_skipped(self) -> None:
        secret = self.root / "secret"
        secret.write_text("secret")
        blob = self._add("org/escape", "model.bin", b"x")
        blob.unlink()
        blob.symlink_to(secret)
        plain = self.mine / "models--org--plain/snapshots" / COMMIT
        plain.mkdir(parents=True)
        (plain / "config.json").write_text("{}")
        models, skipped = find_models([self.mine], self.shared)
        self.assertEqual(models, [])
        self.assertEqual(len(skipped), 2)

    def test_a_brief_lookup_failure_is_retried(self) -> None:
        for states, expected in (
            ([UNKNOWN, PUBLIC], PUBLIC),
            ([GATED], GATED),
            ([UNKNOWN] * 3, UNKNOWN),
        ):
            with patch("falcon.cache_migration.visibility", side_effect=states) as lookup:
                self.assertEqual(visibility_with_retry("org/model", wait=0), expected)
                self.assertEqual(lookup.call_count, len(states))

    def test_failed_lookups_are_explained(self) -> None:
        self._add("org/model", "config.json", b"{}")
        code, output, asked = self._offer(states={"org/model": UNKNOWN})
        self.assertEqual((code, asked, self._shared_files()), (0, 0, []))
        self.assertIn("Could not reach Hugging Face", output)

    def test_explicit_command_explains_when_there_is_nothing_to_do(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            code = offer_migration([self.mine], self.shared, requested=True)
        self.assertEqual(code, 0)
        self.assertIn("Nothing to migrate", output.getvalue())
        with patch("sys.stderr", new_callable=io.StringIO) as error:
            code = offer_migration([self.mine], self.root / "missing", requested=True)
        self.assertEqual(code, 1)
        self.assertIn("ai-team", error.getvalue())

    def _clean(self, answer="y", jobs=()):
        output = io.StringIO()
        with patch("builtins.input", return_value=answer) as ask, redirect_stdout(output):
            code = offer_cleanup(
                [self.mine], self.shared, lambda: None if jobs is None else list(jobs)
            )
        return code, output.getvalue(), ask.call_count

    def test_cleanup_deletes_verified_copies_only(self) -> None:
        self._add("org/model", "config.json", b"{}")
        self._add("org/model", "model.bin", b"weights", store=True)
        self._add("org/other", "other.bin", b"other")
        self._offer(["y"], {"org/other": PRIVATE})
        code, output, _ = self._clean()
        self.assertEqual(code, 0, output)
        local = self.mine / "models--org--model"
        self.assertFalse(os.path.lexists(local))
        team = self.shared / "models--org--model/snapshots" / COMMIT / "model.bin"
        self.assertEqual(team.read_bytes(), b"weights")
        self.assertFalse((self.mine / "blobs/ab" / ("ab" * 32)).exists())
        # The model that was not copied is untouched, and a second run is quiet.
        self.assertTrue((self.mine / "models--org--other/snapshots").is_dir())
        self.assertEqual(self._clean(), (0, "", 0))
        self.assertEqual(find_models([self.mine], self.shared)[1], [])

    def test_cleanup_warns_about_active_readers_before_asking(self) -> None:
        self._add("org/model", "model.bin", b"weights")
        self._offer(["y"])
        _, output, _ = self._clean("n")
        self.assertIn("WARNING: active jobs or programs reading these paths", output)

    def test_cleanup_stops_if_a_job_starts_after_approval(self) -> None:
        blob = self._add("org/model", "model.bin", b"weights")
        self._offer(["y"])
        states = iter([[], ["training"]])
        with patch("builtins.input", return_value="y"), redirect_stdout(io.StringIO()):
            code = offer_cleanup([self.mine], self.shared, lambda: next(states))
        self.assertEqual(code, 1)
        self.assertTrue(blob.is_file())

    def test_interrupted_delete_is_finished_next_time(self) -> None:
        self._add("org/model", "model.bin", b"weights")
        self._offer(["y"])
        with patch.object(shutil, "rmtree", side_effect=KeyboardInterrupt), self.assertRaises(
            KeyboardInterrupt
        ):
            self._clean()
        self.assertFalse((self.mine / "models--org--model").exists())
        self.assertEqual(self._clean(), (0, "", 0))
        self.assertEqual(list(self.mine.iterdir()), [])

    def test_cleanup_says_what_still_uses_the_personal_cache(self) -> None:
        self._add("org/model", "model.bin", b"weights")
        self._offer(["y"])
        output = io.StringIO()
        with patch("builtins.input", return_value="n"), redirect_stdout(output):
            offer_cleanup([self.mine], self.shared, lambda: [], ["terminals"])
        self.assertIn("Your terminals would still look in your own cache", output.getvalue())

    def test_cleanup_keeps_store_files_another_model_uses(self) -> None:
        self._add("org/model", "model.bin", b"weights", store=True)
        self._offer(["y"])
        self._add("org/other", "model.bin", b"weights", store=True)
        self._clean()
        other = self.mine / "models--org--other/snapshots" / COMMIT / "model.bin"
        self.assertEqual(other.read_bytes(), b"weights")

    def test_cleanup_deletes_nothing_when_unsafe(self) -> None:
        blob = self._add("org/model", "model.bin", b"weights")
        self._offer(["y"])
        team = self.shared / "models--org--model"
        for answer, jobs in (("n", ()), ("", ()), ("y", ("training",)), ("y", None)):
            with self.subTest(answer=answer, jobs=jobs):
                self._clean(answer, jobs)
                self.assertTrue(blob.is_file())
        # A corrupt team copy, found only by reading it.
        (team / "blobs" / blob.name).write_bytes(b"WEIGHTS")
        code, output, _ = self._clean()
        self.assertEqual(code, 1)
        self.assertIn("corrupt", output)
        self.assertEqual(blob.read_bytes(), b"weights")
        (team / "blobs" / blob.name).write_bytes(b"weights")
        # The team's branch means another version.
        (team / "refs/main").write_text("b" * 40)
        self.assertEqual(self._clean(), (0, "", 0))
        (team / "refs/main").write_text(COMMIT)
        # The user keeps something of their own in the folder.
        (blob.parent.parent / "notes.txt").write_text("mine")
        self.assertEqual(self._clean(), (0, "", 0))

    def test_unwritable_team_cache_is_silent(self) -> None:
        self._add("org/model", "config.json", b"{}")
        self.shared = self.root / "missing"
        self.assertEqual(self._offer(), (0, "", 0))

    def test_cache_locations_cover_old_settings_without_duplicates(self) -> None:
        home = self.root / "home"
        hub = home / ".cache/huggingface/hub"
        hub.mkdir(parents=True)
        found = cache_directories(
            {"HF_HOME": str(home / ".cache/huggingface")},
            {"HUGGINGFACE_HUB_CACHE": str(self.mine), "HF_HOME": "/media/beegfs-new/shared/hf"},
            home,
            "nobody-here",
        )
        self.assertEqual(found, [hub.parent, hub, self.mine])

    def test_visibility_is_public_only_when_hugging_face_says_so(self) -> None:
        def reply(body, code=200):
            def get(url, headers, **_):
                self.assertNotIn("Authorization", headers)
                return httpx.Response(code, json=body)
            return get

        def offline(url, **_):
            raise httpx.ConnectError("offline")

        for get, expected in (
            (reply({"private": False, "gated": False}), PUBLIC),
            (reply({"private": False, "gated": "auto"}), GATED),
            (reply({"private": False}), UNKNOWN),
            (reply({"private": True, "gated": False}), PRIVATE),
            (reply({}, 401), PRIVATE),
            (reply({}, 500), UNKNOWN),
            (offline, UNKNOWN),
        ):
            self.assertEqual(visibility("org/model", get), expected)


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "falconrc"

    def _write(self, environment, **runtime) -> str:
        self.config.write_text(yaml.safe_dump({
            "version": 1,
            "cluster": {"namespace": "research"},
            "runtime": {
                "volumes": ["/media/beegfs-new"], "supplemental_groups": [20100],
                "environment": environment, **runtime,
            },
        }))
        return self.config.read_text()

    def _offer(self, answer="y"):
        output = io.StringIO()
        with patch("builtins.input", return_value=answer) as ask, redirect_stdout(output):
            offer_settings(str(self.config))
        return output.getvalue(), ask.call_count

    def test_approved_change_keeps_other_settings_and_the_login(self) -> None:
        (self.root / "token").write_text("secret")
        before = self._write({
            "HF_HOME": str(self.root), "HUGGINGFACE_HUB_CACHE": "/mine",
            "UV_CACHE_DIR": "/mine/uv", "TORCH_HOME": "/torch",
        })
        output, _ = self._offer()
        self.assertIn("remove  HUGGINGFACE_HUB_CACHE: /mine", output)
        self.assertNotIn("secret", output)
        self.assertEqual(
            yaml.safe_load(self.config.read_text())["runtime"]["environment"],
            {"TORCH_HOME": "/torch", "HF_TOKEN_PATH": str(self.root / "token")},
        )
        self.assertEqual(load_config(str(self.config))["cluster"]["namespace"], "research")
        self.assertEqual((self.root / "falconrc.before-migrate").read_text(), before)
        self.assertEqual(self._offer(), ("", 0))

    def test_nothing_changes_without_approval(self) -> None:
        before = self._write({"HF_HOME": "/mine"})
        for answer in ("", "n"):
            self.assertEqual(self._offer(answer)[1], 1)
            self.assertEqual(self.config.read_text(), before)

    def test_not_offered_when_team_defaults_would_not_apply(self) -> None:
        for environment, runtime in (
            ({"HF_HOME": "/media/beegfs-new/shared/hf/hf-cache"}, {}),
            ({"HF_HOME": "/mine"}, {"shared_caches": False}),
            ({"HF_HOME": "/mine"}, {"volumes": ["/data"]}),
            ({"HF_HOME": "/mine"}, {"supplemental_groups": [1], "run_as_group": 1}),
        ):
            with self.subTest(environment=environment, runtime=runtime):
                self._write(environment, **runtime)
                self.assertEqual(self._offer(), ("", 0))


class ShellTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.home = self.root / "home dir"
        self.team = self.root / "team"
        self.home.mkdir()
        (self.team / "hf/hf-cache").mkdir(parents=True)
        (self.team / "uv/uv-cache").mkdir(parents=True)
        self.config = self.root / "falconrc"
        self._configure({})
        for target in ("falcon.shared_caches", "falcon.cache_migration"):
            patcher = patch(f"{target}.SHARED_CACHE_ROOT", str(self.team))
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("ZDOTDIR", None)

    def _configure(self, runtime) -> None:
        self.config.write_text(yaml.safe_dump(
            {"version": 1, "cluster": {"namespace": "research"}, "runtime": runtime}
        ))

    def _offer(self, answer="y"):
        output = io.StringIO()
        with patch("builtins.input", return_value=answer) as ask, redirect_stdout(output):
            offer_shell(str(self.config), self.home)
        return output.getvalue(), ask.call_count

    def test_new_terminals_use_the_team_caches_and_keep_the_login(self) -> None:
        token = self.home / "mine/token"
        token.parent.mkdir()
        token.write_text("secret")
        old = 'export HF_HOME="$HOME/mine"\nexport HUGGINGFACE_HUB_CACHE=/mine/hub\nalias k=kubectl'
        shells = [shell for shell in ("zsh", "bash") if shutil.which(shell)]
        for shell in shells:
            (self.home / f".{shell}rc").write_text(old)
        output, asked = self._offer()
        self.assertEqual(asked, 1)
        self.assertIn("rc:2: export HUGGINGFACE_HUB_CACHE=/mine/hub", output)
        self.assertNotIn("secret", output)
        self.assertNotIn("does not use", output)
        self.assertIn("source ", output)
        for shell in shells:
            with self.subTest(shell=shell):
                environment = shell_environment(shell, self.home)
                self.assertEqual(environment["HF_HOME"], f"{self.team}/hf/hf-cache")
                self.assertEqual(environment["UV_LINK_MODE"], "copy")
                self.assertEqual(environment["HF_TOKEN_PATH"], str(token))
                self.assertNotIn("HUGGINGFACE_HUB_CACHE", environment)
                text = (self.home / f".{shell}rc").read_text()
                self.assertTrue(text.startswith(old))
                self.assertEqual(
                    (self.home / f".{shell}rc.before-migrate").read_text(), old
                )
        self.assertEqual(self._offer(), ("", 0))
        # Where the team caches are not mounted, the user's settings still apply.
        self.team.rename(self.root / "unmounted")
        environment = shell_environment("bash", self.home)
        self.assertEqual(environment["HF_HOME"], f"{self.home}/mine")
        self.assertEqual(environment["HUGGINGFACE_HUB_CACHE"], "/mine/hub")

    def test_nothing_changes_without_approval_or_after_opting_out(self) -> None:
        rc = self.home / ".bashrc"
        rc.write_text("# mine\n")
        for answer in ("", "n"):
            self.assertEqual(self._offer(answer)[1], 1)
        self._configure({"shared_caches": False})
        self.assertEqual(self._offer(), ("", 0))
        self.assertEqual(rc.read_text(), "# mine\n")
        self.assertEqual(sorted(p.name for p in self.home.iterdir()), [".bashrc"])

    def test_a_shared_login_token_is_moved_out_of_the_team_cache(self) -> None:
        # Someone followed the announcement but did not set HF_TOKEN_PATH.
        (self.home / ".bashrc").write_text(
            f"export HF_HOME={self.team}/hf/hf-cache HF_XET_CACHE={self.team}/hf/xet\n"
            f"export UV_CACHE_DIR={self.team}/uv/uv-cache UV_LINK_MODE=copy\n"
        )
        self.assertEqual(self._offer()[1], 1)
        self.assertEqual(
            shell_environment("bash", self.home)["HF_TOKEN_PATH"],
            f"{self.home}/.cache/huggingface/token",
        )

    def test_edited_block_is_replaced_once_and_early_exit_is_reported(self) -> None:
        rc = self.home / ".bashrc"
        rc.write_text(
            "# >>> falcon shared caches >>>\nexport HF_HOME=/old\n"
            "# <<< falcon shared caches <<<\n# caf\u00e9\n"
        )
        self._offer()
        text = rc.read_text()
        self.assertEqual(text.count("falcon shared caches >>>"), 1)
        self.assertNotIn("export HF_HOME=/old", text)
        self.assertIn("caf\u00e9", text)
        rc.write_text("return\n")
        self.assertIn("does not use the team caches yet", self._offer()[0])


class MigrateCommandTests(unittest.TestCase):
    def test_runs_in_a_terminal_only(self) -> None:
        for tty, called in ((True, 1), (False, 0)):
            with self.subTest(tty=tty), patch(
                "falcon.cache_migration.migrate", return_value=0
            ) as migrate, patch("falcon.cli.sys.stdin") as stdin, patch(
                "falcon.cli.sys.stdout"
            ) as stdout, patch("sys.stderr", new_callable=io.StringIO):
                stdin.isatty.return_value = stdout.isatty.return_value = tty
                code = main(["migrate"])
                self.assertEqual(migrate.call_count, called)
                self.assertEqual(code == 0, tty)
                if tty:
                    migrate.assert_called_once_with(None, requested=True)


class UpdateHookTests(unittest.TestCase):
    def _update(self, *, tty: bool, status: int = 0):
        with patch("falcon.cli.install_update", return_value=status), patch(
            "falcon.cli.latest_changelog", return_value=("1", ())
        ), patch("falcon.cli.refresh_installed_skills", return_value=[]), patch(
            "falcon.cli.sys.stdin"
        ) as stdin, patch("falcon.cli.sys.stdout") as stdout, patch(
            "falcon.cli.sys.stderr"
        ), patch("falcon.cli.subprocess.run") as run:
            stdin.isatty.return_value = stdout.isatty.return_value = tty
            main(["update"])
        return run

    def test_only_a_successful_interactive_update_offers_migration(self) -> None:
        run = self._update(tty=True)
        self.assertEqual(run.call_args.args[0][1:], ["-m", "falcon.cache_migration"])
        self.assertEqual(run.call_args.kwargs["cwd"], "/")
        self._update(tty=False).assert_not_called()
        self._update(tty=True, status=1).assert_not_called()


if __name__ == "__main__":
    unittest.main()
