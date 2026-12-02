"""Offline unit tests for verified downloads, GitHub releases, archive extraction, managed layout, updates, and pruning (V-HI-04, V-HI-07, V-HI-08)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import gzip
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

try:
    from ._install_helpers_test_support import FakeOpener, FakeResponse, load_install_helpers
except ImportError:
    from _install_helpers_test_support import FakeOpener, FakeResponse, load_install_helpers


def _write_tar(path: Path, mode: str, entries: list[tuple[str, str, bytes | str]]) -> Path:
    """Build a tar archive at ``path`` from ``(kind, name, payload_or_target)`` tuples."""
    with tarfile.open(path, mode) as tf:
        for kind, name, payload in entries:
            info = tarfile.TarInfo(name=name)
            if kind == "file":
                raw = payload if isinstance(payload, bytes) else payload.encode("utf-8")
                info.size = len(raw)
                info.mode = 0o755
                tf.addfile(info, io.BytesIO(raw))
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = str(payload)
                tf.addfile(info)
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = str(payload)
                tf.addfile(info)
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                tf.addfile(info)
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tf.addfile(info)
    return path


def _write_zip(path: Path, entries: list[tuple[str, bytes, int]]) -> Path:
    """Build a ZIP archive at ``path`` from ``(name, data, unix_mode)`` tuples."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, data, unix_mode in entries:
                info = zipfile.ZipInfo(name)
                info.external_attr = unix_mode << 16
                zf.writestr(info, data)
    return path


def _release_json(tag: str, assets: list[dict], draft: bool = False, prerelease: bool = False) -> bytes:
    """Serialize a fake GitHub ``releases/latest`` JSON payload."""
    return json.dumps({
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "assets": assets,
    }).encode("utf-8")


class VerifiedDownloadTests(unittest.TestCase):
    """Verify generic ``verified_download`` and ``verified_download_file`` invariants."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_verified_download_succeeds_and_exceeds_tessdata_limit_when_allowed(self):
        """Confirm valid HTTPS downloads succeed and use configurable asset size ceilings."""
        payload = b"managed-binary-payload-" * 8
        digest = hashlib.sha256(payload).hexdigest()
        opener = FakeOpener(FakeResponse(payload, headers={"Content-Length": str(len(payload))}))
        with mock.patch.object(self.mod, "MAX_PACK_BYTES", 16):
            opts = self.mod.DownloadOptions(limit=len(payload) + 32, opener=opener, label="tool.tar.gz")
            result = self.mod.verified_download("https://example.com/tool.tar.gz", digest.upper(), opts)
        self.assertEqual(result, payload)
        self.assertEqual(opener.opened_urls, ["https://example.com/tool.tar.gz"])
        self.assertGreater(self.mod.DEFAULT_ASSET_MAX_BYTES, self.mod.MAX_PACK_BYTES)

    def test_verified_download_rejects_bad_digest_url_limit_and_final_url(self):
        """Confirm malformed digests, non-HTTPS URLs, invalid limits, and HTTP final URLs fail closed."""
        payload = b"hello"
        digest = hashlib.sha256(payload).hexdigest()
        opener = FakeOpener(FakeResponse(payload))
        with self.assertRaisesRegex(ValueError, "invalid SHA-256 digest"):
            self.mod.verified_download("https://example.com/x", "not-hex", self.mod.DownloadOptions(opener=opener))
        with self.assertRaisesRegex(ValueError, "refusing non-HTTPS download URL"):
            self.mod.verified_download("http://example.com/x", digest, self.mod.DownloadOptions(opener=opener))
        for bad_limit in (0, -10, True):
            with self.assertRaisesRegex(ValueError, "invalid download size limit"):
                self.mod.verified_download(
                    "https://example.com/x",
                    digest,
                    self.mod.DownloadOptions(limit=bad_limit, opener=opener),
                )
        self.assertEqual(opener.opened_urls, [])

        bad_final = FakeOpener(FakeResponse(payload, url="http://downgrade.example/x"))
        with self.assertRaisesRegex(ValueError, "refusing non-HTTPS final URL"):
            self.mod.verified_download("https://example.com/x", digest, self.mod.DownloadOptions(opener=bad_final))

    def test_verified_download_rejects_content_length_oversize_incomplete_and_mismatch(self):
        """Confirm bad Content-Length, oversize, empty, IncompleteRead, and SHA-256 mismatch fail."""
        payload = b"0123456789abcdef"
        digest = hashlib.sha256(payload).hexdigest()
        for bad_len in ("abc", "-1", ""):
            opener = FakeOpener(FakeResponse(payload, headers={"Content-Length": bad_len}))
            with self.assertRaisesRegex(ValueError, "invalid Content-Length"):
                self.mod.verified_download("https://example.com/a", digest, self.mod.DownloadOptions(opener=opener))

        for resp in (
            FakeResponse(payload, headers={"Content-Length": "999"}),
            FakeResponse(b""),
            FakeResponse(b"x" * 17),
            FakeResponse(b"x" * 17, headers={"Content-Length": "17"}),
        ):
            opener = FakeOpener(resp)
            with self.assertRaisesRegex(ValueError, "invalid download size"):
                self.mod.verified_download(
                    "https://example.com/a", digest, self.mod.DownloadOptions(limit=16, opener=opener)
                )

        inc_opener = FakeOpener(FakeResponse(raise_on_read=http.client.IncompleteRead(b"a", expected=10)))
        with self.assertRaisesRegex(ValueError, "incomplete download"):
            self.mod.verified_download("https://example.com/a", digest, self.mod.DownloadOptions(opener=inc_opener))

        mismatch_opener = FakeOpener(FakeResponse(b"wrong-body"))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.mod.verified_download("https://example.com/a", digest, self.mod.DownloadOptions(opener=mismatch_opener))

    def test_verified_download_file_streams_atomically_and_cleans_up_on_failure(self):
        """Confirm ``verified_download_file`` writes verified bytes and leaves no residue on failure."""
        payload = b"streamed-archive-bytes" * 4
        digest = hashlib.sha256(payload).hexdigest()
        asset = self.mod.ReleaseAsset("tool.tar.gz", "https://example.com/tool.tar.gz", digest, len(payload))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dl" / "tool.tar.gz"
            opener = FakeOpener(FakeResponse(payload, headers={"Content-Length": str(len(payload))}))
            written = self.mod.verified_download_file(dest, asset, self.mod.DownloadOptions(opener=opener))
            self.assertEqual(written, dest)
            self.assertEqual(dest.read_bytes(), payload)

            bad_dest = root / "fail" / "tool.tar.gz"
            bad_opener = FakeOpener(FakeResponse(b"corrupted"))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.mod.verified_download_file(bad_dest, asset, self.mod.DownloadOptions(opener=bad_opener))
            self.assertFalse(bad_dest.exists())
            self.assertEqual(list(bad_dest.parent.iterdir()), [])

            no_digest = self.mod.ReleaseAsset("tool.tar.gz", "https://example.com/tool.tar.gz", None)
            with self.assertRaisesRegex(ValueError, "missing SHA-256 digest"):
                self.mod.verified_download_file(root / "never" / "t", no_digest)
            self.assertFalse((root / "never").exists())

            link_dest = root / "link.tar.gz"
            link_dest.symlink_to(dest)
            with self.assertRaises(ValueError):
                self.mod.verified_download_file(link_dest, asset, self.mod.DownloadOptions(opener=opener))

    def test_verified_download_file_closes_temp_before_unlink_and_preflights_size_and_dir(self):
        """Confirm temp handle closes before unlink on stream error and preflight checks run first."""
        payload = b"hello-world"
        digest = hashlib.sha256(payload).hexdigest()
        asset = self.mod.ReleaseAsset("custom-tool.tar.gz", "https://example.com/t.tar.gz", digest, 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opener = FakeOpener(FakeResponse(payload))
            existing_dir = root / "existing_dir"
            existing_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                self.mod.verified_download_file(existing_dir, asset, self.mod.DownloadOptions(opener=opener))
            with self.assertRaisesRegex(ValueError, "custom-tool.tar.gz"):
                self.mod.verified_download_file(
                    root / "oversize.tar.gz", asset, self.mod.DownloadOptions(limit=16, opener=opener)
                )
            self.assertEqual(opener.opened_urls, [])

            events: list[str] = []
            real_ntf = tempfile.NamedTemporaryFile
            real_unlink = Path.unlink

            def spy_ntf(*args, **kwargs):
                handle = real_ntf(*args, **kwargs)
                orig_close = handle.close

                def tracked_close():
                    if not handle.closed:
                        events.append("close")
                    return orig_close()

                handle.close = tracked_close
                return handle

            def spy_unlink(path_self, *args, **kwargs):
                events.append("unlink")
                return real_unlink(path_self, *args, **kwargs)

            err_opener = FakeOpener(FakeResponse(raise_on_read=http.client.IncompleteRead(b"x", 10)))
            out_dir = root / "stream_err"
            with (
                mock.patch.object(self.mod.tempfile, "NamedTemporaryFile", side_effect=spy_ntf),
                mock.patch.object(Path, "unlink", autospec=True, side_effect=spy_unlink),
            ):
                with self.assertRaisesRegex(ValueError, "custom-tool.tar.gz"):
                    self.mod.verified_download_file(
                        out_dir / "t.tar.gz", asset, self.mod.DownloadOptions(opener=err_opener)
                    )
            self.assertEqual(events, ["close", "unlink"])
            self.assertEqual(list(out_dir.iterdir()), [])


class GithubReleaseResolutionTests(unittest.TestCase):
    """Verify ``resolve_release`` and ``match_asset`` parsing, matching, and fail-closed digests."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_resolve_release_parses_assets_and_digests(self):
        """Confirm ``resolve_release`` parses stable tags, normalized sha256 digests, and null digests."""
        digest = "A" * 64
        body = _release_json(
            "v1.2.3",
            [
                {
                    "name": "tool-linux-x86_64.tar.gz",
                    "browser_download_url": "https://github.com/org/tool/releases/download/v1.2.3/tool-linux-x86_64.tar.gz",
                    "digest": f"sha256:{digest}",
                    "size": 1024,
                },
                {
                    "name": "tool-nodigest.tar.gz",
                    "browser_download_url": "https://github.com/org/tool/releases/download/v1.2.3/tool-nodigest.tar.gz",
                    "digest": None,
                },
            ],
        )
        url = f"{self.mod.GITHUB_API_BASE}/repos/org/tool/releases/latest"
        opener = FakeOpener({url: FakeResponse(body, url=url, headers={"Content-Length": str(len(body))})})
        release = self.mod.resolve_release("org/tool", opener=opener)
        self.assertEqual(release.repo, "org/tool")
        self.assertEqual(release.tag, "v1.2.3")
        self.assertEqual(len(release.assets), 2)
        self.assertEqual(release.assets[0].sha256, "a" * 64)
        self.assertEqual(release.assets[0].size, 1024)
        self.assertIsNone(release.assets[1].sha256)

    def test_resolve_release_rejects_bad_repo_draft_prerelease_and_malformed_assets(self):
        """Confirm invalid repos, drafts, prereleases, bad digests, and bad asset metadata fail closed."""
        for bad_repo in ("noslash", "a/b/c", "../evil", "org/..", "org/repo?x=1", ""):
            with self.assertRaisesRegex(ValueError, "invalid GitHub repository"):
                self.mod.resolve_release(bad_repo, opener=FakeOpener(FakeResponse(b"{}")))

        bad_payloads = [
            b"not-json",
            b"[]",
            _release_json("v1.0", [], draft=True),
            _release_json("v1.0", [], prerelease=True),
            _release_json("", []),
            _release_json("v1.0", [{"name": "../escape", "browser_download_url": "https://x/a"}]),
            _release_json("v1.0", [{"name": "a.zip", "browser_download_url": "http://x/a"}]),
            _release_json("v1.0", [{"name": "a.zip", "browser_download_url": "https://x/a", "digest": "md5:" + "a" * 32}]),
            _release_json("v1.0", [{"name": "a.zip", "browser_download_url": "https://x/a", "digest": "sha256:short"}]),
        ]
        url = f"{self.mod.GITHUB_API_BASE}/repos/org/tool/releases/latest"
        for payload in bad_payloads:
            opener = FakeOpener({url: FakeResponse(payload, url=url)})
            with self.subTest(payload=payload[:40]):
                with self.assertRaises(ValueError):
                    self.mod.resolve_release("org/tool", opener=opener)

    def test_match_asset_prefers_ordered_patterns_and_normalizes_os_arch(self):
        """Confirm ``match_asset`` evaluates ordered patterns, normalizes arch aliases, and falls back to OS."""
        digest = "b" * 64
        release = self.mod.Release(
            repo="org/tool",
            tag="v2.0.0",
            assets=(
                self.mod.ReleaseAsset("tool_musllinux_x86_64", "https://x/musl", digest),
                self.mod.ReleaseAsset("tool_linux_x86_64", "https://x/glibc", digest),
                self.mod.ReleaseAsset("tool_linux_aarch64", "https://x/arm", digest),
                self.mod.ReleaseAsset("tool_macos_universal", "https://x/mac", digest),
                self.mod.ReleaseAsset("tool_win_x64.zip", "https://x/win", digest),
            ),
        )
        spec = self.mod.GithubSpec(
            repo="org/tool",
            asset_patterns={
                "linux_x86_64": ("tool_musllinux_x86_64", "tool_linux_x86_64"),
                "linux_aarch64": ("tool_musllinux_aarch64", "tool_linux_aarch64"),
                "darwin": "tool_macos_*",
                "windows_x86_64": "tool_win_x64.zip",
            },
            binaries=("tool",),
            archive_type="single",
        )
        linux_x64 = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        linux_arm = self.mod.Host("Linux", "arm64", "debian", "apt-get", False)
        macos_arm = self.mod.Host("Darwin", "arm64", None, "brew", False)
        win_x64 = self.mod.Host("Windows", "AMD64", None, "winget", False)
        self.assertEqual(self.mod.match_asset(release, spec, linux_x64).name, "tool_musllinux_x86_64")
        self.assertEqual(self.mod.match_asset(release, spec, linux_arm).name, "tool_linux_aarch64")
        self.assertEqual(self.mod.match_asset(release, spec, macos_arm).name, "tool_macos_universal")
        self.assertEqual(self.mod.match_asset(release, spec, win_x64).name, "tool_win_x64.zip")

    def test_match_asset_fails_closed_on_missing_digest_ambiguity_or_unsupported_host(self):
        """Confirm missing digest, ambiguous globs, missing assets, and unsupported hosts raise ValueError."""
        digest = "c" * 64
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        spec = self.mod.GithubSpec("org/tool", {"linux_x86_64": "tool-*.tar.gz"}, ("tool",), "tar.gz")

        no_digest_release = self.mod.Release(
            "org/tool", "v1.0", (self.mod.ReleaseAsset("tool-linux.tar.gz", "https://x/a", None),)
        )
        with self.assertRaisesRegex(ValueError, "missing required sha256 digest"):
            self.mod.match_asset(no_digest_release, spec, host)

        ambiguous_release = self.mod.Release(
            "org/tool",
            "v1.0",
            (
                self.mod.ReleaseAsset("tool-a.tar.gz", "https://x/a", digest),
                self.mod.ReleaseAsset("tool-b.tar.gz", "https://x/b", digest),
            ),
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.mod.match_asset(ambiguous_release, spec, host)

        empty_release = self.mod.Release("org/tool", "v1.0", ())
        with self.assertRaisesRegex(ValueError, "no release asset matching"):
            self.mod.match_asset(empty_release, spec, host)

        for bad_host in (
            self.mod.Host("FreeBSD", "x86_64", None, None, False),
            self.mod.Host("Linux", "riscv64", "debian", "apt-get", False),
        ):
            with self.assertRaises(ValueError):
                self.mod.match_asset(ambiguous_release, spec, bad_host)


class ArchiveExtractionAndPythonFloorTests(unittest.TestCase):
    """Verify safe tar/zip/single extraction, soname link preservation, and Python version floor."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_tar_extract_preserves_in_bundle_soname_links_for_gz_and_xz(self):
        """Confirm ``.tar.gz`` and ``.tar.xz`` extract cleanly and preserve relative soname chains."""
        entries = [
            ("file", "bin/llama-cli", b"#!/bin/sh\necho ok\n"),
            ("file", "lib/libggml.1.1.1.dylib", b"dylib-bytes"),
            ("symlink", "lib/libggml.1.dylib", "libggml.1.1.1.dylib"),
            ("symlink", "lib/libggml.dylib", "libggml.1.dylib"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ext, mode in ((".tar.gz", "w:gz"), (".tar.xz", "w:xz")):
                with self.subTest(ext=ext):
                    archive = _write_tar(root / f"bundle{ext}", mode, entries)
                    dest = root / f"out_{ext.replace('.', '_')}"
                    returned = self.mod.extract_archive(archive, dest)
                    self.assertEqual(returned, dest)
                    self.assertEqual((dest / "bin" / "llama-cli").read_bytes(), b"#!/bin/sh\necho ok\n")
                    link1 = dest / "lib" / "libggml.1.dylib"
                    link0 = dest / "lib" / "libggml.dylib"
                    self.assertTrue(link1.is_symlink())
                    self.assertTrue(link0.is_symlink())
                    self.assertEqual(os.readlink(link1), "libggml.1.1.1.dylib")
                    self.assertEqual(os.readlink(link0), "libggml.1.dylib")
                    self.assertEqual(link0.read_bytes(), b"dylib-bytes")

    def test_tar_extract_rejects_escapes_absolute_paths_devices_and_bombs(self):
        """Confirm escaping links, ``..``, absolute paths, FIFOs, and oversized tars fail closed."""
        bad_cases = [
            ("escape_link", [("file", "ok.txt", b"1"), ("symlink", "lib/bad", "../../etc/passwd")]),
            ("abs_link", [("symlink", "lib/abs", "/etc/passwd")]),
            ("dotdot", [("file", "../escape.txt", b"x")]),
            ("abs_path", [("file", "/tmp/evil.txt", b"x")]),
            ("fifo", [("fifo", "pipe", b"")]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, entries in bad_cases:
                with self.subTest(case=label):
                    archive = _write_tar(root / f"{label}.tar.gz", "w:gz", entries)
                    dest = root / f"dest_{label}"
                    with self.assertRaises(ValueError):
                        self.mod.extract_archive(archive, dest)
                    self.assertEqual(list(dest.iterdir()), [])

            bomb = _write_tar(root / "bomb.tar.gz", "w:gz", [("file", "big.bin", b"A" * 64)])
            with mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 32):
                with self.assertRaisesRegex(ValueError, "maximum extracted size"):
                    self.mod.extract_archive(bomb, root / "dest_bomb")

    def test_zip_extract_preserves_exec_bit_and_rejects_unsafe_members_and_bombs(self):
        """Confirm ZIP extraction preserves executable bits and blocks traversal, links, and bombs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_zip = _write_zip(
                root / "good.zip",
                [
                    ("bin/tool", b"#!/bin/sh\n", stat.S_IFREG | 0o755),
                    ("README.txt", b"hello", stat.S_IFREG | 0o644),
                    ("plain.txt", b"world", 0),
                ],
            )
            dest = root / "good_out"
            self.assertEqual(self.mod.extract_archive(good_zip, dest), dest)
            self.assertEqual((dest / "bin" / "tool").read_bytes(), b"#!/bin/sh\n")
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(os.lstat(dest / "bin" / "tool").st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(os.lstat(dest / "README.txt").st_mode), 0o644)
                self.assertEqual(stat.S_IMODE(os.lstat(dest / "plain.txt").st_mode), 0o644)

            bad_entries = [
                ("dotdot", [("../escape.txt", b"x", stat.S_IFREG | 0o644)]),
                ("nested_dotdot", [("a/../../escape.txt", b"x", stat.S_IFREG | 0o644)]),
                ("abs_posix", [("/etc/passwd", b"x", stat.S_IFREG | 0o644)]),
                ("win_drive", [("C:/Windows/win.ini", b"x", 0)]),
                ("backslash", [("a\\..\\b", b"x", 0)]),
                ("symlink", [("ok.txt", b"ok", 0), ("link", b"/etc/passwd", stat.S_IFLNK | 0o777)]),
                ("fifo", [("pipe", b"", stat.S_IFIFO | 0o644)]),
            ]
            for label, entries in bad_entries:
                with self.subTest(case=label):
                    bad_zip = _write_zip(root / f"{label}.zip", entries)
                    out = root / f"out_{label}"
                    with self.assertRaises(ValueError):
                        self.mod.extract_archive(bad_zip, out)
                    self.assertEqual(list(out.iterdir()), [])

    def test_zip_extract_enforces_size_limit_including_spoofed_header_and_single_file(self):
        """Confirm ZIP size cap catches real decompressed bytes and single-file sets ``0o755``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bomb_zip = _write_zip(root / "bomb.zip", [("big.bin", b"Z" * 128, 0)])
            with mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 32):
                with self.assertRaisesRegex(ValueError, "maximum extracted size"):
                    self.mod.extract_archive(bomb_zip, root / "bomb_out")

            spoofed_zip = _write_zip(root / "spoofed.zip", [("big.bin", b"Z" * 16, 0)])
            with (
                mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 32),
                mock.patch.object(zipfile.ZipFile, "open", return_value=io.BytesIO(b"Z" * 128)),
            ):
                with self.assertRaisesRegex(ValueError, "maximum extracted size"):
                    self.mod.extract_archive(spoofed_zip, root / "spoofed_out")

            single = root / "yt-dlp_linux"
            single.write_bytes(b"#!/bin/sh\necho yt\n")
            installed = self.mod.extract_archive(single, root / "single_out", archive_type="single")
            self.assertEqual(installed, root / "single_out" / "yt-dlp_linux")
            self.assertEqual(installed.read_bytes(), b"#!/bin/sh\necho yt\n")
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(os.lstat(installed).st_mode), 0o755)

    def test_python_floor_gate_applies_only_to_tar_extraction(self):
        """Confirm Python floor checks 3.10.12+/3.11.4+/3.12+ and gates tar, not ZIP or single-file."""
        for bad_ver in ((3, 9, 18), (3, 10, 11), (3, 11, 0), (3, 11, 3)):
            with self.assertRaisesRegex(ValueError, "3.10.12"):
                self.mod.require_safe_tar_python(bad_ver)
        for ok_ver in ((3, 10, 12), (3, 11, 4), (3, 12, 0), (3, 14, 5)):
            self.mod.require_safe_tar_python(ok_ver)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_gz = _write_tar(root / "a.tar.gz", "w:gz", [("file", "bin/x", b"hi")])
            zip_file = _write_zip(root / "a.zip", [("bin/x", b"hi", stat.S_IFREG | 0o755)])
            single = root / "yt-dlp"
            single.write_bytes(b"bin")
            with mock.patch.object(self.mod.sys, "version_info", (3, 10, 11)):
                with self.assertRaisesRegex(ValueError, "3.10.12"):
                    self.mod.extract_archive(tar_gz, root / "tar_out")
                self.assertEqual(self.mod.extract_archive(zip_file, root / "zip_out"), root / "zip_out")
                self.assertEqual(
                    self.mod.extract_archive(single, root / "single_out", "single"),
                    root / "single_out" / "yt-dlp",
                )

    def test_tar_extract_rejects_hardlinks_chained_symlinks_windows_names_with_no_residue(self):
        """Confirm hardlinks, chained symlink escapes, Windows names, and collisions leave zero residue."""
        cases = [
            ("hardlink", [("file", "a.txt", b"1"), ("hardlink", "b.txt", "a.txt")]),
            ("dir_sym_chain", [("file", "ok.txt", b"1"), ("symlink", "a/b/up", "../.."), ("symlink", "a/b/up/esc", "../../etc/passwd")]),
            ("rel_sym_chain", [("file", "ok.txt", b"1"), ("symlink", "a/b/up", "../.."), ("symlink", "a/b/out", "up/../..")]),
            ("rev_sym_chain", [("file", "ok.txt", b"1"), ("symlink", "a/b/out", "up/../.."), ("symlink", "a/b/up", "../..")]),
            ("win_colon", [("file", "ok.txt", b"1"), ("file", "sub/foo:ads", b"x")]),
            ("win_drive", [("file", "sub/C:evil", b"x")]),
            ("backslash", [("file", "a\\b", b"x")]),
            ("link_colon", [("symlink", "lib/bad", "C:evil")]),
            ("case_collide", [("file", "bin/Tool", b"1"), ("file", "bin/tool", b"2")]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, entries in cases:
                with self.subTest(case=label):
                    archive = _write_tar(root / f"{label}.tar.gz", "w:gz", entries)
                    dest = root / f"out_{label}"
                    with self.assertRaises(ValueError):
                        self.mod.extract_archive(archive, dest)
                    self.assertEqual(list(dest.iterdir()), [])

    def test_tar_extract_enforces_decompression_member_count_and_sparse_caps(self):
        """Confirm gzip decompression bombs, member-count bombs, and PAX sparse headers fail cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bomb = root / "decomp_bomb.tar.gz"
            with gzip.open(bomb, "wb") as gz:
                gz.write(b"\x00" * (64 * 1024))
            with (
                mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 512),
                mock.patch.object(self.mod, "_TAR_STREAM_SLACK_BYTES", 1024),
            ):
                dest_bomb = root / "dest_decomp"
                with self.assertRaisesRegex(ValueError, "maximum decompressed size"):
                    self.mod.extract_archive(bomb, dest_bomb)
                self.assertEqual(list(dest_bomb.iterdir()), [])

            many = _write_tar(root / "many.tar.gz", "w:gz", [("file", f"f{i}.txt", b"x") for i in range(4)])
            with mock.patch.object(self.mod, "MAX_ARCHIVE_MEMBERS", 3):
                dest_many = root / "dest_many"
                with self.assertRaisesRegex(ValueError, "maximum member count"):
                    self.mod.extract_archive(many, dest_many)
                self.assertEqual(list(dest_many.iterdir()), [])

            sparse_tar = root / "sparse.tar.gz"
            with tarfile.open(sparse_tar, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                info = tarfile.TarInfo("sparse.bin")
                info.size = 4
                info.pax_headers = {
                    "GNU.sparse.map": "0,4",
                    "GNU.sparse.size": "1024",
                    "GNU.sparse.name": "sparse.bin",
                }
                tf.addfile(info, io.BytesIO(b"1234"))
            dest_sparse = root / "dest_sparse"
            with self.assertRaisesRegex(ValueError, "sparse"):
                self.mod.extract_archive(sparse_tar, dest_sparse)
            self.assertEqual(list(dest_sparse.iterdir()), [])

    def test_zip_extract_hardening_collisions_benign_dot_member_cap_and_rollback(self):
        """Confirm ZIP accepts ``./`` prefixes, rejects collisions/ADS/caps, and rolls back spoofed bombs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dot_zip = _write_zip(root / "dot.zip", [("./bin/tool", b"#!/bin/sh\n", stat.S_IFREG | 0o755)])
            dot_out = root / "dot_out"
            self.mod.extract_archive(dot_zip, dot_out)
            self.assertEqual((dot_out / "bin" / "tool").read_bytes(), b"#!/bin/sh\n")

            bad_cases = [
                ("dup", [("bin/a", b"1", 0), ("bin/a", b"2", 0)]),
                ("case_fold", [("bin/Tool", b"1", 0), ("bin/tool", b"2", 0)]),
                ("file_dir", [("foo/", b"", stat.S_IFDIR | 0o755), ("foo", b"1", 0)]),
                ("nested_drive", [("sub/C:evil", b"1", 0)]),
                ("nested_ads", [("sub/foo:ads", b"1", 0)]),
                ("bare_dot", [("./", b"1", stat.S_IFREG | 0o644)]),
            ]
            for label, entries in bad_cases:
                with self.subTest(case=label):
                    out = root / f"out_{label}"
                    with self.assertRaises(ValueError):
                        self.mod.extract_archive(_write_zip(root / f"{label}.zip", entries), out)
                    self.assertEqual(list(out.iterdir()), [])

            cap_zip = _write_zip(root / "cap.zip", [(f"f{i}.txt", b"x", 0) for i in range(3)])
            with mock.patch.object(self.mod, "MAX_ARCHIVE_MEMBERS", 2):
                out_cap = root / "out_cap"
                with self.assertRaisesRegex(ValueError, "maximum member count"):
                    self.mod.extract_archive(cap_zip, out_cap)
                self.assertEqual(list(out_cap.iterdir()), [])

            spoofed = _write_zip(root / "spoof_rb.zip", [("ok.txt", b"ok", 0), ("big.bin", b"a" * 8, 0)])
            streams = [io.BytesIO(b"ok"), io.BytesIO(b"Z" * 128)]
            out_spoof = root / "out_spoof"
            with (
                mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 32),
                mock.patch.object(zipfile.ZipFile, "open", side_effect=streams),
            ):
                with self.assertRaisesRegex(ValueError, "maximum extracted size"):
                    self.mod.extract_archive(spoofed, out_spoof)
            self.assertEqual(list(out_spoof.iterdir()), [])

    def test_extract_archive_preflight_order_and_windows_reserved_names(self):
        """Confirm bad archive types/Python floor skip dest creation and Windows names are rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_gz = _write_tar(root / "ok.tar.gz", "w:gz", [("file", "bin/x", b"1")])
            no_dest_type = root / "never_bad_type"
            with self.assertRaises(ValueError):
                self.mod.extract_archive(tar_gz, no_dest_type, archive_type="rar")
            self.assertFalse(no_dest_type.exists())

            no_dest_py = root / "never_old_py"
            with mock.patch.object(self.mod.sys, "version_info", (3, 10, 11)):
                with self.assertRaisesRegex(ValueError, "3.10.12"):
                    self.mod.extract_archive(tar_gz, no_dest_py)
            self.assertFalse(no_dest_py.exists())

            for bad_name in ("C:evil", "foo:ads", "CON", "con.txt", "NUL", "COM1", "LPT9"):
                with self.assertRaises(ValueError):
                    self.mod._validate_layout_segment(bad_name, "helper")
                with self.assertRaises(ValueError):
                    self.mod._parse_release_asset(
                        {"name": bad_name, "browser_download_url": "https://example.com/a"}, "org/repo"
                    )
                if os.name != "nt":
                    bad_file = root / bad_name
                    bad_file.write_bytes(b"bin")
                    out = root / f"never_{bad_name.replace(':', '_')}"
                    with self.assertRaises(ValueError):
                        self.mod.extract_archive(bad_file, out, archive_type="single")
                    self.assertFalse(out.exists())


class ManagedLayoutStagingAndActivationTests(unittest.TestCase):
    """Verify ADR-003 versioned staging, rename promotion, rollback safety, and receipt activation."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _install_fake_demo_v1(self, root: Path, tools_dir: Path, receipt: Path) -> Path:
        """Install and activate fake ``demo`` v1.0.0 from a tar bundle with soname links."""
        v1_tar = _write_tar(
            root / "v1.tar.gz",
            "w:gz",
            [
                ("file", "bin/demo", b"#!/bin/sh\necho v1\n"),
                ("file", "lib/libdemo.1.0.so", b"so-v1"),
                ("symlink", "lib/libdemo.so", "libdemo.1.0.so"),
            ],
        )
        v1_bytes = v1_tar.read_bytes()
        v1_sha = hashlib.sha256(v1_bytes).hexdigest()
        api_url = f"{self.mod.GITHUB_API_BASE}/repos/org/demo/releases/latest"
        dl_url = "https://github.com/org/demo/releases/download/v1.0.0/demo-linux-x86_64.tar.gz"
        opener = FakeOpener({
            api_url: FakeResponse(
                _release_json("v1.0.0", [{"name": "demo-linux-x86_64.tar.gz", "browser_download_url": dl_url, "digest": f"sha256:{v1_sha}"}]),
                url=api_url,
            ),
            dl_url: FakeResponse(v1_bytes, url=dl_url, headers={"Content-Length": str(len(v1_bytes))}),
        })
        spec = self.mod.GithubSpec("org/demo", {"linux_x86_64": "demo-linux-x86_64.tar.gz"}, ("demo",), "tar.gz")
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        release = self.mod.resolve_release("org/demo", opener=opener)
        asset = self.mod.match_asset(release, spec, host)

        def populate_v1(staging: Path):
            archive_path = self.mod.verified_download_file(
                staging / asset.name, asset, self.mod.DownloadOptions(opener=opener)
            )
            self.mod.extract_archive(archive_path, staging)

        final_v1 = self.mod.stage_and_promote(self.mod.StageRequest(tools_dir, "demo", release.tag), populate_v1)
        target = self.mod.ReceiptTarget(receipt, tools_dir=tools_dir)
        self.mod.activate(target, "demo", {"path": str(final_v1 / "bin" / "demo"), "source": "github", "version": "v1.0.0"})
        return final_v1

    def test_end_to_end_install_and_failed_update_preserves_prior_version_and_receipt(self):
        """Confirm full fake install activates cleanly and failed updates leave prior version untouched."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_dir = root / "tools"
            receipt = root / "helpers.json"
            final_v1 = self._install_fake_demo_v1(root, tools_dir, receipt)
            self.assertEqual(final_v1, tools_dir / "demo" / "v1.0.0")
            self.assertTrue((final_v1 / "lib" / "libdemo.so").is_symlink())
            receipt_before = receipt.read_bytes()

            bad_tar = _write_tar(root / "v2_escape.tar.gz", "w:gz", [("symlink", "lib/bad", "../../etc/passwd")])
            with self.assertRaises(ValueError):
                self.mod.stage_and_promote(
                    self.mod.StageRequest(tools_dir, "demo", "v2.0.0"),
                    lambda staging: self.mod.extract_archive(bad_tar, staging),
                )

            bad_asset = self.mod.ReleaseAsset("demo.tar.gz", "https://example.com/demo.tar.gz", "0" * 64)
            bad_opener = FakeOpener(FakeResponse(b"tampered"))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.mod.stage_and_promote(
                    self.mod.StageRequest(tools_dir, "demo", "v2.0.1"),
                    lambda staging: self.mod.verified_download_file(
                        staging / bad_asset.name, bad_asset, self.mod.DownloadOptions(opener=bad_opener)
                    ),
                )
            self.assertEqual(receipt.read_bytes(), receipt_before)
            self.assertEqual([p.name for p in (tools_dir / "demo").iterdir()], ["v1.0.0"])

    def test_stage_and_promote_appends_suffix_instead_of_overwriting_existing_version(self):
        """Confirm re-promoting an existing version directory allocates ``<version>-2`` and ``-3``."""
        with tempfile.TemporaryDirectory() as tmp:
            tools_dir = Path(tmp) / "tools"
            req = self.mod.StageRequest(tools_dir, "duckdb", "v1.2.0")
            first = self.mod.stage_and_promote(req, lambda d: (d / "marker.txt").write_text("first", encoding="utf-8"))
            second = self.mod.stage_and_promote(req, lambda d: (d / "marker.txt").write_text("second", encoding="utf-8"))
            empty_slot = tools_dir / "duckdb" / "v1.2.0-3"
            empty_slot.mkdir()
            fourth = self.mod.stage_and_promote(req, lambda d: (d / "marker.txt").write_text("fourth", encoding="utf-8"))
            self.assertEqual(first.name, "v1.2.0")
            self.assertEqual(second.name, "v1.2.0-2")
            self.assertEqual(fourth.name, "v1.2.0-4")
            self.assertEqual((first / "marker.txt").read_text(encoding="utf-8"), "first")
            self.assertEqual((second / "marker.txt").read_text(encoding="utf-8"), "second")
            self.assertEqual((fourth / "marker.txt").read_text(encoding="utf-8"), "fourth")

    def test_stage_and_promote_rejects_bad_segments_and_symlinks_and_cleans_staging(self):
        """Confirm invalid helper/version names, symlinked tools_dir, and populate errors fail safely."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_dir = root / "tools"
            tools_dir.mkdir()
            for bad in ("", " ", "..", ".", ".staging-x", ".hidden", "a/b", "a\\b", f"a{os.pathsep}b"):
                with self.assertRaises(ValueError):
                    self.mod.stage_and_promote(self.mod.StageRequest(tools_dir, bad, "1.0"), lambda _d: None)
                with self.assertRaises(ValueError):
                    self.mod.stage_and_promote(self.mod.StageRequest(tools_dir, "demo", bad), lambda _d: None)

            link_tools = root / "link_tools"
            link_tools.symlink_to(tools_dir)
            with self.assertRaises(ValueError):
                self.mod.stage_and_promote(self.mod.StageRequest(link_tools, "demo", "1.0"), lambda _d: None)

            def boom(staging: Path):
                (staging / "partial.bin").write_bytes(b"partial")
                raise RuntimeError("interrupted")

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.mod.stage_and_promote(self.mod.StageRequest(tools_dir, "demo", "1.0"), boom)
            self.assertEqual(list((tools_dir / "demo").iterdir()), [])

    def test_stage_and_promote_cleans_readonly_staging_outputs_on_populate_error(self):
        """Confirm read-only files and dirs inside ``staging_dir`` are cleaned up on failure."""
        with tempfile.TemporaryDirectory() as tmp:
            tools_dir = Path(tmp) / "tools"

            def populate_readonly(staging: Path):
                ro_dir = staging / "build_out"
                ro_dir.mkdir()
                ro_file = ro_dir / "artifact.bin"
                ro_file.write_bytes(b"readonly-bytes")
                os.chmod(ro_file, 0o444)
                if os.name != "nt":
                    os.chmod(ro_dir, 0o500)
                raise RuntimeError("build failed")

            with self.assertRaisesRegex(RuntimeError, "build failed"):
                self.mod.stage_and_promote(self.mod.StageRequest(tools_dir, "demo", "1.0"), populate_readonly)
            self.assertEqual(list((tools_dir / "demo").iterdir()), [])


@dataclass(frozen=True)
class _FakeReleaseSpec:
    """Parameters for building fake GitHub release and asset download HTTP routes."""

    repo: str
    tag: str
    asset_name: str
    payload: bytes
    digest_override: str | None = None


@dataclass(frozen=True)
class _CliRunSpec:
    """Mocked host, opener, detection, and TTY settings for ``_run_cli``."""

    host: object
    opener: object | None = None
    apply_yes: bool = False
    stub_detect_none: bool = False


def _fake_release_routes(mod, spec: _FakeReleaseSpec) -> dict[str, FakeResponse]:
    """Build URL-to-response entries for one fake GitHub release and its asset download."""
    sha = spec.digest_override if spec.digest_override is not None else hashlib.sha256(spec.payload).hexdigest()
    api_url = f"{mod.GITHUB_API_BASE}/repos/{spec.repo}/releases/latest"
    dl_url = f"https://github.com/{spec.repo}/releases/download/{spec.tag}/{spec.asset_name}"
    body = _release_json(
        spec.tag,
        [{"name": spec.asset_name, "browser_download_url": dl_url, "digest": f"sha256:{sha}", "size": len(spec.payload)}],
    )
    return {
        api_url: FakeResponse(body, url=api_url, headers={"Content-Length": str(len(body))}),
        dl_url: FakeResponse(spec.payload, url=dl_url, headers={"Content-Length": str(len(spec.payload))}),
    }


def _run_cli(mod, argv: list[str], spec: _CliRunSpec) -> tuple[int, str, str]:
    """Invoke ``mod.main(argv)`` with mocked host, optional opener/detect, and optional TTY ``yes``."""
    stdout, stderr = io.StringIO(), io.StringIO()
    patches = [
        mock.patch.object(mod, "resolve_host", return_value=spec.host),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ]
    if spec.opener is not None:
        patches.append(mock.patch.object(mod, "_github_opener", return_value=spec.opener))
    if spec.stub_detect_none:
        patches.append(mock.patch.object(mod, "detect", return_value=None))
    if spec.apply_yes:
        patches.extend([
            mock.patch.object(mod.sys.stdin, "isatty", return_value=True),
            mock.patch("builtins.input", return_value="yes"),
        ])
    with contextlib.ExitStack() as stack:
        for ctx_mgr in patches:
            stack.enter_context(ctx_mgr)
        rc = mod.main(argv)
    return rc, stdout.getvalue(), stderr.getvalue()


def _executable_script_bytes(version_text: str, exit_code: int = 0) -> bytes:
    """Return a minimal POSIX shell script echoing ``version_text`` and exiting ``exit_code``."""
    return f"#!/bin/sh\necho {version_text}\nexit {exit_code}\n".encode("utf-8")


class GithubCatalogMatchingAndSourceOverrideTests(unittest.TestCase):
    """Verify V-HI-07 catalog ``GithubSpec`` matching (Linux libc selection) and ``--source`` overrides."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _release_for(self, repo: str, names: tuple[str, ...]):
        digest = "a" * 64
        assets = tuple(
            self.mod.ReleaseAsset(n, f"https://github.com/{repo}/releases/download/v1/{n}", digest)
            for n in names
        )
        return self.mod.Release(repo=repo, tag="v1", assets=assets)

    def test_yt_dlp_duckdb_typst_github_specs_match_all_platforms_and_glibc_default(self):
        """Confirm ``yt-dlp``, ``duckdb``, and ``typst`` match every OS/arch with glibc-safe Linux defaults."""
        hosts = {
            "lx64": self.mod.Host("Linux", "x86_64", "debian", "apt-get", False),
            "larm": self.mod.Host("Linux", "aarch64", "debian", "apt-get", False),
            "marm": self.mod.Host("Darwin", "arm64", None, "brew", False),
            "mx64": self.mod.Host("Darwin", "x86_64", None, "brew", False),
            "wx64": self.mod.Host("Windows", "AMD64", None, "winget", False),
            "warm": self.mod.Host("Windows", "ARM64", None, "winget", False),
        }
        yt_rel = self._release_for(
            "yt-dlp/yt-dlp",
            ("yt-dlp_linux", "yt-dlp_musllinux", "yt-dlp_linux_aarch64", "yt-dlp_musllinux_aarch64",
             "yt-dlp_macos", "yt-dlp_win.zip", "yt-dlp_win_arm64.zip"),
        )
        yt_spec = self.mod.CATALOG["yt-dlp"].github
        self.assertEqual(self.mod.match_asset(yt_rel, yt_spec, hosts["lx64"]).name, "yt-dlp_linux")
        self.assertEqual(self.mod.match_asset(yt_rel, yt_spec, hosts["larm"]).name, "yt-dlp_linux_aarch64")
        self.assertEqual(self.mod.match_asset(yt_rel, yt_spec, hosts["marm"]).name, "yt-dlp_macos")
        self.assertEqual(self.mod.match_asset(yt_rel, yt_spec, hosts["wx64"]).name, "yt-dlp_win.zip")
        self.assertEqual(self.mod.match_asset(yt_rel, yt_spec, hosts["warm"]).name, "yt-dlp_win_arm64.zip")

        duck_rel = self._release_for(
            "duckdb/duckdb",
            ("duckdb-cli-linux-amd64.tar.gz", "duckdb-cli-linux-amd64-musl.tar.gz",
             "duckdb-cli-linux-arm64.tar.gz", "duckdb-cli-linux-arm64-musl.tar.gz",
             "duckdb-cli-osx-universal.tar.gz", "duckdb-cli-windows-amd64.zip", "duckdb-cli-windows-arm64.zip"),
        )
        duck_spec = self.mod.CATALOG["duckdb"].github
        self.assertEqual(self.mod.match_asset(duck_rel, duck_spec, hosts["lx64"]).name, "duckdb-cli-linux-amd64.tar.gz")
        self.assertEqual(self.mod.match_asset(duck_rel, duck_spec, hosts["larm"]).name, "duckdb-cli-linux-arm64.tar.gz")
        self.assertEqual(self.mod.match_asset(duck_rel, duck_spec, hosts["marm"]).name, "duckdb-cli-osx-universal.tar.gz")
        self.assertEqual(self.mod.match_asset(duck_rel, duck_spec, hosts["wx64"]).name, "duckdb-cli-windows-amd64.zip")
        self.assertEqual(self.mod.match_asset(duck_rel, duck_spec, hosts["warm"]).name, "duckdb-cli-windows-arm64.zip")

        typst_rel = self._release_for(
            "typst/typst",
            ("typst-x86_64-unknown-linux-musl.tar.xz", "typst-aarch64-unknown-linux-gnu.tar.xz",
             "typst-aarch64-unknown-linux-musl.tar.xz", "typst-aarch64-apple-darwin.tar.xz",
             "typst-x86_64-apple-darwin.tar.xz", "typst-x86_64-pc-windows-msvc.zip", "typst-aarch64-pc-windows-msvc.zip"),
        )
        typst_spec = self.mod.CATALOG["typst"].github
        self.assertEqual(self.mod.match_asset(typst_rel, typst_spec, hosts["lx64"]).name, "typst-x86_64-unknown-linux-musl.tar.xz")
        self.assertEqual(self.mod.match_asset(typst_rel, typst_spec, hosts["larm"]).name, "typst-aarch64-unknown-linux-musl.tar.xz")
        self.assertEqual(self.mod.match_asset(typst_rel, typst_spec, hosts["marm"]).name, "typst-aarch64-apple-darwin.tar.xz")
        self.assertEqual(self.mod.match_asset(typst_rel, typst_spec, hosts["mx64"]).name, "typst-x86_64-apple-darwin.tar.xz")
        self.assertEqual(self.mod.match_asset(typst_rel, typst_spec, hosts["wx64"]).name, "typst-x86_64-pc-windows-msvc.zip")
        self.assertEqual(self.mod.match_asset(typst_rel, typst_spec, hosts["warm"]).name, "typst-aarch64-pc-windows-msvc.zip")

        ts_rel = self._release_for(
            "tree-sitter/tree-sitter",
            ("tree-sitter-cli-linux-x64.zip", "tree-sitter-cli-linux-arm64.zip",
             "tree-sitter-cli-macos-arm64.zip", "tree-sitter-cli-macos-x64.zip",
             "tree-sitter-cli-windows-x64.zip", "tree-sitter-cli-windows-arm64.zip"),
        )
        ts_spec = self.mod.CATALOG["tree-sitter"].github
        self.assertEqual(self.mod.match_asset(ts_rel, ts_spec, hosts["lx64"]).name, "tree-sitter-cli-linux-x64.zip")
        self.assertEqual(self.mod.match_asset(ts_rel, ts_spec, hosts["larm"]).name, "tree-sitter-cli-linux-arm64.zip")
        self.assertEqual(self.mod.match_asset(ts_rel, ts_spec, hosts["marm"]).name, "tree-sitter-cli-macos-arm64.zip")
        self.assertEqual(self.mod.match_asset(ts_rel, ts_spec, hosts["mx64"]).name, "tree-sitter-cli-macos-x64.zip")
        self.assertEqual(self.mod.match_asset(ts_rel, ts_spec, hosts["wx64"]).name, "tree-sitter-cli-windows-x64.zip")
        self.assertEqual(self.mod.match_asset(ts_rel, ts_spec, hosts["warm"]).name, "tree-sitter-cli-windows-arm64.zip")
        self.assertEqual(self.mod.receipt_key("tree-sitter"), "tree_sitter")

    def test_linux_libc_selects_glibc_vs_musl_for_yt_dlp_duckdb_and_static_typst(self):
        """Confirm glibc/default vs musl Linux selects matching yt-dlp/duckdb and static-musl typst."""
        yt_rel = self._release_for(
            "yt-dlp/yt-dlp",
            ("yt-dlp_linux", "yt-dlp_musllinux", "yt-dlp_linux_aarch64", "yt-dlp_musllinux_aarch64"),
        )
        duck_rel = self._release_for(
            "duckdb/duckdb",
            ("duckdb-cli-linux-amd64.tar.gz", "duckdb-cli-linux-amd64-musl.tar.gz",
             "duckdb-cli-linux-arm64.tar.gz", "duckdb-cli-linux-arm64-musl.tar.gz"),
        )
        typst_rel = self._release_for(
            "typst/typst",
            ("typst-x86_64-unknown-linux-musl.tar.xz", "typst-aarch64-unknown-linux-gnu.tar.xz",
             "typst-aarch64-unknown-linux-musl.tar.xz"),
        )
        cases = (
            ("x86_64", None, "yt-dlp_linux", "duckdb-cli-linux-amd64.tar.gz", "typst-x86_64-unknown-linux-musl.tar.xz"),
            ("x86_64", "glibc", "yt-dlp_linux", "duckdb-cli-linux-amd64.tar.gz", "typst-x86_64-unknown-linux-musl.tar.xz"),
            ("x86_64", "musl", "yt-dlp_musllinux", "duckdb-cli-linux-amd64-musl.tar.gz", "typst-x86_64-unknown-linux-musl.tar.xz"),
            ("aarch64", None, "yt-dlp_linux_aarch64", "duckdb-cli-linux-arm64.tar.gz", "typst-aarch64-unknown-linux-musl.tar.xz"),
            ("aarch64", "glibc", "yt-dlp_linux_aarch64", "duckdb-cli-linux-arm64.tar.gz", "typst-aarch64-unknown-linux-musl.tar.xz"),
            ("aarch64", "musl", "yt-dlp_musllinux_aarch64", "duckdb-cli-linux-arm64-musl.tar.gz", "typst-aarch64-unknown-linux-musl.tar.xz"),
        )
        for arch, libc, want_yt, want_duck, want_typst in cases:
            with self.subTest(arch=arch, libc=libc):
                host = self.mod.Host("Linux", arch, "debian", "apt-get", False, libc=libc)
                self.assertEqual(self.mod.match_asset(yt_rel, self.mod.CATALOG["yt-dlp"].github, host).name, want_yt)
                self.assertEqual(self.mod.match_asset(duck_rel, self.mod.CATALOG["duckdb"].github, host).name, want_duck)
                self.assertEqual(self.mod.match_asset(typst_rel, self.mod.CATALOG["typst"].github, host).name, want_typst)

    def test_detect_linux_libc_and_build_host_libc(self):
        """Confirm ``_detect_linux_libc`` detects glibc, musl, unknown, non-Linux, and populates ``Host.libc``."""
        with mock.patch.object(self.mod.platform, "libc_ver", return_value=("glibc", "2.39")):
            self.assertIsNone(self.mod._detect_linux_libc("Darwin"))
            self.assertIsNone(self.mod._detect_linux_libc("Windows"))
            self.assertEqual(self.mod._detect_linux_libc("Linux"), "glibc")
        with (
            mock.patch.object(self.mod.platform, "libc_ver", return_value=("", "")),
            mock.patch.object(Path, "glob", return_value=(Path("/lib/ld-musl-aarch64.so.1"),)),
        ):
            self.assertEqual(self.mod._detect_linux_libc("Linux"), "musl")
            host = self.mod._build_host("Linux", "aarch64", Path("/nonexistent-os-release"))
            self.assertEqual(host.libc, "musl")
        with (
            mock.patch.object(self.mod.platform, "libc_ver", return_value=("musl", "1.2.5")),
            mock.patch.object(Path, "glob", return_value=()),
        ):
            self.assertEqual(self.mod._detect_linux_libc("Linux"), "musl")
        with (
            mock.patch.object(self.mod.platform, "libc_ver", return_value=("", "")),
            mock.patch.object(Path, "glob", return_value=()),
        ):
            self.assertIsNone(self.mod._detect_linux_libc("Linux"))
        lower_musl = self.mod.Host("linux", "x86_64", None, None, False, libc="musl")
        self.assertEqual(
            self.mod._spec_asset_patterns(self.mod.CATALOG["yt-dlp"].github, lower_musl)[0],
            "yt-dlp_musllinux",
        )

    def test_probe_version_uses_30s_default_timeout(self):
        """Confirm ``_probe_version`` defaults to 30s so slow macOS PyInstaller binaries succeed."""
        self.assertEqual(self.mod.PROBE_TIMEOUT_SECONDS, 30)
        done = mock.Mock(returncode=0, stdout="2026.11.23\n", stderr="")
        with mock.patch.object(self.mod.subprocess, "run", return_value=done) as run_mock:
            ok, ver = self.mod._probe_version(("yt-dlp_macos", "--version"))
            self.assertEqual((ok, ver), (True, "2026.11.23"))
            self.assertEqual(run_mock.call_args.kwargs["timeout"], 30)
            ok2, ver2 = self.mod._probe_version(("yt-dlp_macos", "--version"), timeout=12)
            self.assertEqual((ok2, ver2), (True, "2026.11.23"))
            self.assertEqual(run_mock.call_args.kwargs["timeout"], 12)

    def test_duckdb_darwin_arch_split_matches_without_ambiguous_wildcard(self):
        """Confirm DuckDB splits ``darwin_aarch64`` and ``darwin_x86_64`` with no wildcard pattern."""
        duck_spec = self.mod.CATALOG["duckdb"].github
        self.assertNotIn("darwin", duck_spec.asset_patterns)
        self.assertIn("darwin_aarch64", duck_spec.asset_patterns)
        self.assertIn("darwin_x86_64", duck_spec.asset_patterns)
        for key in ("darwin_aarch64", "darwin_x86_64"):
            self.assertFalse(any("*" in pat for pat in duck_spec.asset_patterns[key]))
        marm = self.mod.Host("Darwin", "arm64", None, "brew", False)
        mx64 = self.mod.Host("Darwin", "x86_64", None, "brew", False)
        split_rel = self._release_for(
            "duckdb/duckdb", ("duckdb-cli-darwin-arm64.tar.gz", "duckdb-cli-darwin-amd64.tar.gz")
        )
        self.assertEqual(self.mod.match_asset(split_rel, duck_spec, marm).name, "duckdb-cli-darwin-arm64.tar.gz")
        self.assertEqual(self.mod.match_asset(split_rel, duck_spec, mx64).name, "duckdb-cli-darwin-amd64.tar.gz")

    def test_source_native_and_github_overrides_including_unsupported_manual(self):
        """Confirm ``--source`` overrides select native/github cleanly and unsupported combos yield manual."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        mac = self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew")
        routes = _fake_release_routes(
            self.mod, _FakeReleaseSpec("typst/typst", "v0.15.1", "typst-aarch64-apple-darwin.tar.xz", b"payload")
        )
        opener = FakeOpener(routes)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(self.mod, "detect", return_value=None):
            tools = Path(tmp) / "tools"
            mac_gh = self.mod.plan_helper(
                mac, self.mod.CATALOG["typst"], self.mod.PlanOptions(source="github", tools_dir=tools, opener=opener)
            )
            self.assertEqual(mac_gh.source, "github")
            self.assertEqual(len(mac_gh.downloads), 1)
            self.assertEqual(mac_gh.downloads[0].asset.name, "typst-aarch64-apple-darwin.tar.xz")

            deb_native = self.mod.plan_helper(
                debian, self.mod.CATALOG["typst"], self.mod.PlanOptions(source="native")
            )
            self.assertEqual(deb_native.source, "manual")
            self.assertTrue(deb_native.action.startswith("Manual action required"))

            ff_gh = self.mod.plan_helper(
                debian, self.mod.CATALOG["ffmpeg"], self.mod.PlanOptions(source="github", opener=opener)
            )
            self.assertEqual(ff_gh.source, "manual")
            self.assertIn("No GitHub release source", ff_gh.action)

            offline_step = self.mod.plan_helper(debian, self.mod.CATALOG["typst"], self.mod.PlanOptions())
            self.assertEqual(offline_step.source, "github")
            self.assertEqual(offline_step.downloads, ())


class GithubEndToEndInstallTests(unittest.TestCase):
    """Verify V-HI-07 preview, staged install, receipt activation, isolation, and ``--run`` PATH."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_preview_and_apply_install_yt_dlp_single_file_and_run_path(self):
        """Confirm ``yt-dlp`` preview writes nothing, ``--apply`` installs canonically, and ``--run`` adds PATH."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        payload = _executable_script_bytes("2026.11.23")
        sha = hashlib.sha256(payload).hexdigest()
        rel_spec = _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", payload)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            opener1 = FakeOpener(_fake_release_routes(self.mod, rel_spec))
            rc_preview, preview_out, _ = _run_cli(
                self.mod,
                ["yt-dlp", "--tools-dir", str(tools), "--receipt", str(receipt)],
                _CliRunSpec(debian, opener1, stub_detect_none=True),
            )
            self.assertEqual(rc_preview, 0)
            self.assertIn("2026.11.23", preview_out)
            self.assertIn("url: https://github.com/yt-dlp/yt-dlp/releases/download/2026.11.23/yt-dlp_musllinux", preview_out)
            self.assertIn(sha, preview_out)
            self.assertIn(f"dest: {tools / 'yt-dlp' / '2026.11.23'}", preview_out)
            self.assertFalse(tools.exists())
            self.assertFalse(receipt.exists())

            opener2 = FakeOpener(_fake_release_routes(self.mod, rel_spec))
            rc_apply, apply_out, _ = _run_cli(
                self.mod,
                ["yt-dlp", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, opener2, apply_yes=True, stub_detect_none=True),
            )
            self.assertEqual(rc_apply, 0)
            installed_dir = tools / "yt-dlp" / "2026.11.23"
            self.assertEqual([p.name for p in installed_dir.iterdir()], ["yt-dlp"])
            self.assertIn("PATH hint:", apply_out)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["yt_dlp"]["source"], "github")
            self.assertEqual(saved["helpers"]["yt_dlp"]["version"], "2026.11.23")
            self.assertEqual(saved["helpers"]["yt_dlp"]["assets"], [{"name": "yt-dlp_musllinux", "sha256": sha}])

            captured_env: list[dict[str, str]] = []
            with (
                mock.patch.object(
                    self.mod.subprocess,
                    "run",
                    side_effect=lambda _cmd, env: (captured_env.append(dict(env)) or mock.Mock(returncode=0)),
                ),
                mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True),
            ):
                self.assertEqual(self.mod.run_with_helpers(receipt, ["env"], tools_dir=tools), 0)
            self.assertTrue(captured_env[0]["PATH"].startswith(str(installed_dir) + os.pathsep))

    def test_apply_install_duckdb_tar_gz_and_typst_nested_tar_xz(self):
        """Confirm ``duckdb`` (.tar.gz) and nested ``typst`` (.tar.xz) unpack, verify, and record v2 entries."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            duck_tar = _write_tar(
                root / "duck.tar.gz", "w:gz", [("file", "duckdb", _executable_script_bytes("v2.0.1"))]
            ).read_bytes()
            typst_tar = _write_tar(
                root / "typst.tar.xz",
                "w:xz",
                [("file", "typst-x86_64-unknown-linux-musl/typst", _executable_script_bytes("typst 0.15.1"))],
            ).read_bytes()
            routes = {}
            routes.update(_fake_release_routes(self.mod, _FakeReleaseSpec("duckdb/duckdb", "v2.0.1", "duckdb-cli-linux-amd64-musl.tar.gz", duck_tar)))
            routes.update(_fake_release_routes(self.mod, _FakeReleaseSpec("typst/typst", "v0.15.1", "typst-x86_64-unknown-linux-musl.tar.xz", typst_tar)))
            rc, _, _ = _run_cli(
                self.mod,
                ["duckdb", "typst", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, FakeOpener(routes), apply_yes=True, stub_detect_none=True),
            )
            self.assertEqual(rc, 0)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["duckdb"]["path"], str(tools / "duckdb" / "v2.0.1" / "duckdb"))
            self.assertEqual(
                saved["helpers"]["typst"]["path"],
                str(tools / "typst" / "v0.15.1" / "typst-x86_64-unknown-linux-musl" / "typst"),
            )
            self.assertFalse((tools / "duckdb" / "v2.0.1" / "duckdb-cli-linux-amd64-musl.tar.gz").exists())
            self.assertFalse((tools / "typst" / "v0.15.1" / "typst-x86_64-unknown-linux-musl.tar.xz").exists())

    def test_apply_install_tree_sitter_zip_run_and_update(self):
        """Confirm ``tree-sitter`` (.zip) unpacks with 0o755, activates ``tree_sitter``, runs, and updates."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            zip_v1 = _write_zip(
                root / "ts-v1.zip", [("tree-sitter", _executable_script_bytes("tree-sitter 0.27.1"), 0o100755)]
            ).read_bytes()
            zip_v2 = _write_zip(
                root / "ts-v2.zip", [("tree-sitter", _executable_script_bytes("tree-sitter 0.27.2"), 0o100755)]
            ).read_bytes()
            sha_v1 = hashlib.sha256(zip_v1).hexdigest()
            sha_v2 = hashlib.sha256(zip_v2).hexdigest()
            routes_v1 = _fake_release_routes(
                self.mod, _FakeReleaseSpec("tree-sitter/tree-sitter", "v0.27.1", "tree-sitter-cli-linux-x64.zip", zip_v1)
            )
            rc_apply, apply_out, _ = _run_cli(
                self.mod,
                ["tree-sitter", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, FakeOpener(routes_v1), apply_yes=True, stub_detect_none=True),
            )
            self.assertEqual(rc_apply, 0)
            self.assertIn("PATH hint:", apply_out)
            v1_bin = tools / "tree-sitter" / "v0.27.1" / "tree-sitter"
            self.assertTrue(v1_bin.is_file())
            self.assertFalse((tools / "tree-sitter" / "v0.27.1" / "tree-sitter-cli-linux-x64.zip").exists())
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(v1_bin.stat().st_mode) & 0o755, 0o755)
            saved_v1 = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertNotIn("tree-sitter", saved_v1["helpers"])
            self.assertEqual(saved_v1["helpers"]["tree_sitter"]["path"], str(v1_bin))
            self.assertEqual(saved_v1["helpers"]["tree_sitter"]["source"], "github")
            self.assertEqual(saved_v1["helpers"]["tree_sitter"]["version"], "v0.27.1")
            self.assertEqual(
                saved_v1["helpers"]["tree_sitter"]["assets"],
                [{"name": "tree-sitter-cli-linux-x64.zip", "sha256": sha_v1}],
            )

            captured_env: list[dict[str, str]] = []
            with (
                mock.patch.object(
                    self.mod.subprocess,
                    "run",
                    side_effect=lambda _cmd, env: (captured_env.append(dict(env)) or mock.Mock(returncode=0)),
                ),
                mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True),
            ):
                self.assertEqual(self.mod.run_with_helpers(receipt, ["env"], tools_dir=tools), 0)
            self.assertTrue(captured_env[0]["PATH"].startswith(str(v1_bin.parent) + os.pathsep))

            routes_v2 = _fake_release_routes(
                self.mod, _FakeReleaseSpec("tree-sitter/tree-sitter", "v0.27.2", "tree-sitter-cli-linux-x64.zip", zip_v2)
            )
            rc_upd, upd_out, _ = _run_cli(
                self.mod,
                ["tree-sitter", "--tools-dir", str(tools), "--receipt", str(receipt), "--update", "--apply"],
                _CliRunSpec(debian, FakeOpener(routes_v2), apply_yes=True, stub_detect_none=True),
            )
            self.assertEqual(rc_upd, 0)
            self.assertIn("Update v0.27.1 -> v0.27.2", upd_out)
            v2_bin = tools / "tree-sitter" / "v0.27.2" / "tree-sitter"
            self.assertTrue(v2_bin.is_file())
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(v2_bin.stat().st_mode) & 0o755, 0o755)
            saved_v2 = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved_v2["helpers"]["tree_sitter"]["version"], "v0.27.2")
            self.assertEqual(
                saved_v2["helpers"]["tree_sitter"]["assets"],
                [{"name": "tree-sitter-cli-linux-x64.zip", "sha256": sha_v2}],
            )

            routes_v2_same = _fake_release_routes(
                self.mod, _FakeReleaseSpec("tree-sitter/tree-sitter", "v0.27.2", "tree-sitter-cli-linux-x64.zip", zip_v2)
            )
            rc_same, same_out, _ = _run_cli(
                self.mod,
                ["tree-sitter", "--tools-dir", str(tools), "--receipt", str(receipt), "--update"],
                _CliRunSpec(debian, FakeOpener(routes_v2_same), stub_detect_none=True),
            )
            self.assertEqual(rc_same, 0)
            self.assertIn("Up to date (v0.27.2)", same_out)

    def test_apply_github_failure_isolates_sibling_and_no_tty_cancels(self):
        """Confirm per-helper GitHub failures preserve sibling success and no-TTY cancels without writes."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        yt_spec = _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", _executable_script_bytes("2026.11.23"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            no_tty_opener = FakeOpener(_fake_release_routes(self.mod, yt_spec))
            with mock.patch.object(self.mod.sys.stdin, "isatty", return_value=False):
                rc_cancel, _, _ = _run_cli(
                    self.mod,
                    ["yt-dlp", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                    _CliRunSpec(debian, no_tty_opener, stub_detect_none=True),
                )
            self.assertEqual(rc_cancel, 1)
            self.assertFalse(tools.exists())
            self.assertFalse(receipt.exists())

            bad_duck = _write_tar(
                root / "bad_duck.tar.gz", "w:gz", [("file", "duckdb", _executable_script_bytes("broken", exit_code=1))]
            ).read_bytes()
            routes = {}
            routes.update(_fake_release_routes(self.mod, yt_spec))
            routes.update(_fake_release_routes(self.mod, _FakeReleaseSpec("duckdb/duckdb", "v2.0.1", "duckdb-cli-linux-amd64-musl.tar.gz", bad_duck)))
            rc, _, err = _run_cli(
                self.mod,
                ["yt-dlp", "duckdb", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, FakeOpener(routes), apply_yes=True, stub_detect_none=True),
            )
            self.assertEqual(rc, 1)
            self.assertIn("duckdb:", err)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertIn("yt_dlp", saved["helpers"])
            self.assertNotIn("duckdb", saved["helpers"])
            self.assertEqual(list((tools / "duckdb").iterdir()), [])

    def test_rerun_without_update_reuses_owned_receipt_even_with_system_path(self):
        """Confirm re-running ``yt-dlp`` reuses the owned receipt binary without network or ``<tag>-2``."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        payload = _executable_script_bytes("2026.11.23")
        rel_spec = _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", payload)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            rc_init, _, _ = _run_cli(
                self.mod,
                ["yt-dlp", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, FakeOpener(_fake_release_routes(self.mod, rel_spec)), apply_yes=True, stub_detect_none=True),
            )
            self.assertEqual(rc_init, 0)
            owned_bin = tools / "yt-dlp" / "2026.11.23" / "yt-dlp"
            sys_bin = root / "sys-bin" / "yt-dlp"
            sys_bin.parent.mkdir()
            sys_bin.write_bytes(_executable_script_bytes("2020.01.01"))
            sys_bin.chmod(0o755)
            no_net = mock.Mock(open=mock.Mock(side_effect=AssertionError("unexpected network call")))
            with mock.patch.object(
                self.mod, "detect", return_value=self.mod.Detected(path=str(sys_bin), version="2020.01.01")
            ):
                rc_re, out_re, _ = _run_cli(
                    self.mod,
                    ["yt-dlp", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                    _CliRunSpec(debian, no_net, apply_yes=True),
                )
            self.assertEqual(rc_re, 0)
            self.assertIn(f"Available at {owned_bin}", out_re)
            self.assertEqual([p.name for p in (tools / "yt-dlp").iterdir()], ["2026.11.23"])
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["yt_dlp"]["source"], "github")
            self.assertEqual(saved["helpers"]["yt_dlp"]["path"], str(owned_bin))

    def test_failed_activate_cleans_promoted_dir_and_rejects_pathsep_tools_dir(self):
        """Confirm failed ``activate()`` removes newly promoted dir and ``os.pathsep`` in tools_dir fails early."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            v1_bin = tools / "yt-dlp" / "2026.10.01" / "yt-dlp"
            v1_bin.parent.mkdir(parents=True)
            v1_bin.write_bytes(_executable_script_bytes("2026.10.01"))
            self.mod.activate(
                self.mod.ReceiptTarget(receipt, tools),
                "yt-dlp",
                {"path": str(v1_bin), "source": "github", "version": "2026.10.01"},
            )
            receipt_before = receipt.read_bytes()
            v2_spec = _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", _executable_script_bytes("2026.11.23"))
            with mock.patch.object(self.mod, "activate", side_effect=OSError("disk full")):
                rc, _, err = _run_cli(
                    self.mod,
                    ["yt-dlp", "--update", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                    _CliRunSpec(debian, FakeOpener(_fake_release_routes(self.mod, v2_spec)), apply_yes=True),
                )
            self.assertEqual(rc, 1)
            self.assertIn("yt-dlp: disk full", err)
            self.assertEqual([p.name for p in (tools / "yt-dlp").iterdir()], ["2026.10.01"])
            self.assertEqual(receipt.read_bytes(), receipt_before)

            bad_tools = root / f"tools{os.pathsep}bad"
            with (
                mock.patch.object(self.mod, "detect", return_value=None),
                self.assertRaisesRegex(ValueError, "must not contain"),
            ):
                self.mod.plan_helper(
                    debian,
                    self.mod.CATALOG["yt-dlp"],
                    self.mod.PlanOptions(
                        tools_dir=bad_tools,
                        opener=FakeOpener(_fake_release_routes(self.mod, v2_spec)),
                    ),
                )

    def test_malformed_upstream_tag_fails_closed_during_preview(self):
        """Confirm malicious upstream ``tag_name`` fails closed during both install and update preview."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            existing = {
                "schema": 2,
                "helpers": {
                    "yt_dlp": {
                        "path": str(tools / "yt-dlp" / "2026.10.01" / "yt-dlp"),
                        "source": "github",
                        "version": "2026.10.01",
                    }
                },
            }
            for bad_tag in ("../evil", "cli/v1", ".hidden", "CON"):
                with self.subTest(tag=bad_tag):
                    routes = _fake_release_routes(
                        self.mod, _FakeReleaseSpec("yt-dlp/yt-dlp", bad_tag, "yt-dlp_musllinux", b"bin")
                    )
                    with mock.patch.object(self.mod, "detect", return_value=None):
                        with self.assertRaises(ValueError):
                            self.mod.plan_helper(
                                debian,
                                self.mod.CATALOG["yt-dlp"],
                                self.mod.PlanOptions(tools_dir=tools, opener=FakeOpener(routes)),
                            )
                    with self.assertRaises(ValueError):
                        self.mod.plan_helper(
                            debian,
                            self.mod.CATALOG["yt-dlp"],
                            self.mod.PlanOptions(
                                update=True, tools_dir=tools, receipt=existing, opener=FakeOpener(routes)
                            ),
                        )
            self.assertFalse(tools.exists())

    def test_extract_or_place_single_honors_explicit_archive_type(self):
        """Confirm explicit ``archive_type`` overrides filename suffix in ``_extract_or_place_single``."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging_single = root / "st_single"
            staging_single.mkdir()
            fake_zip_bin = staging_single / "tool.zip"
            fake_zip_bin.write_bytes(b"#!/bin/sh\necho single\n")
            dl_single = self.mod.PlannedDownload(
                "org/t", "v1", self.mod.ReleaseAsset("tool.zip", "https://x/t", "a" * 64), root, archive_type="single"
            )
            self.mod._extract_or_place_single(
                staging_single,
                fake_zip_bin,
                self.mod._GithubStageSpec(self.mod.CATALOG["yt-dlp"], dl_single, debian),
            )
            self.assertEqual((staging_single / "yt-dlp").read_bytes(), b"#!/bin/sh\necho single\n")

            staging_tar = root / "st_tar"
            staging_tar.mkdir()
            raw_tar = _write_tar(staging_tar / "duckdb_asset", "w:gz", [("file", "duckdb", b"bin")])
            dl_tar = self.mod.PlannedDownload(
                "org/t", "v1", self.mod.ReleaseAsset("duckdb_asset", "https://x/t", "a" * 64), root, archive_type="tar.gz"
            )
            self.mod._extract_or_place_single(
                staging_tar,
                raw_tar,
                self.mod._GithubStageSpec(self.mod.CATALOG["duckdb"], dl_tar, debian),
            )
            self.assertEqual((staging_tar / "duckdb").read_bytes(), b"bin")
            self.assertFalse(raw_tar.exists())


class OwnershipScopedUpdateTests(unittest.TestCase):
    """Verify V-HI-07 and V-HI-08 ownership-scoped ``--update`` across all four receipt sources."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_native_upgrade_commands_all_five_managers_and_unavailable_cases(self):
        """Confirm ``native_upgrade_command`` produces exact commands for all 5 managers and None when blocked."""
        cases = [
            (
                self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian"),
                "ffmpeg",
                (("/usr/bin/apt-get", "update"), ("/usr/bin/apt-get", "install", "--only-upgrade", "ffmpeg")),
            ),
            (
                self.mod.Host("Linux", "x86_64", "fedora", "dnf", False, "/usr/bin/dnf", "fedora"),
                "ffmpeg",
                (("/usr/bin/sudo", "/usr/bin/dnf", "upgrade", "ffmpeg-free"),),
            ),
            (
                self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch"),
                "yt-dlp",
                (("/usr/bin/pacman", "-S", "--needed", "yt-dlp"),),
            ),
            (
                self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew"),
                "libreoffice",
                (("/opt/homebrew/bin/brew", "upgrade", "--cask", "libreoffice"),),
            ),
            (
                self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew"),
                "ffmpeg",
                (("/opt/homebrew/bin/brew", "upgrade", "ffmpeg"),),
            ),
            (
                self.mod.Host("Windows", "AMD64", None, "winget", False, "winget"),
                "ffmpeg",
                (("winget", "upgrade", "--source", "winget", "--exact", "--id", "Gyan.FFmpeg"),),
            ),
        ]
        with mock.patch.object(self.mod.shutil, "which", return_value="/usr/bin/sudo"):
            for host, helper_name, expected in cases:
                with self.subTest(manager=host.manager, helper=helper_name):
                    self.assertEqual(self.mod.native_upgrade_command(host, self.mod.CATALOG[helper_name]), expected)

        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        no_sudo = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False, "/usr/bin/apt-get", "debian")
        self.assertIsNone(self.mod.native_upgrade_command(ubuntu, self.mod.CATALOG["chromium"]))
        self.assertIsNone(self.mod.native_upgrade_command(ubuntu, self.mod.CATALOG["typst"]))
        with mock.patch.object(self.mod.shutil, "which", return_value=None):
            self.assertIsNone(self.mod.native_upgrade_command(no_sudo, self.mod.CATALOG["ffmpeg"]))

    def test_update_github_installed_to_latest_swap_and_up_to_date(self):
        """Confirm ``--update`` previews ``installed -> latest``, swaps cleanly, and reports up-to-date."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            v1_bin = tools / "yt-dlp" / "2026.10.01" / "yt-dlp"
            v1_bin.parent.mkdir(parents=True)
            v1_bin.write_bytes(_executable_script_bytes("2026.10.01"))
            self.mod.activate(
                self.mod.ReceiptTarget(receipt, tools),
                "yt-dlp",
                {"path": str(v1_bin), "source": "github", "version": "2026.10.01"},
            )
            v2_spec = _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", _executable_script_bytes("2026.11.23"))
            make_opener = lambda: FakeOpener(_fake_release_routes(self.mod, v2_spec))
            rc_pre, pre_out, _ = _run_cli(
                self.mod, ["--update", "--tools-dir", str(tools), "--receipt", str(receipt)], _CliRunSpec(debian, make_opener())
            )
            self.assertEqual(rc_pre, 0)
            self.assertIn("Update 2026.10.01 -> 2026.11.23", pre_out)

            rc_swap, _, _ = _run_cli(
                self.mod,
                ["--update", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, make_opener(), apply_yes=True),
            )
            self.assertEqual(rc_swap, 0)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["yt_dlp"]["version"], "2026.11.23")
            self.assertTrue(v1_bin.is_file())

            rc_same, up_out, _ = _run_cli(
                self.mod,
                ["--update", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, make_opener()),
            )
            self.assertEqual(rc_same, 0)
            self.assertIn("Up to date (2026.11.23)", up_out)

    def test_update_native_apply_keeps_detected_entry_untouched(self):
        """Confirm ``--update --apply`` runs native upgrade and leaves co-recorded ``detected`` untouched."""
        arch = self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "helpers.json"
            chrome = root / "chrome"
            chrome.write_text("#!/bin/sh\n", encoding="utf-8")
            ffmpeg = root / "ffmpeg"
            ffmpeg.write_text("#!/bin/sh\n", encoding="utf-8")
            receipt.write_text(
                json.dumps({
                    "schema": 2,
                    "helpers": {
                        "chromium": {"path": str(chrome), "source": "detected", "version": "130.0"},
                        "ffmpeg": {"path": str(ffmpeg), "source": "native", "version": "6.1"},
                    },
                }),
                encoding="utf-8",
            )
            ran: list[tuple[str, ...]] = []
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=arch),
                mock.patch.object(
                    self.mod,
                    "detect",
                    side_effect=lambda _h, hlp: (
                        self.mod.Detected(path=str(ffmpeg), version="7.1") if hlp.name == "ffmpeg" else None
                    ),
                ),
                mock.patch.object(
                    self.mod.subprocess,
                    "run",
                    side_effect=lambda cmd, check=False: (ran.append(tuple(cmd)) or mock.Mock(returncode=0)),
                ),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.mod.main(["--update", "--receipt", str(receipt), "--apply"])
            self.assertEqual(rc, 0)
            self.assertEqual(ran, [("/usr/bin/pacman", "-S", "--needed", "ffmpeg")])
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["helpers"]["chromium"]["version"], "130.0")
            self.assertEqual(saved["helpers"]["ffmpeg"]["version"], "7.1")

    def test_update_github_failure_preserves_prior_version_and_receipt(self):
        """Confirm failed GitHub ``--update`` leaves prior active version and receipt untouched."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            v1_bin = tools / "yt-dlp" / "2026.10.01" / "yt-dlp"
            v1_bin.parent.mkdir(parents=True)
            v1_bin.write_bytes(_executable_script_bytes("2026.10.01"))
            self.mod.activate(
                self.mod.ReceiptTarget(receipt, tools),
                "yt-dlp",
                {"path": str(v1_bin), "source": "github", "version": "2026.10.01"},
            )
            receipt_before = receipt.read_bytes()
            bad_routes = _fake_release_routes(
                self.mod,
                _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", b"tampered", digest_override="0" * 64),
            )
            rc, _, err = _run_cli(
                self.mod,
                ["yt-dlp", "--update", "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"],
                _CliRunSpec(debian, FakeOpener(bad_routes), apply_yes=True),
            )
            self.assertEqual(rc, 1)
            self.assertIn("yt-dlp:", err)
            self.assertEqual(receipt.read_bytes(), receipt_before)
            self.assertEqual([p.name for p in (tools / "yt-dlp").iterdir()], ["2026.10.01"])

    def test_update_all_four_receipt_sources_and_unowned_host_and_empty_receipt(self):
        """Confirm ``--update`` handles github, native, detected, build, unowned host tools, and empty receipts."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            empty_out = io.StringIO()
            with contextlib.redirect_stdout(empty_out):
                self.assertEqual(self.mod.main(["--update", "--receipt", str(receipt)]), 0)
            self.assertIn("No recorded helpers to update.", empty_out.getvalue())

            receipt_data = {
                "schema": 2,
                "helpers": {
                    "chromium": {"path": "/usr/bin/google-chrome", "source": "detected", "version": "131.0"},
                    "ffmpeg": {"path": "/usr/bin/ffmpeg", "source": "native", "version": "7.0"},
                    "yt_dlp": {"path": str(tools / "yt-dlp" / "2026.10.01" / "yt-dlp"), "source": "github", "version": "2026.10.01"},
                    "alpacacpp": {"path": str(tools / "alpacacpp" / "v1.1.0" / "llama-cli"), "source": "build", "version": "v1.1.0", "backend": "cpu"},
                },
            }
            receipt.write_text(json.dumps(receipt_data), encoding="utf-8")
            routes = _fake_release_routes(self.mod, _FakeReleaseSpec("yt-dlp/yt-dlp", "2026.11.23", "yt-dlp_musllinux", b"bin"))
            llama_rel_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.ALPACACPP_REPO}/releases/latest"
            llama_sha_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.ALPACACPP_REPO}/commits/v1.2.0"
            routes[llama_rel_url] = FakeResponse(_release_json("v1.2.0", []), url=llama_rel_url)
            routes[llama_sha_url] = FakeResponse(json.dumps({"sha": "a" * 40}).encode("utf-8"), url=llama_sha_url)
            cpu_probe = self.mod.LlamaProbe(compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git")
            with mock.patch.object(self.mod, "probe_llama_env", return_value=cpu_probe):
                rc, text, _ = _run_cli(
                    self.mod, ["--update", "--tools-dir", str(tools), "--receipt", str(receipt)], _CliRunSpec(debian, FakeOpener(routes))
                )
            self.assertEqual(rc, 0)
            self.assertIn("chromium — Externally managed — skipped", text)
            self.assertIn("ffmpeg — Upgrade using the system package manager", text)
            self.assertIn("['/usr/bin/apt-get', 'install', '--only-upgrade', 'ffmpeg']", text)
            self.assertNotIn("7.0 ->", text)
            self.assertIn("yt-dlp — Update 2026.10.01 -> 2026.11.23", text)
            self.assertIn("alpacacpp — Update v1.1.0 -> v1.2.0 (build cpu)", text)

            with mock.patch.object(
                self.mod, "detect", return_value=self.mod.Detected(path="/usr/bin/qpdf", version="12.0")
            ):
                unowned = self.mod.plan_helper(
                    debian, self.mod.CATALOG["qpdf"], self.mod.PlanOptions(update=True, receipt=receipt_data)
                )
            self.assertEqual(unowned.source, "detected")
            self.assertEqual(unowned.action, "Externally managed — skipped")


class ExplicitPruneTests(unittest.TestCase):
    """Verify V-HI-08 explicit ``--prune`` retention, safety, TTY gating, and flag checks."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _seed_prune_fixture(self, root: Path) -> tuple[Path, Path, dict[str, Path]]:
        """Create tools dir + v2 receipt with all 4 sources, 3 versions, and leftover staging."""
        tools, receipt = root / "tools", root / "helpers.json"
        paths: dict[str, Path] = {}
        for idx, ver in enumerate(("2026.01.01", "2026.06.01", "2026.11.23"), start=1):
            d = tools / "yt-dlp" / ver
            d.mkdir(parents=True)
            exe = d / "yt-dlp"
            exe.write_text("#!/bin/sh\n", encoding="utf-8")
            os.utime(d, (idx * 1000, idx * 1000))
            paths[f"yt_{idx}"] = d
        staging = tools / "yt-dlp" / ".staging-old"
        staging.mkdir()
        paths["staging"] = staging
        for idx, ver in enumerate(("v1.0.0", "v1.1.0", "v1.2.0"), start=1):
            d = tools / "llamacpp" / ver
            (d / "bin").mkdir(parents=True)
            (d / "bin" / "llama-cli").write_text("#!/bin/sh\n", encoding="utf-8")
            os.utime(d, (idx * 1000, idx * 1000))
            paths[f"llama_{idx}"] = d
        ext_chrome = root / "ext-chrome" / "chrome"
        ext_chrome.parent.mkdir()
        ext_chrome.write_text("#!/bin/sh\n", encoding="utf-8")
        paths["chrome"] = ext_chrome
        sys_ffmpeg = root / "sys-bin" / "ffmpeg"
        sys_ffmpeg.parent.mkdir()
        sys_ffmpeg.write_text("#!/bin/sh\n", encoding="utf-8")
        paths["ffmpeg"] = sys_ffmpeg
        receipt.write_text(
            json.dumps({
                "schema": 2,
                "helpers": {
                    "yt_dlp": {"path": str(paths["yt_3"] / "yt-dlp"), "source": "github", "version": "2026.11.23"},
                    "llamacpp": {"path": str(paths["llama_3"] / "bin" / "llama-cli"), "source": "build", "version": "v1.2.0"},
                    "chromium": {"path": str(ext_chrome), "source": "detected"},
                    "ffmpeg": {"path": str(sys_ffmpeg), "source": "native"},
                },
            }),
            encoding="utf-8",
        )
        return tools, receipt, paths

    def test_prune_preview_keeps_active_and_one_previous_and_ignores_unowned(self):
        """Confirm ``--prune`` preview lists only oldest owned versions + ``.staging-*`` without deleting."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, paths = self._seed_prune_fixture(root)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = self.mod.main(["--prune", "--tools-dir", str(tools), "--receipt", str(receipt)])
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertIn(str(paths["yt_1"]), text)
            self.assertIn(str(paths["staging"]), text)
            self.assertIn(str(paths["llama_1"]), text)
            for keep in (paths["yt_2"], paths["yt_3"], paths["llama_2"], paths["llama_3"], paths["chrome"], paths["ffmpeg"]):
                self.assertNotIn(str(keep), text)
                self.assertTrue(keep.exists())
            self.assertTrue(paths["yt_1"].exists())
            self.assertTrue(paths["staging"].exists())

    def test_prune_apply_requires_tty_yes_and_deletes_only_listed_targets(self):
        """Confirm ``--prune --apply`` cancels without TTY/yes and deletes only listed dirs after ``yes``."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, paths = self._seed_prune_fixture(root)
            no_tty_out = io.StringIO()
            with (
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=False),
                contextlib.redirect_stdout(no_tty_out),
            ):
                rc_cancel = self.mod.main(["--prune", "--apply", "--tools-dir", str(tools), "--receipt", str(receipt)])
            self.assertEqual(rc_cancel, 1)
            self.assertIn("Prune canceled.", no_tty_out.getvalue())
            self.assertTrue(paths["yt_1"].exists())
            self.assertTrue(paths["staging"].exists())

            with (
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_apply = self.mod.main(["--prune", "--apply", "--tools-dir", str(tools), "--receipt", str(receipt)])
            self.assertEqual(rc_apply, 0)
            self.assertFalse(paths["yt_1"].exists())
            self.assertFalse(paths["staging"].exists())
            self.assertFalse(paths["llama_1"].exists())
            for keep in (paths["yt_2"], paths["yt_3"], paths["llama_2"], paths["llama_3"], paths["chrome"], paths["ffmpeg"]):
                self.assertTrue(keep.exists())

            again_out = io.StringIO()
            with contextlib.redirect_stdout(again_out):
                self.assertEqual(self.mod.main(["--prune", "--tools-dir", str(tools), "--receipt", str(receipt)]), 0)
            self.assertIn("Nothing to prune.", again_out.getvalue())

    def test_prune_cli_flag_combinations_and_helper_filter(self):
        """Confirm ``--prune`` rejects invalid flag combos and supports filtering to named helpers."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, paths = self._seed_prune_fixture(root)
            for bad_argv in (
                ["--prune", "--update", "--receipt", str(receipt)],
                ["--prune", "--tess-lang", "eng", "--receipt", str(receipt)],
                ["--prune", "--source", "github", "--receipt", str(receipt)],
                ["--prune", "--llama-source", "prebuilt", "--receipt", str(receipt)],
                ["--prune", "--llama-backend", "cpu", "--receipt", str(receipt)],
                ["--prune", "--tess-sha256", f"eng={'a' * 64}", "--receipt", str(receipt)],
                ["--prune", "--tessdata-dir", str(root / "tess"), "--receipt", str(receipt)],
            ):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        self.mod.main(bad_argv)
                self.assertEqual(exc.exception.code, 2)

            with (
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.mod.main(["yt-dlp", "--prune", "--apply", "--tools-dir", str(tools), "--receipt", str(receipt)])
            self.assertEqual(rc, 0)
            self.assertFalse(paths["yt_1"].exists())
            self.assertFalse(paths["staging"].exists())
            self.assertTrue(paths["llama_1"].exists())

    def test_prune_ignores_symlink_entries_inside_helper_dir(self):
        """Confirm ``plan_prune`` never lists or follows symlinks placed inside a helper directory."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, _ = self._seed_prune_fixture(root)
            outside = root / "outside_precious"
            outside.mkdir()
            (outside / "keep.txt").write_text("safe", encoding="utf-8")
            sym_ver = tools / "yt-dlp" / "2025.01.01"
            sym_ver.symlink_to(outside)
            sym_stage = tools / "yt-dlp" / ".staging-link"
            sym_stage.symlink_to(outside)
            targets = self.mod.plan_prune(tools, self.mod.read_v2(receipt))
            listed_paths = {t.path for t in targets}
            self.assertNotIn(sym_ver, listed_paths)
            self.assertNotIn(sym_stage, listed_paths)
            self.assertTrue((outside / "keep.txt").is_file())

    def test_malicious_receipt_keys_rejected_and_duplicate_keys_deduped(self):
        """Confirm malicious receipt keys fail everywhere and duplicate normalized keys dedupe cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, paths = self._seed_prune_fixture(root)
            valid_entry = {"path": str(paths["yt_3"] / "yt-dlp"), "source": "github", "version": "2026.11.23"}
            bad_receipt = root / "bad.json"
            for bad_key in (".", "..", "yt-dlp/v1", "/tmp/victim", "../evil", "CON"):
                with self.subTest(bad_key=bad_key):
                    bad_receipt.write_text(json.dumps({"schema": 2, "helpers": {bad_key: valid_entry}}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.mod.read_v2(bad_receipt)
                    with self.assertRaises(ValueError):
                        self.mod.write_entry(root / "fresh.json", bad_key, valid_entry)
                    with self.assertRaises(ValueError):
                        self.mod.plan_prune(tools, {"schema": 2, "helpers": {bad_key: valid_entry}})

            dup_receipt = root / "dup.json"
            dup_receipt.write_text(
                json.dumps({"schema": 2, "helpers": {"yt_dlp": valid_entry, "yt-dlp": valid_entry}}),
                encoding="utf-8",
            )
            planned = self.mod.plan_prune(tools, self.mod.read_v2(dup_receipt))
            self.assertEqual([t.path for t in planned], [paths["yt_1"], paths["staging"]])
            with (
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.mod.main(["--prune", "--apply", "--tools-dir", str(tools), "--receipt", str(dup_receipt)])
            self.assertEqual(rc, 0)
            self.assertFalse(paths["yt_1"].exists())
            self.assertFalse(paths["staging"].exists())
            self.assertTrue(paths["yt_2"].exists())
            self.assertTrue(paths["yt_3"].exists())

    def test_run_prune_enforces_depth2_and_never_deletes_active_dirs(self):
        """Confirm ``_run_prune`` blocks non-depth-2 and active targets while continuing safe targets."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, paths = self._seed_prune_fixture(root)
            nested = paths["yt_3"] / "nested"
            nested.mkdir()
            injected = [
                self.mod.PruneTarget("yt-dlp", tools, "tools root"),
                self.mod.PruneTarget("yt-dlp", tools / "yt-dlp", "depth-1 helper dir"),
                self.mod.PruneTarget("yt-dlp", nested, "depth-3 subdir"),
                self.mod.PruneTarget("yt-dlp", paths["yt_3"], "active dir"),
                self.mod.PruneTarget("yt-dlp", paths["yt_1"], "older managed version"),
            ]
            stderr = io.StringIO()
            with (
                mock.patch.object(self.mod, "plan_prune", return_value=injected),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                rc = self.mod.main(["--prune", "--apply", "--tools-dir", str(tools), "--receipt", str(receipt)])
            self.assertEqual(rc, 1)
            self.assertIn("Failed to prune", stderr.getvalue())
            self.assertTrue(tools.is_dir())
            self.assertTrue((tools / "yt-dlp").is_dir())
            self.assertTrue(paths["yt_3"].is_dir())
            self.assertTrue(nested.is_dir())
            self.assertFalse(paths["yt_1"].exists())

    def test_unreadable_0o000_subdir_cleanup_and_prune_error_reporting(self):
        """Confirm ``0o000`` subdirs clean up without ``TypeError`` and failed prune exits 1 with stderr."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt, paths = self._seed_prune_fixture(root)

            def fail_with_locked(staging: Path):
                locked = staging / "locked"
                locked.mkdir()
                (locked / "f.bin").write_bytes(b"data")
                os.chmod(locked / "f.bin", 0o000)
                if os.name != "nt":
                    os.chmod(locked, 0o000)
                    self.mod._chmod_and_retry_remove(staging, os.open, str(locked))
                    os.chmod(locked, 0o000)
                raise RuntimeError("boom")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.mod.stage_and_promote(self.mod.StageRequest(tools, "demo", "1.0"), fail_with_locked)
            self.assertEqual(list((tools / "demo").iterdir()), [])

            locked_prune = paths["yt_1"] / "unreadable"
            locked_prune.mkdir()
            (locked_prune / "x").write_bytes(b"1")
            if os.name != "nt":
                os.chmod(locked_prune / "x", 0o000)
                os.chmod(locked_prune, 0o000)
            self.mod._remove_prune_target(paths["yt_1"])
            self.assertFalse(paths["yt_1"].exists())

            real_remove = self.mod._remove_prune_target
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    self.mod,
                    "_remove_prune_target",
                    side_effect=lambda p: (_ for _ in ()).throw(OSError("simulated remove failure")) if p == paths["llama_1"] else real_remove(p),
                ),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=True),
                mock.patch("builtins.input", return_value="yes"),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                rc = self.mod.main(["--prune", "--apply", "--tools-dir", str(tools), "--receipt", str(receipt)])
            self.assertEqual(rc, 1)
            self.assertIn(f"Failed to prune {paths['llama_1']}: simulated remove failure", stderr.getvalue())
            self.assertTrue(paths["llama_1"].exists())
            self.assertFalse(paths["staging"].exists())


class OwnedReceiptPathPrecedenceTests(unittest.TestCase):
    """Verify owned receipt entries never fall through to PATH after override or tampering."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _write_exec(self, path: Path, version_text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_executable_script_bytes(version_text))
        os.chmod(path, 0o755)

    def test_owned_typst_on_path_honors_source_native_override(self):
        """Confirm ``--source native`` overrides an owned ``typst`` even when its dir is on ``PATH``."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        arch = self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            typst_bin = tools / "typst" / "v0.15.1" / "typst"
            self._write_exec(typst_bin, "typst 0.15.1")
            self.mod.activate(
                self.mod.ReceiptTarget(receipt, tools),
                "typst",
                {"path": str(typst_bin), "source": "github", "version": "v0.15.1"},
            )
            with mock.patch.dict(os.environ, {"PATH": str(typst_bin.parent)}):
                rc, out, _ = _run_cli(
                    self.mod,
                    ["typst", "--source", "native", "--receipt", str(receipt), "--tools-dir", str(tools)],
                    _CliRunSpec(debian),
                )
                arch_step = self.mod.plan_helper(
                    arch,
                    self.mod.CATALOG["typst"],
                    self.mod.PlanOptions(source="native", tools_dir=tools, receipt=self.mod.read_v2(receipt)),
                )
                reused_step = self.mod.plan_helper(
                    debian,
                    self.mod.CATALOG["typst"],
                    self.mod.PlanOptions(tools_dir=tools, receipt=self.mod.read_v2(receipt)),
                )
        self.assertEqual(rc, 0)
        self.assertIn("Manual action required", out)
        self.assertNotIn("Available at", out)
        self.assertEqual(arch_step.source, "native")
        self.assertEqual(arch_step.commands, (("/usr/bin/pacman", "-S", "--needed", "typst"),))
        self.assertEqual(reused_step.source, "github")
        self.assertEqual(reused_step.action, f"Available at {typst_bin}")

    def test_symlinked_owned_typst_on_path_fails_closed(self):
        """Confirm replacing an owned ``typst`` binary with a symlink raises ``ValueError`` despite ``PATH``."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            outside = root / "outside-typst"
            self._write_exec(outside, "typst 0.15.1")
            typst_bin = tools / "typst" / "v0.15.1" / "typst"
            self._write_exec(typst_bin, "typst 0.15.1")
            self.mod.activate(
                self.mod.ReceiptTarget(receipt, tools),
                "typst",
                {"path": str(typst_bin), "source": "github", "version": "v0.15.1"},
            )
            typst_bin.unlink()
            typst_bin.symlink_to(outside)
            saved = self.mod.read_v2(receipt)
            with mock.patch.dict(os.environ, {"PATH": str(typst_bin.parent)}):
                with self.assertRaisesRegex(ValueError, "symbolic-link"):
                    self.mod.plan_helper(
                        debian,
                        self.mod.CATALOG["typst"],
                        self.mod.PlanOptions(tools_dir=tools, receipt=saved),
                    )
                with self.assertRaisesRegex(ValueError, "symbolic-link"):
                    self.mod.plan_helper(
                        debian,
                        self.mod.CATALOG["typst"],
                        self.mod.PlanOptions(source="native", tools_dir=tools, receipt=saved),
                    )

    def test_owned_llamacpp_on_path_honors_backend_and_source_overrides(self):
        """Confirm ``--alpaca-backend``, ``--alpaca-flavor``, and ``--alpaca-source`` ignore owned ``alpacacpp`` on ``PATH``."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        helper = self.mod.CATALOG["alpacacpp"]
        probe = self.mod.LlamaProbe(
            vulkan_loader=True,
            vulkan_headers=True,
            glslc_path="/usr/bin/glslc",
            compiler_path="/usr/bin/c++",
            cmake_path="/usr/bin/cmake",
            git_path="/usr/bin/git",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            cli_bin = tools / "alpacacpp" / "v1.1.0" / "bin" / "llama-cli"
            self._write_exec(cli_bin, "version: 12774")
            self._write_exec(cli_bin.parent / "llama-server", "version: 12774")
            self.mod.activate(
                self.mod.ReceiptTarget(receipt, tools),
                "alpacacpp",
                {"path": str(cli_bin), "source": "build", "version": "v1.1.0", "backend": "cpu", "flavor": "upstream"},
            )
            saved = self.mod.read_v2(receipt)
            with (
                mock.patch.dict(os.environ, {"PATH": str(cli_bin.parent)}),
                mock.patch.object(self.mod, "probe_llama_env", return_value=probe),
            ):
                vk_step = self.mod.plan_helper(
                    ubuntu,
                    helper,
                    self.mod.PlanOptions(tools_dir=tools, receipt=saved, alpaca_backend="vulkan", alpaca_backend_explicit=True),
                )
                bonsai_step = self.mod.plan_helper(
                    ubuntu,
                    helper,
                    self.mod.PlanOptions(tools_dir=tools, receipt=saved, alpaca_flavor="bonsai", alpaca_flavor_explicit=True),
                )
                pre_step = self.mod.plan_helper(
                    ubuntu,
                    helper,
                    self.mod.PlanOptions(tools_dir=tools, receipt=saved, alpaca_source="prebuilt"),
                )
                reused_step = self.mod.plan_helper(
                    ubuntu,
                    helper,
                    self.mod.PlanOptions(tools_dir=tools, receipt=saved),
                )
        self.assertEqual(vk_step.source, "build")
        self.assertNotIn("Available at", vk_step.action)
        self.assertEqual(bonsai_step.source, "build")
        self.assertNotIn("Available at", bonsai_step.action)
        self.assertEqual(pre_step.source, "github")
        self.assertNotIn("Available at", pre_step.action)
        self.assertEqual(reused_step.source, "build")
        self.assertEqual(reused_step.action, f"Available at {cli_bin}")


class AuditPass2RegressionTests(unittest.TestCase):
    """Verify R1–R3 audit remediation fixes: tar data_filter propagation, lock fd cleanup, and typed Step.status."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_tar_extraction_propagates_data_filter_sanitized_mode_and_linkname(self):
        """Confirm ``data_filter`` clears setuid and propagates sanitized mode/linkname into symlink checks."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "setuid.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                payload = b"#!/bin/sh\necho ok\n"
                info = tarfile.TarInfo("bin/tool")
                info.size, info.mode = len(payload), 0o4755
                tf.addfile(info, io.BytesIO(payload))
                link = tarfile.TarInfo("bin/alias")
                link.type, link.linkname = tarfile.SYMTYPE, "tool"
                tf.addfile(link)
            dest = root / "out"
            self.mod.extract_archive(archive, dest, "tar.gz")
            st = os.lstat(dest / "bin" / "tool")
            if os.name != "nt":
                self.assertEqual(st.st_mode & stat.S_ISUID, 0)
                self.assertEqual(stat.S_IMODE(st.st_mode), 0o755)
            self.assertEqual(os.readlink(dest / "bin" / "alias"), "tool")

            real_filter = tarfile.data_filter

            def _make_filter(link_map, mode=None):
                def _filt(member, dest_path):
                    s = real_filter(member, dest_path)
                    if s.issym() and s.name in link_map:
                        return s.replace(linkname=link_map[s.name])
                    return s.replace(mode=mode) if mode is not None and not s.issym() else s

                return _filt

            dest2 = root / "out2"
            with mock.patch.object(self.mod.tarfile, "data_filter", side_effect=_make_filter({"bin/alias": "./tool"}, 0o700)):
                self.mod.extract_archive(archive, dest2, "tar.gz")
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(os.lstat(dest2 / "bin" / "tool").st_mode), 0o700)
            self.assertEqual(os.readlink(dest2 / "bin" / "alias"), "./tool")

            chain = _write_tar(root / "chain.tar.gz", "w:gz", [("symlink", "a/b/out", "up/../.."), ("symlink", "a/b/up", ".")])
            for label, tar_path, link_map in (
                ("direct", archive, {"bin/alias": "../../etc/passwd"}),
                ("chained", chain, {"a/b/up": "../.."}),
            ):
                out_bad = root / f"out_{label}"
                with mock.patch.object(self.mod.tarfile, "data_filter", side_effect=_make_filter(link_map)):
                    with self.assertRaisesRegex(ValueError, "escapes"):
                        self.mod.extract_archive(tar_path, out_bad, "tar.gz")
                self.assertEqual(list(out_bad.iterdir()), [])

    def test_promotion_lock_closes_fd_on_flock_oserror(self):
        """Confirm ``_promotion_lock`` always closes its opened ``fd`` when ``fcntl.flock`` raises ``OSError``."""
        if self.mod.fcntl is None or os.name == "nt":
            self.skipTest("POSIX fcntl lock test")
        opened_fds: list[int] = []
        closed_fds: list[int] = []
        real_open = os.open
        real_close = os.close

        def _track_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            opened_fds.append(fd)
            return fd

        def _track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        with tempfile.TemporaryDirectory() as tmp:
            helper_dir = Path(tmp)
            with (
                mock.patch.object(self.mod.os, "open", side_effect=_track_open),
                mock.patch.object(self.mod.os, "close", side_effect=_track_close),
                mock.patch.object(self.mod.fcntl, "flock", side_effect=OSError("simulated flock error")),
            ):
                with self.assertRaisesRegex(OSError, "simulated flock error"):
                    with self.mod._promotion_lock(helper_dir):
                        self.fail("lock body must not run when flock fails")
        self.assertEqual(len(opened_fds), 1)
        self.assertEqual(closed_fds, opened_fds)

    def test_apply_plan_respects_typed_step_status_without_prose_prefixes(self):
        """Confirm ``_apply_plan`` honors typed ``Step.status`` independent of English ``action`` prose."""
        host = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt, tessdata = root / "helpers.json", root / "tessdata"
            manual_step = self.mod.Step("poppler", "Custom text", source="manual", status="manual")
            manual_ctx = self.mod._ApplyContext(
                host=host, helpers=("poppler",), steps=(manual_step,), commands=(),
                receipt=receipt, tessdata=tessdata, languages=(), missing=(),
                sha256_overrides={}, record=False, tools_dir=None, opener=None, update=False,
            )
            out_manual = io.StringIO()
            with contextlib.redirect_stdout(out_manual):
                self.assertEqual(self.mod._apply_plan(manual_ctx), 1)
            self.assertIn("Manual setup still required for poppler.", out_manual.getvalue())

            ok_steps = (
                self.mod.Step("alpacacpp", "Custom text", source="build", status="available"),
                self.mod.Step("alpacacpp", "Custom text", source="build", status="up_to_date"),
            )
            ok_ctx = self.mod._ApplyContext(
                host=host, helpers=("alpacacpp",), steps=ok_steps, commands=(),
                receipt=receipt, tessdata=tessdata, languages=(), missing=(),
                sha256_overrides={}, record=False, tools_dir=None, opener=None, update=False,
            )
            out_ok, err_ok = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_ok), contextlib.redirect_stderr(err_ok):
                self.assertEqual(self.mod._apply_plan(ok_ctx), 0)
            self.assertEqual(err_ok.getvalue(), "")

        self.assertEqual(self.mod._step_status(self.mod.Step("x", "Available at /bin/x")), "available")
        self.assertEqual(self.mod._step_status(self.mod.Step("x", "Up to date (1.0)")), "up_to_date")
        self.assertEqual(self.mod._step_status(self.mod.Step("x", "Manual action required.")), "manual")
        self.assertEqual(self.mod._step_status(self.mod.Step("x", "Externally managed — skipped")), "skipped")


if __name__ == "__main__":
    unittest.main()
