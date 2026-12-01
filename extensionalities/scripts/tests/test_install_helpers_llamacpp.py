"""Offline unit tests for llama.cpp backend probing, planning, source builds, prebuilts, and updates (V-HI-09, V-HI-10)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "install-helpers.py"
COMMIT_A = "1" * 40
COMMIT_B = "2" * 40


def load_install_helpers():
    """Load ``extensionalities/scripts/install-helpers.py`` as an isolated module."""
    spec = importlib.util.spec_from_file_location("install_helpers_llamacpp_under_test", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module spec from {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    """In-memory HTTPS response stub for offline GitHub API and asset tests."""

    def __init__(self, data: bytes, url: str = "https://example.com/a"):
        self._stream = io.BytesIO(data)
        self._url = url
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def geturl(self) -> str:
        return self._url

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


class _FakeOpener:
    """URL-routed opener returning fresh ``_FakeResponse`` objects per request."""

    def __init__(self, payloads: dict[str, bytes]):
        self._payloads = payloads
        self.opened_urls: list[str] = []

    def open(self, url, timeout=30):
        self.opened_urls.append(url)
        return _FakeResponse(self._payloads[url], url=url)


@dataclass(frozen=True)
class _StableRoutesSpec:
    """Parameters for building fake stable ``ggml-org/llama.cpp`` API routes."""

    tag: str = "v1.1.0"
    commit: str = COMMIT_A
    nightly_tag: str | None = "b12774"
    include_pointer_digest: bool = True


def _sha(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _release_bytes(tag: str, assets: list[dict], prerelease: bool = False) -> bytes:
    """Serialize a GitHub release JSON payload."""
    return json.dumps({
        "tag_name": tag,
        "draft": False,
        "prerelease": prerelease,
        "assets": assets,
    }).encode("utf-8")


def _asset_entry(name: str, url: str, data: bytes | None) -> dict:
    """Build one GitHub release asset dict with optional SHA-256 digest."""
    return {
        "name": name,
        "browser_download_url": url,
        "digest": f"sha256:{_sha(data)}" if data is not None else None,
        "size": len(data) if data is not None else 16,
    }


def _stable_routes(mod, spec: _StableRoutesSpec) -> dict[str, bytes]:
    """Build fake ``releases/latest``, ``commits/<tag>``, and optional ``nightly-tag.txt`` routes."""
    base = f"{mod.GITHUB_API_BASE}/repos/{mod.LLAMACPP_REPO}"
    assets: list[dict] = []
    routes: dict[str, bytes] = {f"{base}/commits/{spec.tag}": json.dumps({"sha": spec.commit}).encode("utf-8")}
    if spec.nightly_tag is not None:
        ptr_bytes = f"{spec.nightly_tag}\n".encode("utf-8")
        ptr_url = f"https://github.com/{mod.LLAMACPP_REPO}/releases/download/{spec.tag}/nightly-tag.txt"
        assets.append(_asset_entry("nightly-tag.txt", ptr_url, ptr_bytes if spec.include_pointer_digest else None))
        routes[ptr_url] = ptr_bytes
    routes[f"{base}/releases/latest"] = _release_bytes(spec.tag, assets, prerelease=False)
    return routes


def _zip_bytes(entries: list[tuple[str, bytes, int]]) -> bytes:
    """Build an in-memory ZIP archive from ``(name, data, unix_mode)`` tuples."""
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, data, mode in entries:
                info = zipfile.ZipInfo(name)
                info.external_attr = mode << 16
                zf.writestr(info, data)
    return buf.getvalue()


def _tar_gz_bytes(entries: list[tuple[str, str, bytes | str]]) -> bytes:
    """Build an in-memory ``.tar.gz`` archive from ``(kind, name, payload_or_target)`` tuples."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for kind, name, payload in entries:
            info = tarfile.TarInfo(name=name)
            if kind == "file":
                raw = payload if isinstance(payload, bytes) else payload.encode("utf-8")
                info.size, info.mode = len(raw), 0o755
                tf.addfile(info, io.BytesIO(raw))
            elif kind == "symlink":
                info.type, info.linkname = tarfile.SYMTYPE, str(payload)
                tf.addfile(info)
    return buf.getvalue()


@dataclass(frozen=True)
class _FakeBuildConfig:
    """Behavior toggles for simulated ``git``/``cmake``/``llama-cli`` subprocess runs."""

    head_commit: str = COMMIT_A
    version_rc: int = 0
    devices_stdout: str = "Available devices:\n  CUDA0: NVIDIA RTX 4090 (24564 MiB)\n"
    devices_stderr: str = ""
    devices_rc: int = 0


def _make_fake_build_runner(cfg: _FakeBuildConfig, calls: list[tuple[tuple[str, ...], dict]]):
    """Create a ``subprocess.run`` side-effect simulating git, cmake, and llama-cli smoke tests."""

    def _run(argv, **kwargs):
        cmd = tuple(str(part) for part in argv)
        calls.append((cmd, dict(kwargs)))
        exe = Path(cmd[0]).name
        if exe == "git" and "clone" in cmd:
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
            return mock.Mock(returncode=0, stdout="", stderr="")
        if exe == "git" and "rev-parse" in cmd:
            return mock.Mock(returncode=0, stdout=f"{cfg.head_commit}\n", stderr="")
        if exe == "git" and "checkout" in cmd:
            return mock.Mock(returncode=0, stdout="", stderr="")
        if exe == "cmake" and "-S" in cmd:
            Path(cmd[cmd.index("-B") + 1]).mkdir(parents=True, exist_ok=True)
            return mock.Mock(returncode=0, stdout="", stderr="")
        if exe == "cmake" and "--build" in cmd:
            bin_dir = Path(cmd[cmd.index("--build") + 1]) / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            for name in ("llama-cli", "llama-server", "llama-mtmd-cli"):
                (bin_dir / name).write_text("#!/bin/sh\n", encoding="utf-8")
            (bin_dir / "libllama.so.0").write_bytes(b"ELF")
            (bin_dir / "libllama.so").symlink_to("libllama.so.0")
            return mock.Mock(returncode=0, stdout="", stderr="")
        if exe in ("llama-cli", "llama-cli.exe") and "--version" in cmd:
            return mock.Mock(returncode=cfg.version_rc, stdout="version: 12774\n", stderr="")
        if exe in ("llama-cli", "llama-cli.exe") and "--list-devices" in cmd:
            return mock.Mock(returncode=cfg.devices_rc, stdout=cfg.devices_stdout, stderr=cfg.devices_stderr)
        return mock.Mock(returncode=0, stdout="", stderr="")

    return _run


class LlamaProbeAndBackendTests(unittest.TestCase):
    """Verify V-HI-09 side-effect-free host probes and ``select_llama_backend`` ordering."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_select_backend_auto_order_all_platforms(self):
        """Confirm ``auto`` picks Metal (macOS arm64), CPU (macOS x64), and CUDA -> Vulkan -> CPU."""
        mac_arm = self.mod.Host("Darwin", "arm64", None, "brew", False)
        mac_x64 = self.mod.Host("Darwin", "x86_64", None, "brew", False)
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        win = self.mod.Host("Windows", "AMD64", None, "winget", False)
        cuda_and_vk = self.mod.LlamaProbe(cuda_driver=(12, 8), vulkan_loader=True)
        vk_only = self.mod.LlamaProbe(vulkan_loader=True)
        cpu_only = self.mod.LlamaProbe()
        self.assertEqual(self.mod.select_llama_backend(mac_arm, "auto", cpu_only), "metal")
        self.assertEqual(self.mod.select_llama_backend(mac_x64, "auto", cuda_and_vk), "cpu")
        self.assertEqual(self.mod.select_llama_backend(linux, "auto", cuda_and_vk), "cuda")
        self.assertEqual(self.mod.select_llama_backend(linux, "auto", vk_only), "vulkan")
        self.assertEqual(self.mod.select_llama_backend(linux, "auto", cpu_only), "cpu")
        self.assertEqual(self.mod.select_llama_backend(win, "auto", cuda_and_vk), "cuda")
        self.assertEqual(self.mod.select_llama_backend(win, "auto", vk_only), "vulkan")
        self.assertEqual(self.mod.select_llama_backend(win, "auto", cpu_only), "cpu")

    def test_select_backend_explicit_override_and_invalid_metal_rejected(self):
        """Confirm explicit backend overrides work and ``metal`` fails on non-macOS hosts."""
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        mac = self.mod.Host("Darwin", "arm64", None, "brew", False)
        probe = self.mod.LlamaProbe(cuda_driver=(12, 8), vulkan_loader=True)
        self.assertEqual(self.mod.select_llama_backend(linux, "cpu", probe), "cpu")
        self.assertEqual(self.mod.select_llama_backend(linux, "vulkan", probe), "vulkan")
        self.assertEqual(self.mod.select_llama_backend(mac, "metal", probe), "metal")
        self.assertEqual(self.mod.select_llama_backend(mac, "cpu", probe), "cpu")
        with self.assertRaisesRegex(ValueError, "only supported on macOS"):
            self.mod.select_llama_backend(linux, "metal", probe)
        with self.assertRaisesRegex(ValueError, "unsupported llama.cpp backend"):
            self.mod.select_llama_backend(linux, "rocm", probe)

    def test_probe_cuda_driver_and_nvcc_paths(self):
        """Confirm ``nvidia-smi`` CUDA parsing and ``nvcc`` probing via PATH, standard dirs, and CUDA_HOME."""
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        smi_out = "| NVIDIA-SMI 560.35.03    Driver Version: 560.35.03    CUDA Version: 12.8 |"
        with (
            mock.patch.object(self.mod.shutil, "which", side_effect=lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None),
            mock.patch.object(self.mod.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=smi_out, stderr="")),
        ):
            self.assertEqual(self.mod._probe_cuda_driver(linux), (12, 8))

        with mock.patch.object(self.mod.shutil, "which", side_effect=lambda n: "/usr/bin/nvcc" if n == "nvcc" else None):
            self.assertEqual(self.mod._probe_nvcc(linux), "/usr/bin/nvcc")

        with tempfile.TemporaryDirectory() as tmp:
            cuda_home = Path(tmp) / "cuda"
            nvcc_bin = cuda_home / "bin" / "nvcc"
            nvcc_bin.parent.mkdir(parents=True)
            nvcc_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(nvcc_bin, 0o755)
            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.dict(os.environ, {"CUDA_HOME": str(cuda_home)}, clear=True),
                mock.patch.object(Path, "is_file", autospec=True, side_effect=lambda p: p == nvcc_bin),
            ):
                self.assertEqual(self.mod._probe_nvcc(linux), os.path.abspath(str(nvcc_bin)))

            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(Path, "is_file", autospec=True, side_effect=lambda p: str(p) == "/opt/cuda/bin/nvcc"),
                mock.patch.object(self.mod.os, "access", side_effect=lambda p, m: str(p) == "/opt/cuda/bin/nvcc"),
            ):
                self.assertEqual(self.mod._probe_nvcc(linux), "/opt/cuda/bin/nvcc")

    def test_probe_nvcc_enforces_host_paths_pathsep_and_executable_bit(self):
        """Confirm ``_probe_nvcc`` rejects non-executable files, POSIX ``:``, and foreign OS paths."""
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        win = self.mod.Host("Windows", "AMD64", None, "winget", False)
        with tempfile.TemporaryDirectory() as tmp:
            cuda_home = Path(tmp) / "cuda"
            nvcc_bin = cuda_home / "bin" / "nvcc"
            nvcc_bin.parent.mkdir(parents=True)
            nvcc_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(nvcc_bin, 0o644)
            with (
                mock.patch.object(self.mod.shutil, "which", return_value=None),
                mock.patch.dict(os.environ, {"CUDA_HOME": str(cuda_home)}, clear=True),
                mock.patch.object(Path, "is_file", autospec=True, side_effect=lambda p: p == nvcc_bin),
            ):
                self.assertIsNone(self.mod._probe_nvcc(linux))
            for bad in (r"C:\CUDA\v12.8", f"{tmp}/a:b", f"{tmp}/../cuda", "relative/cuda"):
                with mock.patch.dict(os.environ, {"CUDA_HOME": bad}, clear=True):
                    self.assertIsNone(self.mod._valid_host_env_path("CUDA_HOME", "Linux"))
            with mock.patch.dict(os.environ, {"CUDA_PATH": r"C:\CUDA\v12.8"}, clear=True):
                self.assertEqual(self.mod._valid_host_env_path("CUDA_PATH", "Windows"), r"C:\CUDA\v12.8")
            with mock.patch.dict(os.environ, {"CUDA_PATH": "/usr/local/cuda"}, clear=True):
                self.assertIsNone(self.mod._valid_host_env_path("CUDA_PATH", "Windows"))
        with mock.patch.object(self.mod.shutil, "which", side_effect=lambda n: r"C:\MSVC\cl.exe" if n == "cl" else None):
            self.assertEqual(self.mod._probe_compiler(win), r"C:\MSVC\cl.exe")

    def test_probe_vulkan_loader_headers_and_macos_xcode_clt(self):
        """Confirm Vulkan loader/dev-lib probes on Linux and ``xcode-select -p`` on macOS."""
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", False)
        mac = self.mod.Host("Darwin", "arm64", None, "brew", False)
        with (
            mock.patch.object(Path, "exists", autospec=True, side_effect=lambda p: str(p) == "/usr/lib/libvulkan.so.1"),
            mock.patch.object(self.mod.ctypes.util, "find_library", return_value=None),
        ):
            self.assertTrue(self.mod._probe_vulkan_loader(linux))
            self.assertFalse(self.mod._probe_vulkan_dev_lib(linux))
        with mock.patch.object(Path, "exists", autospec=True, side_effect=lambda p: str(p) == "/usr/lib64/libvulkan.so"):
            self.assertTrue(self.mod._probe_vulkan_dev_lib(linux))
        with (
            mock.patch.object(self.mod.subprocess, "run", return_value=mock.Mock(returncode=2, stdout="", stderr="")),
            mock.patch.object(self.mod.shutil, "which", return_value="/usr/bin/clang++"),
        ):
            self.assertIsNone(self.mod._probe_compiler(mac))
        with (
            mock.patch.object(self.mod.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="/Library/Developer/CommandLineTools\n", stderr="")),
            mock.patch.object(self.mod.shutil, "which", side_effect=lambda n: "/usr/bin/clang++" if n == "clang++" else None),
        ):
            self.assertEqual(self.mod._probe_compiler(mac), "/usr/bin/clang++")


class LlamaPlanningTests(unittest.TestCase):
    """Verify V-HI-09 toolchain, CUDA toolkit, Vulkan alternative, and tag-validation planning."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _full_tools_probe(self, **overrides):
        """Return a ``LlamaProbe`` with C++/CMake/git present plus caller overrides."""
        base = dict(compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git")
        base.update(overrides)
        return self.mod.LlamaProbe(**base)

    def test_nvcc_present_adds_no_toolkit_and_no_vulkan_alternative(self):
        """Confirm CUDA hosts with ``nvcc`` skip toolkit & alt and include relocatable Linux RPATH flags."""
        ubuntu = self.mod.Host("Linux", "aarch64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        linux_rpath = (
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        )
        for nvcc in ("/usr/bin/nvcc", "/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"):
            with self.subTest(nvcc=nvcc), tempfile.TemporaryDirectory() as tmp:
                opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec()))
                probe = self._full_tools_probe(cuda_driver=(12, 8), nvcc_path=nvcc)
                with mock.patch.object(self.mod, "probe_llama_env", return_value=probe):
                    step = self.mod.llama_plan(ubuntu, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=opener)
                self.assertEqual(step.source, "build")
                self.assertEqual(step.commands, ())
                self.assertIsNone(step.alternative)
                self.assertEqual(step.build.backend, "cuda")
                self.assertEqual(step.build.cmake_flags, ("-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", *linux_rpath))
                self.assertEqual(step.build.nvcc_dir, str(Path(nvcc).parent))

    def test_missing_nvcc_apt_adds_toolkit_debian_note_and_vulkan_alternative(self):
        """Confirm missing ``nvcc`` on APT adds ``nvidia-cuda-toolkit``, multi-GB/Debian notes, and Vulkan alt."""
        debian = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "debian")
        probe = self._full_tools_probe(cuda_driver=(12, 8), nvcc_path=None, vulkan_loader=False)
        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec()))
            with mock.patch.object(self.mod, "probe_llama_env", return_value=probe):
                step = self.mod.llama_plan(debian, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=opener)
        self.assertEqual(step.source, "build")
        self.assertEqual(step.commands[-1], ("/usr/bin/apt-get", "install", "nvidia-cuda-toolkit"))
        self.assertTrue(any("multi-GB" in note for note in step.notes))
        self.assertTrue(any("non-free" in note for note in step.notes))
        self.assertIsNotNone(step.alternative)
        self.assertEqual(step.alternative.build.backend, "vulkan")
        self.assertEqual(
            step.alternative.build.cmake_flags,
            (
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_VULKAN=ON",
                "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
                "-DCMAKE_INSTALL_RPATH=$ORIGIN",
                "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
            ),
        )
        self.assertEqual(step.alternative.commands[-1], ("/usr/bin/apt-get", "install", "libvulkan1", "libvulkan-dev", "glslc"))

    def test_missing_nvcc_pacman_adds_cuda_and_vulkan_alternative(self):
        """Confirm missing ``nvcc`` on Arch Pacman adds ``cuda`` and a ``shaderc`` Vulkan alternative."""
        arch = self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman", "arch")
        probe = self._full_tools_probe(cuda_driver=(13, 5), nvcc_path=None, vulkan_loader=False)
        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec()))
            with mock.patch.object(self.mod, "probe_llama_env", return_value=probe):
                step = self.mod.llama_plan(arch, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=opener)
        self.assertEqual(step.source, "build")
        self.assertEqual(step.commands, (("/usr/bin/pacman", "-S", "--needed", "cuda"),))
        self.assertTrue(any("/opt/cuda/bin/nvcc" in note for note in step.notes))
        self.assertEqual(step.alternative.commands, (("/usr/bin/pacman", "-S", "--needed", "vulkan-icd-loader", "vulkan-headers", "shaderc"),))
        self.assertIn("-DGGML_VULKAN=ON", step.alternative.build.cmake_flags)
        self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", step.alternative.build.cmake_flags)

    def test_missing_nvcc_fedora_and_generic_manual_plus_split_vulkan_probes(self):
        """Confirm Fedora manual guidance, generic non-dnf guidance, and independent Fedora Vulkan dev probes."""
        fedora = self.mod.Host("Linux", "x86_64", "fedora", "dnf", True, "/usr/bin/dnf", "fedora")
        other = self.mod.Host("Linux", "x86_64", None, None, True)
        probe = self._full_tools_probe(cuda_driver=(12, 8), nvcc_path=None, vulkan_loader=False)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(self.mod, "probe_llama_env", return_value=probe):
                step = self.mod.llama_plan(fedora, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec())))
                other_step = self.mod.llama_plan(other, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec())))
        self.assertEqual(step.source, "manual")
        self.assertIn("Fedora requires NVIDIA's external repository", step.action)
        self.assertNotIn("Fedora", other_step.action)
        self.assertEqual(
            step.alternative.commands,
            (("/usr/bin/dnf", "install", "vulkan-loader", "vulkan-loader-devel", "vulkan-headers", "glslc"),),
        )
        hdrs_only = self._full_tools_probe(vulkan_loader=True, vulkan_headers=True, vulkan_dev_lib=False, glslc_path="/usr/bin/glslc")
        dev_only = self._full_tools_probe(vulkan_loader=True, vulkan_headers=False, vulkan_dev_lib=True, glslc_path="/usr/bin/glslc")
        self.assertEqual(self.mod._llama_vulkan_packages(fedora, hdrs_only), ("vulkan-loader-devel",))
        self.assertEqual(self.mod._llama_vulkan_packages(fedora, dev_only), ("vulkan-headers",))

    def test_toolchain_packages_linux_and_macos_xcode_clt(self):
        """Confirm missing C++/CMake/git packages, Xcode CLT guidance, and Darwin RPATH/Metal flags."""
        hosts = [
            (self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get"), ("/usr/bin/apt-get", "install", "build-essential", "cmake", "git")),
            (self.mod.Host("Linux", "x86_64", "fedora", "dnf", True, "/usr/bin/dnf"), ("/usr/bin/dnf", "install", "gcc-c++", "cmake", "git")),
            (self.mod.Host("Linux", "x86_64", "arch", "pacman", True, "/usr/bin/pacman"), ("/usr/bin/pacman", "-S", "--needed", "base-devel", "cmake", "git")),
        ]
        linux_rpath = ("-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON")
        mac_rpath = ("-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=@loader_path", "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON")
        with tempfile.TemporaryDirectory() as tmp:
            for host, expected_cmd in hosts:
                opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec()))
                with mock.patch.object(self.mod, "probe_llama_env", return_value=self.mod.LlamaProbe()):
                    step = self.mod.llama_plan(host, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=opener)
                self.assertEqual(step.commands[-1], expected_cmd)
                self.assertEqual(step.build.cmake_flags, ("-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", *linux_rpath))

            mac_arm = self.mod.Host("Darwin", "arm64", None, "brew", False, "/opt/homebrew/bin/brew")
            mac_x64 = self.mod.Host("Darwin", "x86_64", None, "brew", False, "/usr/local/bin/brew")
            with mock.patch.object(self.mod, "probe_llama_env", return_value=self.mod.LlamaProbe()):
                no_clt = self.mod.llama_plan(mac_arm, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec())))
            self.assertEqual(no_clt.source, "manual")
            self.assertIn("xcode-select --install", no_clt.action)
            clt_probe = self.mod.LlamaProbe(compiler_path="/usr/bin/clang++")
            with mock.patch.object(self.mod, "probe_llama_env", return_value=clt_probe):
                arm_step = self.mod.llama_plan(mac_arm, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec())))
                x64_step = self.mod.llama_plan(mac_x64, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec())))
                vk_step = self.mod.llama_plan(
                    mac_arm, self.mod.PlanOptions(tools_dir=Path(tmp), llama_backend="vulkan", llama_backend_explicit=True),
                    opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec())),
                )
            self.assertEqual(arm_step.commands, (("/opt/homebrew/bin/brew", "install", "cmake", "git"),))
            self.assertEqual(arm_step.build.cmake_flags, ("-DCMAKE_BUILD_TYPE=Release", *mac_rpath))
            self.assertEqual(x64_step.build.cmake_flags, ("-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_METAL=OFF", *mac_rpath))
            self.assertEqual(vk_step.build.cmake_flags, ("-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_METAL=OFF", *mac_rpath))

    def test_tag_validation_allowlist_url_encoding_and_bad_commit(self):
        """Confirm tags with leading '-', URL metacharacters, or bad SHAs fail closed and '+' is URL-encoded."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        with tempfile.TemporaryDirectory() as tmp:
            bad_tag_opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec(tag="-evil")))
            with self.assertRaisesRegex(ValueError, "starting with '-'"):
                self.mod.llama_plan(ubuntu, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=bad_tag_opener)
            for bad_tag in ("v1?x=1", "v1#frag", "v1%2f", "v1&y=2", "v1=2", "v1 2"):
                with self.subTest(bad_tag=bad_tag), self.assertRaises(ValueError):
                    self.mod._validate_llama_tag(bad_tag)
            plus_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.LLAMACPP_REPO}/commits/v1.1.0%2B1"
            plus_opener = _FakeOpener({plus_url: json.dumps({"sha": COMMIT_A}).encode("utf-8")})
            self.assertEqual(self.mod.resolve_llama_commit("v1.1.0+1", opener=plus_opener), COMMIT_A)
            self.assertEqual(plus_opener.opened_urls, [plus_url])
            bad_sha_opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec(commit="not-a-sha")))
            with (
                mock.patch.object(self.mod, "probe_llama_env", return_value=self._full_tools_probe()),
                self.assertRaisesRegex(ValueError, "invalid commit SHA"),
            ):
                self.mod.llama_plan(ubuntu, self.mod.PlanOptions(tools_dir=Path(tmp)), opener=bad_sha_opener)


@dataclass(frozen=True)
class _PromptRunSpec:
    """Bundled inputs for offline ``main([... , '--apply'])`` prompt tests."""

    host: object
    answer: str | None
    probe: object
    devices_out: str
    helpers: tuple[str, ...] = ("llamacpp",)


class LlamaPromptAndCliTests(unittest.TestCase):
    """Verify V-HI-09 ``yes``/``vulkan`` confirmation prompt and preview output."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _run_apply(self, spec: _PromptRunSpec):
        """Run ``main([*spec.helpers, '--apply', ...])`` offline and return ``(rc, stdout, calls, receipt_data)``."""
        calls: list[tuple[tuple[str, ...], dict]] = []
        runner = _make_fake_build_runner(_FakeBuildConfig(devices_stdout=spec.devices_out), calls)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec()))
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(self.mod, "resolve_host", return_value=spec.host),
                mock.patch.object(self.mod, "detect", return_value=None),
                mock.patch.object(self.mod, "_github_opener", return_value=opener),
                mock.patch.object(self.mod, "probe_llama_env", return_value=spec.probe),
                mock.patch.object(self.mod.subprocess, "run", side_effect=runner),
                mock.patch.object(self.mod.sys.stdin, "isatty", return_value=spec.answer is not None),
                mock.patch("builtins.input", return_value=spec.answer or ""),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                rc = self.mod.main([*spec.helpers, "--tools-dir", str(tools), "--receipt", str(receipt), "--apply"])
            saved = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else None
        return rc, stdout.getvalue(), calls, saved

    def test_prompt_yes_applies_cuda_and_vulkan_swaps_to_vulkan_alternative(self):
        """Confirm typing ``yes`` applies CUDA toolkit plan while ``vulkan`` swaps to Vulkan alternative."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        probe = self.mod.LlamaProbe(
            cuda_driver=(12, 8), nvcc_path=None, compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git"
        )
        rc_yes, out_yes, calls_yes, saved_yes = self._run_apply(_PromptRunSpec(ubuntu, "yes", probe, "Available devices:\n  CUDA0: RTX\n"))
        self.assertEqual(rc_yes, 0)
        self.assertIn("Vulkan alternative:", out_yes)
        self.assertTrue(any("nvidia-cuda-toolkit" in cmd for cmd, _ in calls_yes))
        self.assertEqual(saved_yes["helpers"]["llamacpp"]["backend"], "cuda")

        rc_vk, _, calls_vk, saved_vk = self._run_apply(_PromptRunSpec(ubuntu, "vulkan", probe, "Available devices:\n  Vulkan0: RTX\n"))
        self.assertEqual(rc_vk, 0)
        self.assertFalse(any("nvidia-cuda-toolkit" in cmd for cmd, _ in calls_vk))
        self.assertTrue(any("libvulkan-dev" in cmd and "glslc" in cmd for cmd, _ in calls_vk))
        self.assertEqual(saved_vk["helpers"]["llamacpp"]["backend"], "vulkan")
        self.assertIn("-DGGML_VULKAN=ON", saved_vk["helpers"]["llamacpp"]["build_flags"])
        self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", saved_vk["helpers"]["llamacpp"]["build_flags"])

    def test_prompt_fedora_preview_shows_receipt_and_vulkan_succeeds(self):
        """Confirm Fedora missing ``nvcc`` shows receipt preview, fails on ``yes``, and succeeds on ``vulkan``."""
        fedora = self.mod.Host("Linux", "x86_64", "fedora", "dnf", True, "/usr/bin/dnf", "fedora")
        probe = self.mod.LlamaProbe(
            cuda_driver=(12, 8), nvcc_path=None, compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git"
        )
        rc_yes, out_yes, calls_yes, saved_yes = self._run_apply(_PromptRunSpec(fedora, "yes", probe, "Available devices:\n  CUDA0: RTX\n"))
        self.assertEqual(rc_yes, 1)
        self.assertIn("Save parse environment to ", out_yes)
        self.assertEqual(calls_yes, [])
        self.assertIsNone(saved_yes)

        rc_vk, _, calls_vk, saved_vk = self._run_apply(_PromptRunSpec(fedora, "vulkan", probe, "Available devices:\n  Vulkan0: RTX\n"))
        self.assertEqual(rc_vk, 0)
        self.assertTrue(any("vulkan-loader-devel" in cmd and "glslc" in cmd for cmd, _ in calls_vk))
        self.assertEqual(saved_vk["helpers"]["llamacpp"]["backend"], "vulkan")

    def test_prompt_multi_helper_vulkan_swap_preserves_apt_update_and_rejects_vulkan_when_nvcc_present(self):
        """Confirm ``vulkan`` swap keeps ``apt-get update`` for sibling helpers and rejects ``vulkan`` with nvcc."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        vk_ready = self.mod.LlamaProbe(
            cuda_driver=(12, 8), nvcc_path=None, vulkan_loader=True, vulkan_headers=True, glslc_path="/usr/bin/glslc",
            compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git",
        )
        _, _, calls_multi, _ = self._run_apply(
            _PromptRunSpec(ubuntu, "vulkan", vk_ready, "Available devices:\n  Vulkan0: RTX\n", helpers=("llamacpp", "ffmpeg"))
        )
        self.assertIn(("/usr/bin/apt-get", "update"), [cmd for cmd, _ in calls_multi])
        self.assertIn(("/usr/bin/apt-get", "install", "ffmpeg"), [cmd for cmd, _ in calls_multi])

        has_nvcc = self.mod.LlamaProbe(
            cuda_driver=(12, 8), nvcc_path="/usr/bin/nvcc", compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git"
        )
        rc_rej, out_rej, calls_rej, saved_rej = self._run_apply(
            _PromptRunSpec(ubuntu, "vulkan", has_nvcc, "Available devices:\n  CUDA0: RTX\n")
        )
        self.assertEqual(rc_rej, 1)
        self.assertIn("Installation canceled.", out_rej)
        self.assertEqual(calls_rej, [])
        self.assertIsNone(saved_rej)

    def test_prompt_invalid_input_and_non_tty_cancel_with_exit_one(self):
        """Confirm non-TTY or any input other than ``yes``/``vulkan`` cancels without side effects."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        probe = self.mod.LlamaProbe(
            cuda_driver=(12, 8), nvcc_path=None, compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git"
        )
        for answer in (None, "no", "maybe", ""):
            with self.subTest(answer=answer):
                rc, out, calls, saved = self._run_apply(_PromptRunSpec(ubuntu, answer, probe, "Available devices:\n  CUDA0: RTX\n"))
                self.assertEqual(rc, 1)
                self.assertIn("Installation canceled.", out)
                self.assertEqual(calls, [])
                self.assertIsNone(saved)


class LlamaBuildAndSmokeTests(unittest.TestCase):
    """Verify V-HI-10 ``llama_build`` clone/verify/cmake/smoke tests and receipt activation."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def _cuda_step(self, tools_dir: Path, nvcc_dir: str | None = "/opt/cuda/bin"):
        """Build a ``Step`` carrying a ``LlamaBuildPlan`` for CUDA."""
        plan = self.mod.LlamaBuildPlan(
            tag="v1.1.0",
            commit=COMMIT_A,
            backend="cuda",
            cmake_flags=("-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON"),
            targets=self.mod.LLAMACPP_TARGETS,
            tools_dir=tools_dir,
            nvcc_dir=nvcc_dir,
        )
        return self.mod.Step("llamacpp", "Build v1.1.0 from source (cuda)", source="build", build=plan)

    def test_llama_build_clones_verifies_builds_targets_and_writes_receipt(self):
        """Confirm hardened ``--no-checkout`` clone, rev-parse before checkout, CMake flags, smoke, and receipt."""
        calls: list[tuple[tuple[str, ...], dict]] = []
        runner = _make_fake_build_runner(_FakeBuildConfig(), calls)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            with (
                mock.patch.object(self.mod.subprocess, "run", side_effect=runner),
                mock.patch.object(self.mod, "_probe_nvcc", return_value="/opt/cuda/bin/nvcc"),
                mock.patch.object(self.mod.os, "cpu_count", return_value=8),
            ):
                final_cli = self.mod.llama_build(self._cuda_step(tools), receipt)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertTrue(final_cli.is_file())
            self.assertFalse((final_cli.parent.parent / "src").exists())
            self.assertFalse((final_cli.parent.parent / "build").exists())
            self.assertTrue((final_cli.parent / "libllama.so").is_symlink())
        clone_cmd, clone_kw = calls[0]
        rev_cmd, rev_kw = calls[1]
        co_cmd, co_kw = calls[2]
        self.assertIn(f"core.hooksPath={os.devnull}", clone_cmd)
        self.assertIn("submodule.recurse=false", clone_cmd)
        self.assertIn("protocol.file.allow=never", clone_cmd)
        self.assertIn("--no-checkout", clone_cmd)
        self.assertEqual(clone_kw["env"]["GIT_TERMINAL_PROMPT"], "0")
        self.assertNotIn("timeout", clone_kw)
        self.assertIn("rev-parse", rev_cmd)
        self.assertEqual(rev_kw["env"]["GIT_TERMINAL_PROMPT"], "0")
        self.assertEqual(co_cmd[-3:], ("checkout", "--force", "HEAD"))
        self.assertIn(f"core.hooksPath={os.devnull}", co_cmd)
        self.assertEqual(co_kw["env"]["GIT_TERMINAL_PROMPT"], "0")
        cfg_cmd, cfg_kw = calls[3]
        self.assertEqual(cfg_cmd[0], "cmake")
        self.assertIn("-DGGML_CUDA=ON", cfg_cmd)
        self.assertIn("/opt/cuda/bin", cfg_kw["env"]["PATH"].split(os.pathsep))
        bld_cmd, bld_kw = calls[4]
        self.assertEqual(bld_cmd[bld_cmd.index("--target") + 1:bld_cmd.index("-j")], ("llama-cli", "llama-server", "llama-mtmd-cli"))
        self.assertEqual(bld_cmd[bld_cmd.index("-j") + 1], "8")
        self.assertNotIn("timeout", bld_kw)
        self.assertEqual(saved["helpers"]["llamacpp"]["commit"], COMMIT_A)
        self.assertEqual(saved["helpers"]["llamacpp"]["build_flags"], ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON"])

    def test_llama_build_aborts_on_commit_mismatch_preserving_prior_receipt(self):
        """Confirm ``git rev-parse HEAD`` mismatch aborts before checkout and CMake, preserving receipt."""
        calls: list[tuple[tuple[str, ...], dict]] = []
        runner = _make_fake_build_runner(_FakeBuildConfig(head_commit=COMMIT_B), calls)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools, receipt = root / "tools", root / "helpers.json"
            old_cli = tools / "llamacpp" / "v1.0.0" / "bin" / "llama-cli"
            old_cli.parent.mkdir(parents=True)
            old_cli.write_text("#!/bin/sh\n", encoding="utf-8")
            self.mod.activate(self.mod.ReceiptTarget(receipt, tools), "llamacpp", {"path": str(old_cli), "source": "build", "version": "v1.0.0"})
            before = receipt.read_bytes()
            with (
                mock.patch.object(self.mod.subprocess, "run", side_effect=runner),
                self.assertRaisesRegex(ValueError, "commit mismatch"),
            ):
                self.mod.llama_build(self._cuda_step(tools), receipt)
            self.assertEqual(receipt.read_bytes(), before)
            self.assertEqual([p.name for p in (tools / "llamacpp").iterdir()], ["v1.0.0"])
            self.assertFalse(any("checkout" in cmd for cmd, _ in calls))
            self.assertFalse(any(cmd[0] == "cmake" for cmd, _ in calls))

    def test_llama_build_smoke_strict_devices_metal_mtl0_and_stderr_fail_closed(self):
        """Confirm ``MTL0:`` passes for Metal while stderr error lines, non-zero rc, and zero devices fail closed."""
        with tempfile.TemporaryDirectory() as tmp:
            cli = Path(tmp) / "llama-cli"
            cli.write_text("#!/bin/sh\n", encoding="utf-8")
            mtl_cfg = _FakeBuildConfig(devices_stdout="Available devices:\n  MTL0: Apple M3 Max (98304 MiB)\n")
            with mock.patch.object(self.mod.subprocess, "run", side_effect=_make_fake_build_runner(mtl_cfg, [])):
                self.mod._smoke_test_llama(cli, "metal")
            bad_cases = (
                ("stderr-noise", _FakeBuildConfig(devices_stdout="", devices_stderr="CUDA: failed to initialize driver\n")),
                ("zero-cuda", _FakeBuildConfig(devices_stdout="ggml_cuda_init: found 0 CUDA devices\nAvailable devices:\n  CPU: x86\n")),
                ("bad-devices-rc", _FakeBuildConfig(devices_rc=1)),
                ("bad-version", _FakeBuildConfig(version_rc=1)),
            )
            for label, cfg in bad_cases:
                with self.subTest(case=label), mock.patch.object(
                    self.mod.subprocess, "run", side_effect=_make_fake_build_runner(cfg, [])
                ):
                    with self.assertRaises(ValueError) as ctx:
                        self.mod._smoke_test_llama(cli, "cuda")
                    self.assertIn("--llama-backend vulkan", str(ctx.exception))
                    self.assertIn("--llama-source prebuilt", str(ctx.exception))

    def test_staged_entry_and_extra_merge_symlink_safety_and_subprocess_timeout_isolation(self):
        """Confirm safe extra-merge skip of existing soname symlinks, unsafe symlink rejection, and timeout isolation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_extra, dst_dir = root / "extra", root / "dst"
            src_extra.mkdir()
            dst_dir.mkdir()
            (dst_dir / "libcudart.so.12").write_bytes(b"ELF")
            (dst_dir / "libcudart.so").symlink_to("libcudart.so.12")
            (src_extra / "libcudart.so").symlink_to("libcudart.so.12")
            (src_extra / "extra.so").write_bytes(b"NEW")
            self.mod._merge_extra_staging_tree(src_extra, dst_dir)
            self.assertTrue((dst_dir / "extra.so").is_file())
            self.assertTrue((dst_dir / "libcudart.so").is_symlink())
            for idx, bad_target in enumerate(("C:evil.dll", "../escape.so", ".", "loop.so")):
                bad_link = root / f"bad_{idx}"
                bad_link.symlink_to(bad_target)
                with self.assertRaises(ValueError):
                    self.mod._copy_staged_bin_entry(bad_link, dst_dir / "loop.so", dst_dir)
            link_bin = root / "build_bad" / "bin"
            link_bin.parent.mkdir()
            link_bin.symlink_to(dst_dir)
            with self.assertRaises(ValueError):
                self.mod._collect_llama_build_outputs(root / "build_bad", root / "out_bin", ("llama-cli",))
            ctx = self.mod._ApplyContext(
                self.mod.Host("Linux", "x86_64", "debian", "apt-get", True), ("llamacpp",), (self._cuda_step(root / "tools"),),
                (), root / "r.json", root / "tess", (), (), {}, False,
            )
            with (
                mock.patch.object(self.mod, "llama_build", side_effect=subprocess.TimeoutExpired("git", 15)),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertTrue(self.mod._apply_llama_steps(ctx))


class LlamaPrebuiltTests(unittest.TestCase):
    """Verify V-HI-09/V-HI-10 prebuilt resolution via ``nightly-tag.txt``, CUDA matching, and ``cudart`` apply."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_windows_prebuilt_cuda_version_selection_and_cudart_apply(self):
        """Confirm Windows CUDA prebuilt picks highest driver-compatible CUDA build + ``cudart`` and activates."""
        win = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        main_zip = _zip_bytes([("llama-cli.exe", b"MZ-cli", 0o755)])
        cudart_zip = _zip_bytes([("cudart64_12.dll", b"MZ-dll", 0o644)])
        other_zip = _zip_bytes([("llama-cli.exe", b"MZ-other", 0o755)])
        base_dl = f"https://github.com/{self.mod.LLAMACPP_REPO}/releases/download/b12774"
        routes = _stable_routes(self.mod, _StableRoutesSpec())
        b_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.LLAMACPP_REPO}/releases/tags/b12774"
        routes[b_url] = _release_bytes(
            "b12774",
            [
                _asset_entry("llama-b12774-bin-win-cuda-12.4-x64.zip", f"{base_dl}/124.zip", other_zip),
                _asset_entry("llama-b12774-bin-win-cuda-12.8-x64.zip", f"{base_dl}/128.zip", main_zip),
                _asset_entry("llama-b12774-bin-win-cuda-13.5-x64.zip", f"{base_dl}/135.zip", other_zip),
                _asset_entry("cudart-llama-bin-win-cuda-12.8-x64.zip", f"{base_dl}/cudart128.zip", cudart_zip),
            ],
            prerelease=True,
        )
        routes[f"{base_dl}/128.zip"] = main_zip
        routes[f"{base_dl}/cudart128.zip"] = cudart_zip
        opener = _FakeOpener(routes)
        calls: list[tuple[tuple[str, ...], dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            tools, receipt = Path(tmp) / "tools", Path(tmp) / "helpers.json"
            with mock.patch.object(self.mod, "probe_llama_env", return_value=self.mod.LlamaProbe(cuda_driver=(12, 8))):
                step = self.mod.llama_plan(win, self.mod.PlanOptions(tools_dir=tools), opener=opener)
            self.assertEqual(step.source, "github")
            self.assertEqual([a.name for a in step.build.assets], ["llama-b12774-bin-win-cuda-12.8-x64.zip", "cudart-llama-bin-win-cuda-12.8-x64.zip"])
            with mock.patch.object(self.mod.subprocess, "run", side_effect=_make_fake_build_runner(_FakeBuildConfig(), calls)):
                cli = self.mod.llama_build(step, receipt, opener=opener)
            self.assertTrue((cli.parent / "cudart64_12.dll").is_file())
            saved = json.loads(receipt.read_text(encoding="utf-8"))["helpers"]["llamacpp"]
            self.assertEqual((saved["source"], saved["version"], saved["build"], saved["backend"]), ("github", "v1.1.0", "b12774", "cuda"))
            self.assertEqual([a["name"] for a in saved["assets"]], ["llama-b12774-bin-win-cuda-12.8-x64.zip", "cudart-llama-bin-win-cuda-12.8-x64.zip"])

    def test_prebuilt_fails_closed_on_missing_pointer_digest_cudart_or_driver(self):
        """Confirm missing ``nightly-tag.txt``, missing digest, bad tag, missing cudart/driver fail closed."""
        win = self.mod.Host("Windows", "AMD64", None, "winget", False, "winget")
        with tempfile.TemporaryDirectory() as tmp:
            tools = Path(tmp) / "tools"
            cases = [
                (_StableRoutesSpec(nightly_tag=None), self.mod.LlamaProbe(), "nightly-tag.txt"),
                (_StableRoutesSpec(include_pointer_digest=False), self.mod.LlamaProbe(), "nightly-tag.txt"),
                (_StableRoutesSpec(nightly_tag="bad-tag"), self.mod.LlamaProbe(), "malformed"),
            ]
            for spec, probe, err_re in cases:
                with (
                    mock.patch.object(self.mod, "probe_llama_env", return_value=probe),
                    self.assertRaisesRegex(ValueError, err_re),
                ):
                    self.mod.llama_plan(win, self.mod.PlanOptions(tools_dir=tools), opener=_FakeOpener(_stable_routes(self.mod, spec)))

            routes = _stable_routes(self.mod, _StableRoutesSpec())
            b_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.LLAMACPP_REPO}/releases/tags/b12774"
            routes[b_url] = _release_bytes(
                "b12774",
                [_asset_entry("llama-b12774-bin-win-cuda-12.8-x64.zip", "https://x/a.zip", b"abc")],
                prerelease=True,
            )
            with (
                mock.patch.object(self.mod, "probe_llama_env", return_value=self.mod.LlamaProbe(cuda_driver=(12, 8))),
                self.assertRaisesRegex(ValueError, "cudart"),
            ):
                self.mod.llama_plan(win, self.mod.PlanOptions(tools_dir=tools), opener=_FakeOpener(routes))
            with (
                mock.patch.object(self.mod, "probe_llama_env", return_value=self.mod.LlamaProbe()),
                self.assertRaisesRegex(ValueError, "NVIDIA driver CUDA version"),
            ):
                self.mod.llama_plan(
                    win, self.mod.PlanOptions(tools_dir=tools, llama_backend="cuda", llama_backend_explicit=True), opener=_FakeOpener(routes)
                )

    def test_linux_prebuilt_override_ubuntu_cuda_with_cudart_symlinks(self):
        """Confirm ``--llama-source prebuilt`` on Linux matches Ubuntu CUDA + ``cudart`` with soname symlinks."""
        linux = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        main_tgz = _tar_gz_bytes([("file", "build/bin/llama-cli", b"#!/bin/sh\n")])
        cudart_tgz = _tar_gz_bytes([("file", "libcudart.so.12", b"ELF"), ("symlink", "libcudart.so", "libcudart.so.12")])
        dl_base = f"https://github.com/{self.mod.LLAMACPP_REPO}/releases/download/b12774"
        routes = _stable_routes(self.mod, _StableRoutesSpec())
        b_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.LLAMACPP_REPO}/releases/tags/b12774"
        routes[b_url] = _release_bytes(
            "b12774",
            [
                _asset_entry("llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz", f"{dl_base}/m.tar.gz", main_tgz),
                _asset_entry("cudart-llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz", f"{dl_base}/c.tar.gz", cudart_tgz),
            ],
            prerelease=True,
        )
        routes[f"{dl_base}/m.tar.gz"] = main_tgz
        routes[f"{dl_base}/c.tar.gz"] = cudart_tgz
        opener = _FakeOpener(routes)
        with tempfile.TemporaryDirectory() as tmp:
            tools, receipt = Path(tmp) / "tools", Path(tmp) / "helpers.json"
            opts = self.mod.PlanOptions(tools_dir=tools, llama_source="prebuilt")
            with mock.patch.object(self.mod, "probe_llama_env", return_value=self.mod.LlamaProbe(cuda_driver=(12, 8))):
                step = self.mod.llama_plan(linux, opts, opener=opener)
            with mock.patch.object(self.mod.subprocess, "run", side_effect=_make_fake_build_runner(_FakeBuildConfig(), [])):
                cli = self.mod.llama_build(step, receipt, opener=opener)
            self.assertTrue((cli.parent / "libcudart.so.12").is_file())
            self.assertTrue((cli.parent / "libcudart.so").is_symlink())

    def test_llama_prebuilt_uses_2gib_ceiling_above_default_512mib_limit(self):
        """Confirm ``llama.cpp`` prebuilt download & extraction use ``LLAMACPP_ASSET_MAX_BYTES`` (2 GiB)."""
        self.assertEqual(self.mod.MAX_PACK_BYTES, 64 * 1024 * 1024)
        self.assertEqual(self.mod.DEFAULT_ASSET_MAX_BYTES, 512 * 1024 * 1024)
        self.assertEqual(self.mod.LLAMACPP_ASSET_MAX_BYTES, 2 * 1024 * 1024 * 1024)
        big_payload = b"X" * 256
        main_zip = _zip_bytes([("llama-cli", big_payload, 0o755)])
        asset_url = f"https://github.com/{self.mod.LLAMACPP_REPO}/releases/download/b12774/llama-b12774-bin-ubuntu-x64.zip"
        asset = self.mod.ReleaseAsset("llama-b12774-bin-ubuntu-x64.zip", asset_url, _sha(main_zip), size=600 * 1024 * 1024)
        opener = _FakeOpener({asset_url: main_zip})
        with tempfile.TemporaryDirectory() as tmp:
            tools, receipt = Path(tmp) / "tools", Path(tmp) / "helpers.json"
            plan = self.mod.LlamaPrebuiltPlan("v1.1.0", COMMIT_A, "b12774", "cpu", (asset,), tools)
            step = self.mod.Step("llamacpp", "Install prebuilt", source="github", build=plan)
            with (
                mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 64),
                mock.patch.object(self.mod.subprocess, "run", side_effect=_make_fake_build_runner(_FakeBuildConfig(), [])),
            ):
                cli = self.mod.llama_build(step, receipt, opener=opener)
            self.assertEqual(cli.read_bytes(), big_payload)
            with mock.patch.object(self.mod, "DEFAULT_ASSET_MAX_BYTES", 64), self.assertRaisesRegex(ValueError, "invalid download size"):
                self.mod.verified_download_file(Path(tmp) / "regular.zip", asset, self.mod.DownloadOptions(limit=64, opener=opener))


class LlamaUpdateAndReuseTests(unittest.TestCase):
    """Verify V-HI-10 ``--update`` tag-gating, backend preservation, source switching, and host reuse."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_install_helpers()

    def test_update_rebuilds_only_on_new_tag_preserves_backend_and_allows_override(self):
        """Confirm ``--update`` skips same tag, preserves backend, and honors backend or source overrides."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        cuda_probe = self.mod.LlamaProbe(
            cuda_driver=(12, 8), nvcc_path="/usr/local/cuda/bin/nvcc",
            vulkan_loader=True, vulkan_headers=True, glslc_path="/usr/bin/glslc",
            compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tools = Path(tmp) / "tools"
            receipt = {
                "schema": 2,
                "helpers": {
                    "llamacpp": {
                        "path": str(tools / "llamacpp" / "v1.1.0" / "bin" / "llama-cli"),
                        "source": "build",
                        "version": "v1.1.0",
                        "backend": "vulkan",
                    }
                },
            }
            routes = _stable_routes(self.mod, _StableRoutesSpec(tag="v1.1.0"))
            b_url = f"{self.mod.GITHUB_API_BASE}/repos/{self.mod.LLAMACPP_REPO}/releases/tags/b12774"
            routes[b_url] = _release_bytes(
                "b12774",
                [_asset_entry("llama-b12774-bin-ubuntu-vulkan-x64.tar.gz", "https://example.com/vk.tar.gz", b"tgz")],
                prerelease=True,
            )
            same_opener = _FakeOpener(routes)
            new_opener = _FakeOpener(_stable_routes(self.mod, _StableRoutesSpec(tag="v1.2.0", commit=COMMIT_B)))
            with mock.patch.object(self.mod, "probe_llama_env", return_value=cuda_probe):
                up_to_date = self.mod.llama_plan(ubuntu, self.mod.PlanOptions(update=True, tools_dir=tools, receipt=receipt), opener=same_opener)
                preserved = self.mod.llama_plan(ubuntu, self.mod.PlanOptions(update=True, tools_dir=tools, receipt=receipt), opener=new_opener)
                overridden = self.mod.llama_plan(
                    ubuntu, self.mod.PlanOptions(update=True, tools_dir=tools, receipt=receipt, llama_backend="cuda", llama_backend_explicit=True),
                    opener=same_opener,
                )
                switched = self.mod.llama_plan(
                    ubuntu, self.mod.PlanOptions(update=True, tools_dir=tools, receipt=receipt, llama_source="prebuilt"),
                    opener=same_opener,
                )
        self.assertEqual(up_to_date.action, "Up to date (v1.1.0)")
        self.assertEqual(preserved.action, "Update v1.1.0 -> v1.2.0 (build vulkan)")
        self.assertEqual(overridden.build.backend, "cuda")
        self.assertEqual(switched.source, "github")
        self.assertIsInstance(switched.build, self.mod.LlamaPrebuiltPlan)

    def test_owned_entry_not_reused_when_explicit_llama_backend_differs(self):
        """Confirm requesting ``--llama-backend vulkan`` against an owned ``cpu`` build plans a Vulkan build."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        helper = self.mod.CATALOG["llamacpp"]
        with tempfile.TemporaryDirectory() as tmp:
            tools = Path(tmp) / "tools"
            cli = tools / "llamacpp" / "v1.1.0" / "bin" / "llama-cli"
            cli.parent.mkdir(parents=True)
            cli.write_text("#!/bin/sh\n", encoding="utf-8")
            receipt = {"schema": 2, "helpers": {"llamacpp": {"path": str(cli), "source": "build", "version": "v1.1.0", "backend": "cpu"}}}
            probe = self.mod.LlamaProbe(
                vulkan_loader=True, vulkan_headers=True, glslc_path="/usr/bin/glslc",
                compiler_path="/usr/bin/c++", cmake_path="/usr/bin/cmake", git_path="/usr/bin/git",
            )
            with (
                mock.patch.object(self.mod, "detect", return_value=None),
                mock.patch.object(self.mod, "_probe_version", return_value=(True, "12774")),
                mock.patch.object(self.mod, "probe_llama_env", return_value=probe),
            ):
                reused = self.mod.plan_helper(ubuntu, helper, self.mod.PlanOptions(tools_dir=tools, receipt=receipt, opener=_FakeOpener({})))
                rebuilt = self.mod.plan_helper(
                    ubuntu, helper,
                    self.mod.PlanOptions(tools_dir=tools, receipt=receipt, llama_backend="vulkan", llama_backend_explicit=True, opener=_FakeOpener(_stable_routes(self.mod, _StableRoutesSpec()))),
                )
        self.assertTrue(reused.action.startswith("Available at "))
        self.assertEqual(rebuilt.source, "build")
        self.assertEqual(rebuilt.build.backend, "vulkan")

    def test_existing_host_llama_cli_stays_detected_and_untouched_on_update(self):
        """Confirm an existing host ``llama-cli`` stays ``detected`` and is skipped by ``--update``."""
        ubuntu = self.mod.Host("Linux", "x86_64", "debian", "apt-get", True, "/usr/bin/apt-get", "ubuntu")
        helper = self.mod.CATALOG["llamacpp"]
        receipt = {"schema": 2, "helpers": {"llamacpp": {"path": "/usr/local/bin/llama-cli", "source": "detected"}}}
        with mock.patch.object(self.mod, "detect", return_value=self.mod.Detected("/usr/local/bin/llama-cli", "12774")):
            install_step = self.mod.plan_helper(ubuntu, helper, self.mod.PlanOptions(opener=_FakeOpener({})))
            update_step = self.mod.plan_helper(ubuntu, helper, self.mod.PlanOptions(update=True, receipt=receipt, opener=_FakeOpener({})))
        self.assertEqual(install_step.source, "detected")
        self.assertEqual(install_step.action, "Available at /usr/local/bin/llama-cli")
        self.assertEqual(update_step.source, "detected")
        self.assertEqual(update_step.action, "Externally managed — skipped")


if __name__ == "__main__":
    unittest.main()
