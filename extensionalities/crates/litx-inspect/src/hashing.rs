//! Module: glassbox-inspect streamed source identity.
//! File: hashing.rs.
//! Responsibility: Hash no-follow regular files through bounded reads, emit sampled fingerprints above the full-hash threshold, and qualify source consistency.

use crate::reports::{
    Completeness, ConsistencyStatus, Diagnostic, DiagnosticSeverity, DiagnosticStage, DigestReport,
    FactSource, NativeUnit, QualifiedCount, SampledFingerprint, SnapshotGuarantee, SourceIdentity,
};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

/// Reusable hash buffer size; source retention never grows with file length.
pub const HASH_BUFFER_SIZE: usize = 64 * 1024;
/// Maximum byte length that receives a full SHA-256 under [`HashPolicy::SampledAboveThreshold`].
///
/// Calibrated to 128 MiB (`134_217_728` bytes) by the `V-IO-01` release benchmark gate
/// after 256 MiB streamed SHA-256 measured 481.229 ms median (> 200 ms budget).
pub const DEFAULT_FULL_HASH_MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Versioned scheme identifier for domain-separated sampled file fingerprints.
pub const SAMPLED_FINGERPRINT_SCHEME: &str = "glassbox-sampled-sha256/v1";
/// Byte length of each head, middle, and tail window hashed by [`SAMPLED_FINGERPRINT_SCHEME`].
pub const SAMPLED_WINDOW_BYTES: u64 = 1024 * 1024;

/// Controls whether files larger than [`DEFAULT_FULL_HASH_MAX_BYTES`] emit a sampled
/// fingerprint or stream a full-file SHA-256 digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HashPolicy {
    /// Stream full SHA-256 up to the threshold and emit a sampled fingerprint above it.
    #[default]
    SampledAboveThreshold,
    /// Stream a full-file SHA-256 digest regardless of byte length.
    Full,
}
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
const O_CLOEXEC: i32 = 0x80000;
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
const O_RDONLY: i32 = 0;
#[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
const O_DIRECTORY: i32 = 0x4000;
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
const O_DIRECTORY: i32 = 0x10000;
#[cfg(target_os = "macos")]
const O_DIRECTORY: i32 = 0x0010_0000;
#[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
const O_NOFOLLOW: i32 = 0x8000;
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
const O_NONBLOCK: i32 = 0x800;
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
const O_PATH: i32 = 0x0020_0000;
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
const META_ONLY_NOFOLLOW_FLAGS: i32 = O_PATH | O_NOFOLLOW | O_CLOEXEC;
#[cfg(target_os = "macos")]
const AT_SYMLINK_NOFOLLOW: i32 = 0x0020;
#[cfg(target_os = "macos")]
const S_IFMT: u16 = 0xf000;
#[cfg(target_os = "macos")]
const S_IFREG: u16 = 0x8000;
#[cfg(target_os = "macos")]
const S_IFLNK: u16 = 0xa000;
#[cfg(target_os = "macos")]
const SF_DATALESS: u32 = 0x4000_0000;
#[cfg(target_os = "macos")]
const IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES: i32 = 3;
#[cfg(target_os = "macos")]
const IOPOL_SCOPE_THREAD: i32 = 1;
#[cfg(target_os = "macos")]
const IOPOL_MATERIALIZE_DATALESS_FILES_OFF: i32 = 1;

/// Darwin 64-bit `struct timespec` matching `<sys/_types/_timespec.h>`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct DarwinTimespec {
    tv_sec: i64,
    tv_nsec: i64,
}

/// Darwin 64-bit inode `struct stat` matching `<sys/stat.h>` (`_DARWIN_FEATURE_64_BIT_INODE`)
/// on both `aarch64-apple-darwin` (`fstatat`) and `x86_64-apple-darwin` (`fstatat$INODE64`).
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)] // Full C ABI layout required for kernel `fstatat` writeback.
struct DarwinStat64 {
    st_dev: i32,
    st_mode: u16,
    st_nlink: u16,
    st_ino: u64,
    st_uid: u32,
    st_gid: u32,
    st_rdev: i32,
    st_atimespec: DarwinTimespec,
    st_mtimespec: DarwinTimespec,
    st_ctimespec: DarwinTimespec,
    st_birthtimespec: DarwinTimespec,
    st_size: i64,
    st_blocks: i64,
    st_blksize: i32,
    st_flags: u32,
    st_gen: u32,
    st_lspare: i32,
    st_qspare: [i64; 2],
}

#[cfg(target_os = "macos")]
const _: () = {
    assert!(std::mem::size_of::<DarwinStat64>() == 144);
    assert!(std::mem::align_of::<DarwinStat64>() == 8);
    assert!(std::mem::offset_of!(DarwinStat64, st_dev) == 0);
    assert!(std::mem::offset_of!(DarwinStat64, st_mode) == 4);
    assert!(std::mem::offset_of!(DarwinStat64, st_ino) == 8);
    assert!(std::mem::offset_of!(DarwinStat64, st_mtimespec) == 48);
    assert!(std::mem::offset_of!(DarwinStat64, st_ctimespec) == 64);
    assert!(std::mem::offset_of!(DarwinStat64, st_size) == 96);
    assert!(std::mem::offset_of!(DarwinStat64, st_flags) == 116);
};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn getiopolicy_np(iotype: i32, scope: i32) -> i32;
    fn setiopolicy_np(iotype: i32, scope: i32, policy: i32) -> i32;
    #[cfg_attr(target_arch = "x86_64", link_name = "fstatat$INODE64")]
    fn fstatat(
        dirfd: i32,
        pathname: *const std::ffi::c_char,
        buf: *mut DarwinStat64,
        flags: i32,
    ) -> i32;
}

/// Thread-scoped RAII guard disabling macOS dataless cloud-file materialization
/// per Apple TN3150 (`IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES = OFF`).
///
/// On macOS, [`Self::enter`] saves the calling thread's prior I/O policy via
/// `getiopolicy_np`, enables `IOPOL_MATERIALIZE_DATALESS_FILES_OFF` via
/// `setiopolicy_np` (failing closed on syscall error), and restores the saved
/// policy on drop. On non-macOS hosts, [`Self::enter`] is a zero-cost no-op.
#[derive(Debug)]
pub struct NoMaterializeGuard {
    #[cfg(target_os = "macos")]
    prev_policy: i32,
    _not_send: std::marker::PhantomData<*mut ()>,
}

impl NoMaterializeGuard {
    /// Activates thread-scoped dataless no-materialization policy on macOS (no-op elsewhere).
    ///
    /// Accepts no parameters. Returns `Ok(NoMaterializeGuard)` on success, or an
    /// `std::io::Error` if macOS `getiopolicy_np`/`setiopolicy_np` fails so callers fail closed.
    pub fn enter() -> std::io::Result<Self> {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `getiopolicy_np` and `setiopolicy_np` operate solely on the calling
            // thread's VFS materialization policy with constant integer flags from `<sys/resource.h>`.
            let prev_policy = unsafe {
                getiopolicy_np(
                    IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES,
                    IOPOL_SCOPE_THREAD,
                )
            };
            if prev_policy < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let rc = unsafe {
                setiopolicy_np(
                    IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES,
                    IOPOL_SCOPE_THREAD,
                    IOPOL_MATERIALIZE_DATALESS_FILES_OFF,
                )
            };
            if rc != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self {
                prev_policy,
                _not_send: std::marker::PhantomData,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(Self {
                _not_send: std::marker::PhantomData,
            })
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for NoMaterializeGuard {
    /// Restores the calling thread's prior macOS dataless-file materialization policy.
    ///
    /// Accepts `&mut self`. Best-effort restoration on drop; cannot panic.
    fn drop(&mut self) {
        // SAFETY: Restores the valid `prev_policy` captured by `getiopolicy_np` on this thread.
        let _ = unsafe {
            setiopolicy_np(
                IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES,
                IOPOL_SCOPE_THREAD,
                self.prev_policy,
            )
        };
    }
}

/// Reports whether an already-opened file descriptor refers to a macOS dataless cloud
/// placeholder (`SF_DATALESS`, `0x4000_0000`).
///
/// Accepts a live [`std::fs::File`] handle. On macOS, inspects `file.metadata()?.st_flags()`
/// without performing any read; on non-macOS hosts, always returns `Ok(false)`. Returns an
/// `std::io::Error` if descriptor metadata cannot be queried on macOS.
pub fn is_dataless_descriptor(file: &std::fs::File) -> std::io::Result<bool> {
    #[cfg(target_os = "macos")]
    {
        use std::os::macos::fs::MetadataExt;
        Ok((file.metadata()?.st_flags() & SF_DATALESS) != 0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
        Ok(false)
    }
}
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
const ELOOP_ERRNO: i32 = 40;
#[cfg(target_os = "macos")]
const ELOOP_ERRNO: i32 = 62;

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
const O_NONBLOCK: i32 = 0x0004;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
const O_NOFOLLOW: i32 = 0x0100;

#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
unsafe extern "C" {
    fn openat(dirfd: i32, pathname: *const std::ffi::c_char, flags: i32, ...) -> i32;
    fn readlinkat(
        dirfd: i32,
        pathname: *const std::ffi::c_char,
        buf: *mut std::ffi::c_char,
        bufsiz: usize,
    ) -> isize;
}
#[cfg(any(target_os = "macos", target_os = "ios"))]
const O_CLOEXEC: i32 = 0x0100_0000;
#[cfg(target_os = "freebsd")]
const O_CLOEXEC: i32 = 0x0010_0000;
#[cfg(target_os = "dragonfly")]
const O_CLOEXEC: i32 = 0x0002_0000;
#[cfg(target_os = "openbsd")]
const O_CLOEXEC: i32 = 0x0001_0000;
#[cfg(target_os = "netbsd")]
const O_CLOEXEC: i32 = 0x0040_0000;

/// Result of one opened-handle hashing pass.
pub struct HashOutcome {
    /// Filesystem identity observed before and after streaming.
    pub identity: SourceIdentity,
    /// Digest facts; no digest is trusted after detected source mutation.
    pub digest: DigestReport,
    /// Input and hashing diagnostics for the metadata report.
    pub diagnostics: Vec<Diagnostic>,
    /// Whether format detection and metadata readers may proceed.
    pub input_valid: bool,
    /// Initial opened-handle identity snapshot for downstream read-binding verification.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) observation: Option<IdentityObservation>,
    /// Rewound read-only file handle pinned to the hashed inode for single-handle reuse.
    ///
    /// Always retained when an open handle was acquired — even if rewinding fails — so
    /// downstream callers can run final post-read identity verification without reopening
    /// by pathname.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) pinned_file: Option<std::fs::File>,
    /// Optional verified Hugging Face snapshot leaf symlink binding `(snapshot_path, raw_link_target)`.
    #[allow(dead_code)]
    // Retained for diagnostic/audit introspection alongside IdentityObservation.
    pub(crate) snapshot_link_binding: Option<(PathBuf, PathBuf)>,
    /// `true` when rewinding the pinned file handle to byte offset `0` failed after hashing.
    pub rewind_failed: bool,
}

/// Verified binding between a Hugging Face `snapshots/<rev>/<model>` leaf symlink and its repo-local blob.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfSnapshotLinkBinding {
    pub(crate) snapshot_path: PathBuf,
    pub(crate) raw_link_target: PathBuf,
    pub(crate) resolved_blob_path: PathBuf,
}

impl HfSnapshotLinkBinding {
    /// Returns the logical snapshot path (`.../models--<org>--<repo>/snapshots/<rev>/<model>`).
    ///
    /// Accepts `&self`. Returns `&Path`. Performs no I/O and cannot fail.
    pub fn snapshot_path(&self) -> &Path {
        &self.snapshot_path
    }

    /// Returns the exact original raw symlink target recorded at admission (`../../blobs/<blob>`).
    ///
    /// Accepts `&self`. Returns `&Path`. Performs no I/O and cannot fail.
    pub fn raw_link_target(&self) -> &Path {
        &self.raw_link_target
    }

    /// Returns the resolved repo-local blob path (`.../models--<org>--<repo>/blobs/<blob>`).
    ///
    /// Accepts `&self`. Returns `&Path`. Performs no I/O and cannot fail.
    pub fn resolved_blob_path(&self) -> &Path {
        &self.resolved_blob_path
    }
}

/// Already-admitted read-only inspection source carrying its pinned file descriptor,
/// captured admission metadata, and any original Hugging Face snapshot link binding.
#[derive(Debug)]
pub struct PinnedInspectSource {
    /// Logical source path recorded on `identity.path`.
    pub path: PathBuf,
    pub(crate) file: std::fs::File,
    pub(crate) file_len: u64,
    pub(crate) initial_identity: Option<FileStatIdentity>,
    pub(crate) snapshot_link_binding: Option<HfSnapshotLinkBinding>,
}

impl PinnedInspectSource {
    /// Wraps an already-admitted ordinary regular [`std::fs::File`] handle as a [`PinnedInspectSource`].
    ///
    /// Accepts the logical `path` and an already-opened read-only regular `file`. Captures
    /// `file_len` and stat-level identity directly from `file.metadata()` without reopening
    /// `path`. Returns `Err(InvalidInput)` if `file` is not a regular file, or any metadata I/O error.
    pub fn from_admitted_file(path: PathBuf, file: std::fs::File) -> std::io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "admitted source handle is not a regular file",
            ));
        }
        let file_len = metadata.len();
        let initial_identity = Some(file_stat_identity(&metadata));
        Ok(Self {
            path,
            file,
            file_len,
            initial_identity,
            snapshot_link_binding: None,
        })
    }

    /// Returns the logical source path recorded for this admitted source.
    ///
    /// Accepts `&self`. Returns `&Path`. Performs no I/O and cannot fail.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the regular-file byte length captured at admission.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Returns a shared reference to the pinned read-only file descriptor.
    ///
    /// Accepts `&self`. Returns `&std::fs::File`. Performs no I/O and cannot fail.
    pub fn file(&self) -> &std::fs::File {
        &self.file
    }

    /// Returns the captured regular-file length and `(dev, ino)` identity on Unix hosts.
    ///
    /// Accepts `&self`. Returns `Some(CompanionFileStat)` on Unix when admission metadata
    /// was captured, or `None` on non-Unix hosts. Performs no I/O and cannot fail.
    pub fn file_stat(&self) -> Option<CompanionFileStat> {
        #[cfg(unix)]
        {
            self.initial_identity.as_ref().map(|id| CompanionFileStat {
                len: id.base.length,
                dev: id.base.device,
                ino: id.base.inode,
            })
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// Returns the optional original Hugging Face snapshot symlink binding captured at admission.
    ///
    /// Accepts `&self`. Returns `Option<&HfSnapshotLinkBinding>`. Performs no I/O and cannot fail.
    pub fn snapshot_link_binding(&self) -> Option<&HfSnapshotLinkBinding> {
        self.snapshot_link_binding.as_ref()
    }
}

/// Opened, validated inspection source preserving logical snapshot identity alongside the pinned regular file.
#[allow(dead_code)]
pub(crate) struct ResolvedInspectSource {
    pub(crate) logical_path: PathBuf,
    pub(crate) physical_path: PathBuf,
    pub(crate) file: std::fs::File,
    pub(crate) file_len: u64,
    pub(crate) snapshot_link_binding: Option<HfSnapshotLinkBinding>,
}

/// One filesystem observation tied to an opened file handle or no-follow path.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Observation {
    length: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

/// Comparable stat-level identity for an opened handle or regular path, including Unix ctime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileStatIdentity {
    base: Observation,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

/// Full identity snapshot bound across hashing, metadata dispatch, and extraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IdentityObservation {
    stat: FileStatIdentity,
    pub(crate) snapshot_link_binding: Option<HfSnapshotLinkBinding>,
}

/// Comparable descriptor-level identity captured from an admitted regular file.
///
/// Tracks byte length, modification time, and (on Unix) device and inode so callers can verify
/// that an open descriptor refers to the exact admitted inode without in-place content mutation,
/// even after the pathname on disk is unlinked or atomically replaced (which updates `st_nlink`
/// and `st_ctime` on POSIX without modifying the unlinked inode's data).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileIdentity {
    length: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

impl FileIdentity {
    /// Captures a comparable [`FileIdentity`] snapshot from filesystem metadata.
    ///
    /// Accepts `metadata` obtained from an already-opened file descriptor. Returns
    /// [`FileIdentity`]. Performs no I/O and cannot fail.
    pub fn from_metadata(metadata: &std::fs::Metadata) -> Self {
        let obs = observation(metadata);
        Self {
            length: obs.length,
            modified: obs.modified,
            #[cfg(unix)]
            device: obs.device,
            #[cfg(unix)]
            inode: obs.inode,
        }
    }

    /// Captures a comparable [`FileIdentity`] snapshot directly from an open regular file handle.
    ///
    /// Accepts a live [`std::fs::File`] handle. Queries descriptor metadata via `fstat` without
    /// reopening any pathname. Returns `Err(InvalidInput)` when the descriptor is not a regular
    /// file, or any metadata I/O error.
    pub fn from_file(file: &std::fs::File) -> std::io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "admitted descriptor is not a regular file",
            ));
        }
        Ok(Self::from_metadata(&metadata))
    }

    /// Returns the regular-file byte length recorded in this identity snapshot.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    pub fn length(&self) -> u64 {
        self.length
    }

    /// Returns the Unix filesystem device identifier recorded in this snapshot.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    #[cfg(unix)]
    pub fn device(&self) -> u64 {
        self.device
    }

    /// Returns the Unix filesystem inode number recorded in this snapshot.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    #[cfg(unix)]
    pub fn inode(&self) -> u64 {
        self.inode
    }

    /// Verifies that an open file descriptor still describes a regular file matching `self`.
    ///
    /// Accepts a live [`std::fs::File`] handle. Inspects descriptor metadata via `fstat` only
    /// (never reopens by pathname). Returns `Ok(true)` when the handle is a regular file with
    /// identical `(device, inode, length, modified)`, `Ok(false)` on any non-regular type or
    /// in-place content mutation, or an I/O error.
    pub fn matches_file(&self, file: &std::fs::File) -> std::io::Result<bool> {
        let metadata = file.metadata()?;
        Ok(metadata.is_file() && Self::from_metadata(&metadata) == *self)
    }
}

/// Structured no-follow regular-file admission failure classification.
#[derive(Debug)]
pub(crate) enum AdmitOpenError {
    /// Lexical path resolution or root-escape failure.
    Path(std::io::Error),
    /// Any ancestor or leaf symbolic link was encountered.
    Symlink(std::io::Error),
    /// The opened descriptor is not a regular file (directory, FIFO, socket, or device).
    NotRegularFile,
    /// A macOS dataless cloud placeholder was rejected without hydrating.
    Dataless(std::io::Error),
    /// Filesystem open or metadata I/O failure.
    Io(std::io::Error),
}

impl AdmitOpenError {
    /// Converts a structured admission error into an `std::io::Error`.
    ///
    /// Accepts `self`. Returns the underlying or synthesized `std::io::Error`. Performs no I/O.
    pub(crate) fn into_io(self) -> std::io::Error {
        match self {
            Self::Path(err) | Self::Symlink(err) | Self::Dataless(err) | Self::Io(err) => err,
            Self::NotRegularFile => std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "input is not a regular file",
            ),
        }
    }
}

/// One admitted read-only regular-file descriptor bound to its admission [`FileIdentity`].
///
/// Downstream stages clone and rewind this single descriptor instead of reopening the pathname,
/// and verify post-read descriptor identity against [`Self::identity`].
#[derive(Debug)]
pub struct PinnedFile {
    path: PathBuf,
    file: std::fs::File,
    identity: FileIdentity,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    stat_identity: FileStatIdentity,
}

impl PinnedFile {
    /// Opens and pins one regular file through no-follow admission.
    ///
    /// Accepts a caller-supplied path. Rejects symbolic links, non-regular files, and dataless
    /// placeholders without hydrating or blocking on FIFOs. Returns [`PinnedFile`] or an
    /// `std::io::Error`.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        admit_regular_file(path).map_err(AdmitOpenError::into_io)
    }

    /// Wraps an already-opened regular file handle and verifies it still matches `identity`.
    ///
    /// Accepts the validated logical `path`, owned [`std::fs::File`], and expected
    /// [`FileIdentity`]. Queries descriptor metadata via `fstat` without reopening `path`.
    /// Returns `Err(InvalidInput)` for non-regular handles, `Err(InvalidData)` when the
    /// descriptor no longer matches `identity`, or any metadata I/O error.
    pub fn from_admitted(
        path: PathBuf,
        file: std::fs::File,
        identity: FileIdentity,
    ) -> std::io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "admitted descriptor is not a regular file",
            ));
        }
        let current = FileIdentity::from_metadata(&metadata);
        if current != identity {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "admitted file descriptor identity mismatch",
            ));
        }
        Ok(Self {
            path,
            file,
            identity,
            stat_identity: file_stat_identity(&metadata),
        })
    }

    /// Wraps an already-opened regular file handle, capturing its current [`FileIdentity`].
    ///
    /// Accepts the logical `path` and owned [`std::fs::File`]. Verifies the descriptor refers to
    /// a regular file via `fstat` without reopening `path`. Returns [`PinnedFile`] or an error.
    pub fn from_file(path: PathBuf, file: std::fs::File) -> std::io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "admitted descriptor is not a regular file",
            ));
        }
        let identity = FileIdentity::from_metadata(&metadata);
        Ok(Self {
            path,
            file,
            identity,
            stat_identity: file_stat_identity(&metadata),
        })
    }

    /// Returns the validated absolute path recorded at admission.
    ///
    /// Accepts `&self`. Returns `&Path`. Performs no I/O and cannot fail.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the regular-file byte length recorded at admission.
    ///
    /// Accepts `&self`. Returns `u64`. Performs no I/O and cannot fail.
    pub fn len(&self) -> u64 {
        self.identity.length()
    }

    /// Reports whether the admitted regular file had zero byte length at admission.
    ///
    /// Accepts `&self`. Returns `bool`. Performs no I/O and cannot fail.
    pub fn is_empty(&self) -> bool {
        self.identity.length() == 0
    }

    /// Returns the [`FileIdentity`] captured at admission.
    ///
    /// Accepts `&self`. Returns `&FileIdentity`. Performs no I/O and cannot fail.
    pub fn identity(&self) -> &FileIdentity {
        &self.identity
    }

    /// Returns a shared reference to the pinned read-only file descriptor.
    ///
    /// Accepts `&self`. Returns `&std::fs::File`. Performs no I/O and cannot fail.
    pub fn file(&self) -> &std::fs::File {
        &self.file
    }

    /// Clones the pinned descriptor and rewinds it to byte offset `0` without reopening any path.
    ///
    /// Accepts `&self`. Returns a cloned [`std::fs::File`] positioned at byte `0`, or any
    /// descriptor duplication / seek I/O error.
    pub fn try_clone_rewound(&self) -> std::io::Result<std::fs::File> {
        let mut cloned = self.file.try_clone()?;
        cloned.seek(SeekFrom::Start(0))?;
        Ok(cloned)
    }

    /// Verifies that the pinned descriptor still matches its admission [`FileIdentity`].
    ///
    /// Accepts `&self`. Queries `fstat` on the open descriptor (never reopens by pathname).
    /// Returns `Ok(true)` when unchanged, `Ok(false)` on mutation, or an I/O error.
    pub fn verify_descriptor_identity(&self) -> std::io::Result<bool> {
        self.identity.matches_file(&self.file)
    }

    /// Builds an internal [`IdentityObservation`] from this admitted file's initial stat snapshot.
    ///
    /// Accepts `&self`. Returns [`IdentityObservation`]. Performs no I/O and cannot fail.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn identity_observation(&self) -> IdentityObservation {
        IdentityObservation {
            stat: self.stat_identity.clone(),
            snapshot_link_binding: None,
        }
    }

    /// Clones and rewinds this pinned descriptor into a [`PinnedInspectSource`] for metadata reuse.
    ///
    /// Accepts `&self`. Never reopens the pathname. Returns [`PinnedInspectSource`] or an I/O error.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn to_inspect_source(&self) -> std::io::Result<PinnedInspectSource> {
        let file = self.try_clone_rewound()?;
        Ok(PinnedInspectSource {
            path: self.path.clone(),
            file,
            file_len: self.identity.length(),
            initial_identity: Some(self.stat_identity.clone()),
            snapshot_link_binding: None,
        })
    }
}

/// Captures identity and modification facts from filesystem metadata.
///
/// Accepts metadata from an opened handle or a no-follow path query. Returns
/// the comparable observation. Unsupported modification timestamps become
/// None; this helper performs no I/O and has no additional failure states.
fn observation(metadata: &std::fs::Metadata) -> Observation {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Observation {
        length: metadata.len(),
        modified: metadata.modified().ok(),
        #[cfg(unix)]
        device: metadata.dev(),
        #[cfg(unix)]
        inode: metadata.ino(),
    }
}

/// Captures a comparable stat-level identity snapshot including Unix status-change timestamps.
///
/// Accepts filesystem metadata from an opened handle or no-follow query.
/// Returns [`FileStatIdentity`]. Performs no I/O and cannot fail.
fn file_stat_identity(metadata: &std::fs::Metadata) -> FileStatIdentity {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    FileStatIdentity {
        base: observation(metadata),
        #[cfg(unix)]
        ctime: metadata.ctime(),
        #[cfg(unix)]
        ctime_nsec: metadata.ctime_nsec(),
    }
}

/// Formats an opaque host-local file identifier without hashing path text.
///
/// Accepts the initial opened-handle observation. Returns Unix device/inode
/// identity when available and None on other hosts. No I/O or errors occur.
fn opaque_id(_before: &Observation) -> Option<String> {
    #[cfg(unix)]
    {
        Some(format!("{:x}:{:x}", _before.device, _before.inode))
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Constructs a content-free diagnostic for input or hashing.
///
/// Accepts stage, severity, stable code, and message. Returns the typed
/// diagnostic with no native-unit location. This helper cannot fail.
fn diagnostic(
    stage: DiagnosticStage,
    severity: DiagnosticSeverity,
    code: &str,
    message: impl ToString,
) -> Diagnostic {
    Diagnostic {
        stage,
        severity,
        code: code.to_owned(),
        message: message.to_string(),
        unit_index: None,
    }
}

/// Classification of path-resolution rejections so hashing preserves stable
/// diagnostic codes while enforcing pre-fold symlink checks.
enum PathReject {
    Path(std::io::Error),
    Symlink(std::io::Error),
    Open(std::io::Error),
}

impl PathReject {
    /// Unwraps the underlying `std::io::Error` regardless of rejection class.
    ///
    /// Accepts `self`. Returns the inner I/O error without performing I/O.
    fn into_io(self) -> std::io::Error {
        match self {
            Self::Path(error) | Self::Symlink(error) | Self::Open(error) => error,
        }
    }
}

/// Produces an absolute lexical path without resolving symbolic links.
///
/// Accepts a path and current working directory. Returns an absolute path with
/// CurDir and ParentDir components folded. Missing current directories and
/// excessive parent traversal return an I/O error; no source file is opened.
fn absolute_lexical(path: &Path) -> std::io::Result<PathBuf> {
    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in supplied.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "path escapes filesystem root",
                    ));
                }
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    Ok(normalized)
}

/// Walks raw caller-supplied path components before any `..` folding, rejects
/// every symbolic-link component (including links preceding `..`), rejects
/// parent traversal through missing or non-directory components, and returns
/// the verified folded absolute path.
///
/// Accepts a caller-supplied path. Returns the validated absolute path when
/// every traversed component is a non-link. Missing current directories or
/// root escapes return [`PathReject::Path`]; symbolic-link components return
/// [`PathReject::Symlink`]; parent traversal across a missing or non-directory
/// prefix and non-`NotFound` `symlink_metadata` errors return
/// [`PathReject::Open`].
fn resolve_no_symlink_path(path: &Path) -> Result<PathBuf, PathReject> {
    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(PathReject::Path)?
            .join(path)
    };
    let mut current = PathBuf::new();
    let mut missing_prefix = false;
    let mut current_is_dir = true;
    for component in supplied.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => {
                current.push(component.as_os_str());
                current_is_dir = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if missing_prefix {
                    return Err(PathReject::Open(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!(
                            "missing directory before parent traversal: {}",
                            current.display()
                        ),
                    )));
                }
                if !current_is_dir {
                    return Err(PathReject::Open(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "non-directory component before parent traversal: {}",
                            current.display()
                        ),
                    )));
                }
                if !current.pop() {
                    return Err(PathReject::Path(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "path escapes filesystem root",
                    )));
                }
                current_is_dir = true;
            }
            Component::Normal(part) => {
                current.push(part);
                if !missing_prefix {
                    match std::fs::symlink_metadata(&current) {
                        Ok(metadata) if metadata.file_type().is_symlink() => {
                            return Err(PathReject::Symlink(std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                format!(
                                    "symbolic-link path component rejected: {}",
                                    current.display()
                                ),
                            )));
                        }
                        Ok(metadata) => {
                            current_is_dir = metadata.is_dir();
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                            missing_prefix = true;
                            current_is_dir = false;
                        }
                        Err(error) => return Err(PathReject::Open(error)),
                    }
                }
            }
        }
    }
    reject_symlink_components(&current)?;
    Ok(current)
}

/// Rejects every existing symbolic-link component in an absolute path.
///
/// Accepts an absolute lexical path. Returns `Ok(())` when all existing
/// components are non-links. Symbolic-link components return
/// [`PathReject::Symlink`]; non-`NotFound` filesystem query failures return
/// [`PathReject::Open`]; a missing suffix is left for the subsequent no-follow
/// open to report.
fn reject_symlink_components(path: &Path) -> Result<(), PathReject> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        if matches!(component, Component::RootDir | Component::Prefix(_)) {
            continue;
        }
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(PathReject::Symlink(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "symbolic-link path component rejected: {}",
                        current.display()
                    ),
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => return Err(PathReject::Open(error)),
        }
    }
    Ok(())
}

/// Opens one regular file without following any ancestor or leaf symbolic link.
///
/// Accepts a file path. On verified Linux (`arm`, `aarch64`, `x86`, `x86_64`) and macOS
/// targets, anchors the open to a root-to-leaf `openat(O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`
/// directory walk over the parent directory followed by
/// `openat(parent_fd, leaf, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` so ancestor
/// directories cannot be swapped between pathname validation and leaf open. On other Unix
/// hosts, uses `OpenOptions` with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`. Returns the owned
/// read handle or an `std::io::Error` without blocking on FIFOs.
pub(crate) fn open_no_follow(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    ))]
    {
        open_no_follow_anchored_reject(path).map_err(PathReject::into_io)
    }

    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    )))]
    {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(any(
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        }
        options.open(path)
    }
}

/// Builds a canonical content-free `InvalidInput` error when a macOS dataless cloud
/// placeholder (`SF_DATALESS`) is rejected without hydrating.
///
/// Accepts no parameters. Returns an `std::io::Error` with `ErrorKind::InvalidInput`.
/// Performs no I/O and cannot fail.
fn dataless_placeholder_error() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "cloud placeholder (dataless) rejected without hydrating",
    )
}

/// Anchors an ordinary file open to a root-to-leaf no-follow directory walk on verified
/// Linux/macOS targets, preserving [`PathReject::Symlink`] vs [`PathReject::Open`]
/// classification if any ancestor or leaf is swapped to a symbolic link while enforcing
/// zero-hydration macOS `NoMaterializeGuard` and pre/post `SF_DATALESS` rejection.
///
/// Accepts a caller-supplied path. Returns the opened read-only [`std::fs::File`] or a
/// [`PathReject`]. Non-normal leaf paths (such as `"/"`) fall back to `OpenOptions` with
/// `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` under [`NoMaterializeGuard`] so directory-rejection
/// diagnostics remain stable.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn open_no_follow_anchored_reject(path: &Path) -> Result<std::fs::File, PathReject> {
    let _no_materialize = NoMaterializeGuard::enter().map_err(PathReject::Open)?;
    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(PathReject::Path)?
            .join(path)
    };
    let Some(Component::Normal(leaf_os)) = supplied.components().next_back() else {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        options.custom_flags(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        let file = options.open(&supplied).map_err(PathReject::Open)?;
        if is_dataless_descriptor(&file).map_err(PathReject::Open)? {
            return Err(PathReject::Open(dataless_placeholder_error()));
        }
        return Ok(file);
    };
    let Some(parent_raw) = supplied.parent() else {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        options.custom_flags(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        let file = options.open(&supplied).map_err(PathReject::Open)?;
        if is_dataless_descriptor(&file).map_err(PathReject::Open)? {
            return Err(PathReject::Open(dataless_placeholder_error()));
        }
        return Ok(file);
    };
    let verified_parent = resolve_no_symlink_path(parent_raw)?;
    let parent_fd = open_dir_pinned_from_root(&verified_parent)?;
    #[cfg(target_os = "macos")]
    if let Some(pre) = stat_entry_at(&parent_fd, leaf_os).map_err(PathReject::Open)?
        && pre.is_dataless
    {
        return Err(PathReject::Open(dataless_placeholder_error()));
    }
    let leaf_path = verified_parent.join(leaf_os);
    let file_flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
    let file = openat_component(&parent_fd, leaf_os, file_flags)
        .map_err(|err| classify_hf_open_error(err, &leaf_path))?;
    if is_dataless_descriptor(&file).map_err(PathReject::Open)? {
        return Err(PathReject::Open(dataless_placeholder_error()));
    }
    Ok(file)
}

/// Validates the no-follow regular-file boundary without opening a descriptor.
///
/// Accepts a caller-supplied path. Returns the validated symlink-free absolute
/// path and byte length when every traversed component (including components
/// preceding `..`) is a non-link and the final component is a regular file.
/// Link components, non-regular inputs such as directories or FIFOs, and
/// filesystem failures return errors. No descriptor is opened and no source
/// byte is read; like every path check it cannot freeze the filesystem against
/// races, so readers still own their own safety caps.
pub(crate) fn validate_regular_file(path: &Path) -> std::io::Result<(PathBuf, u64)> {
    let absolute = resolve_no_symlink_path(path).map_err(PathReject::into_io)?;
    let metadata = std::fs::symlink_metadata(&absolute)?;
    if !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "input is not a regular file",
        ));
    }
    Ok((absolute, metadata.len()))
}

/// Admits and pins one ordinary regular file through anchored no-follow opening.
///
/// Accepts a caller-supplied path. Rejects symbolic links (including before `..` folding),
/// non-regular files (directories, FIFOs, sockets, device nodes), and macOS dataless cloud
/// placeholders without hydrating. Returns a [`PinnedFile`] bound to the opened descriptor's
/// [`FileIdentity`], or a structured [`AdmitOpenError`].
pub(crate) fn admit_regular_file(path: &Path) -> Result<PinnedFile, AdmitOpenError> {
    let _no_materialize = NoMaterializeGuard::enter().map_err(AdmitOpenError::Io)?;
    let absolute = resolve_no_symlink_path(path).map_err(|reject| match reject {
        PathReject::Path(err) => AdmitOpenError::Path(err),
        PathReject::Symlink(err) => AdmitOpenError::Symlink(err),
        PathReject::Open(err) => AdmitOpenError::Io(err),
    })?;
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    ))]
    let file = open_no_follow_anchored_reject(&absolute).map_err(|reject| match reject {
        PathReject::Path(err) => AdmitOpenError::Path(err),
        PathReject::Symlink(err) => AdmitOpenError::Symlink(err),
        PathReject::Open(err) if err.to_string().contains("dataless") => {
            AdmitOpenError::Dataless(err)
        }
        PathReject::Open(err) => AdmitOpenError::Io(err),
    })?;
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    )))]
    let file = open_no_follow(&absolute).map_err(AdmitOpenError::Io)?;
    if is_dataless_descriptor(&file).map_err(AdmitOpenError::Io)? {
        return Err(AdmitOpenError::Dataless(dataless_placeholder_error()));
    }
    let metadata = file.metadata().map_err(AdmitOpenError::Io)?;
    if !metadata.is_file() {
        return Err(AdmitOpenError::NotRegularFile);
    }
    let identity = FileIdentity::from_metadata(&metadata);
    Ok(PinnedFile {
        path: absolute,
        file,
        identity,
        stat_identity: file_stat_identity(&metadata),
    })
}

/// Reports whether `segment` is a safe single Hugging Face org or repo name token.
///
/// Accepts a string slice. Returns `true` when non-empty, not `.` or `..`, and
/// composed solely of ASCII alphanumerics, `.`, `_`, or `-`. Performs no I/O and
/// cannot fail.
#[cfg(not(target_arch = "wasm32"))]
fn is_safe_hf_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Reports whether `leaf_name` carries a recognized AI model suffix admitted for HF snapshot leaf symlinks.
///
/// Accepts a final path component. Returns `true` only for case-insensitive
/// `.safetensors`, `.gguf`, or `.onnx` suffixes. Performs no I/O and cannot fail.
#[cfg(not(target_arch = "wasm32"))]
fn has_recognized_model_suffix(leaf_name: &std::ffi::OsStr) -> bool {
    let Some(ext) = Path::new(leaf_name).extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ext.eq_ignore_ascii_case("safetensors")
        || ext.eq_ignore_ascii_case("gguf")
        || ext.eq_ignore_ascii_case("onnx")
}

/// Extracts `(repo_root, rev_component)` from a verified symlink-free parent directory
/// ending in `.../models--<org>--<repo>/snapshots/<rev>`.
///
/// Accepts a validated symlink-free parent directory path. Returns `Some((repo_root, rev))`
/// only when the final three components match `models--<org>--<repo>`, `snapshots`,
/// and a non-empty normal `<rev>` segment with safe `<org>` and `<repo>` segments.
/// Returns `None` for any other directory layout. Performs no I/O and cannot fail.
#[cfg(not(target_arch = "wasm32"))]
fn verified_hf_snapshot_repo_root(verified_parent: &Path) -> Option<(PathBuf, std::ffi::OsString)> {
    let mut components = verified_parent.components();
    let rev_os = match components.next_back()? {
        Component::Normal(part) => part,
        _ => return None,
    };
    let rev = rev_os.to_str()?;
    if rev.is_empty() || rev == "." || rev == ".." {
        return None;
    }
    let snapshots = match components.next_back()? {
        Component::Normal(part) => part.to_str()?,
        _ => return None,
    };
    if snapshots != "snapshots" {
        return None;
    }
    let repo_dir = match components.next_back()? {
        Component::Normal(part) => part.to_str()?,
        _ => return None,
    };
    let rest = repo_dir.strip_prefix("models--")?;
    let mut parts = rest.split("--");
    let org = parts.next()?;
    let repo = parts.next()?;
    if parts.next().is_some() || !is_safe_hf_segment(org) || !is_safe_hf_segment(repo) {
        return None;
    }
    let repo_root = verified_parent.parent()?.parent()?.to_path_buf();
    Some((repo_root, rev_os.to_os_string()))
}

/// Validates that `raw_target` matches the exact raw byte spelling `../../blobs/<blob_name>`
/// BEFORE any `Path::components()` normalization or slash stripping ([B1]).
///
/// Accepts the raw symlink target [`std::ffi::OsStr`] returned by `readlinkat`.
/// Returns `Some(blob_name)` ONLY when the raw encoded bytes start with
/// `b"../../blobs/"` and the remainder is non-empty, not `.` or `..`, and contains
/// no `/`, `\`, or NUL bytes (rejecting trailing slashes like `../../blobs/x/`,
/// trailing `/.`, leading `./`, intermediate dirs like `sub/../../../blobs/x`,
/// and absolute paths). Performs no I/O and cannot fail.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn parse_canonical_hf_blob_link_target(raw_target: &std::ffi::OsStr) -> Option<std::ffi::OsString> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = raw_target.as_bytes();
    let rest = bytes.strip_prefix(b"../../blobs/")?;
    if rest.is_empty()
        || rest == b"."
        || rest == b".."
        || rest.iter().any(|&b| b == b'/' || b == b'\\' || b == 0)
    {
        return None;
    }
    Some(std::ffi::OsStr::from_bytes(rest).to_os_string())
}

/// Opens `"/"` on verified Linux/macOS targets with `O_DIRECTORY | O_CLOEXEC`.
///
/// Accepts no parameters. Returns the owned root directory [`std::fs::File`] handle
/// or a [`std::io::Error`] on failure.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn open_root_dir() -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    options.custom_flags(O_DIRECTORY | O_CLOEXEC);
    options.open("/")
}

/// Opens a single validated filename relative to an open directory descriptor via POSIX `openat`.
///
/// Accepts a live open directory [`std::fs::File`], a single component `name`
/// (must be non-empty and contain no `/` or NUL bytes), and POSIX `openat` `flags`
/// (never including `O_CREAT`). Returns the newly opened owned [`std::fs::File`]
/// or a [`std::io::Error`] on invalid component name or kernel `openat` failure.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn openat_component(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
    flags: i32,
) -> std::io::Result<std::fs::File> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};

    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.contains(&b'/') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "openat component must be a single non-empty filename",
        ));
    }
    let c_name = CString::new(bytes).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "openat component contains interior NUL byte",
        )
    })?;
    // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor owned by `dir`,
    // `c_name.as_ptr()` is a valid NUL-terminated C string for the syscall duration,
    // and callers never pass `O_CREAT` so no variadic `mode` argument is read.
    let fd = unsafe { openat(dir.as_raw_fd(), c_name.as_ptr(), flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a newly opened non-negative file descriptor uniquely owned here.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// Reads a single leaf symbolic link relative to an open directory descriptor via POSIX `readlinkat`.
///
/// Accepts a live open directory [`std::fs::File`] and a single validated leaf name.
/// Uses a fixed 4,096-byte stack buffer and rejects negative returns or targets
/// filling the entire 4,096-byte cap (`>= 4096`). Returns the raw symlink target
/// [`std::ffi::OsString`] or a [`std::io::Error`].
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn readlinkat_component(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
) -> std::io::Result<std::ffi::OsString> {
    use std::ffi::{CString, OsStr};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::AsRawFd;

    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.contains(&b'/') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "readlinkat component must be a single non-empty filename",
        ));
    }
    let c_name = CString::new(bytes).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "readlinkat component contains interior NUL byte",
        )
    })?;
    let mut buf = [0u8; 4096];
    // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor owned by `dir`,
    // `c_name.as_ptr()` is a valid NUL-terminated C string, and `buf` is a valid
    // writable 4,096-byte buffer for the duration of the syscall.
    let n = unsafe {
        readlinkat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            buf.as_mut_ptr().cast::<std::ffi::c_char>(),
            buf.len(),
        )
    };
    if n < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let len = n as usize;
    if len >= buf.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "symbolic link target exceeds 4096-byte cap",
        ));
    }
    Ok(OsStr::from_bytes(&buf[..len]).to_os_string())
}

/// Classifies a Linux/macOS `openat` failure on a Hugging Face snapshot/blob chain,
/// mapping `ELOOP` (symlink encountered despite `O_NOFOLLOW`) to [`PathReject::Symlink`].
///
/// Accepts the I/O error and a fallback path for secondary `symlink_metadata` check.
/// Returns [`PathReject::Symlink`] when the failure indicates a symlink or loop, or
/// [`PathReject::Open`] otherwise.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn classify_hf_open_error(error: std::io::Error, probe_path: &Path) -> PathReject {
    let is_symlink_error = error.raw_os_error() == Some(ELOOP_ERRNO)
        || std::fs::symlink_metadata(probe_path)
            .ok()
            .is_some_and(|m| m.file_type().is_symlink());
    if is_symlink_error {
        PathReject::Symlink(error)
    } else {
        PathReject::Open(error)
    }
}

/// Walks every directory component of an absolute path downward from `"/"` via
/// descriptor-relative `openat(O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
///
/// Accepts a verified absolute directory path (containing only `RootDir` and `Normal`
/// components). Returns the pinned [`std::fs::File`] directory descriptor for `dir_path`,
/// or [`PathReject::Symlink`] if any ancestor was swapped to a symlink or non-normal
/// component, or [`PathReject::Open`] on other filesystem errors.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn open_dir_pinned_from_root(dir_path: &Path) -> Result<std::fs::File, PathReject> {
    if !dir_path.is_absolute() {
        return Err(PathReject::Symlink(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "pinned directory walk requires an absolute path",
        )));
    }
    let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    let mut cur_fd = open_root_dir().map_err(PathReject::Open)?;
    let mut cur_path = PathBuf::from("/");
    for component in dir_path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(part) => {
                cur_path.push(part);
                cur_fd = openat_component(&cur_fd, part, dir_flags)
                    .map_err(|err| classify_hf_open_error(err, &cur_path))?;
            }
            _ => {
                return Err(PathReject::Symlink(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "unexpected non-normal path component during pinned directory walk",
                )));
            }
        }
    }
    Ok(cur_fd)
}

/// Walks the entire Hugging Face snapshot chain from `"/"` to `repo_root` -> `snapshots` -> `<rev>`
/// via `openat(O_DIRECTORY | O_NOFOLLOW)`, reads the leaf link via `readlinkat(rev_fd, leaf_os)`,
/// validates the exact raw spelling `../../blobs/<blob>`, and opens `repo_root` -> `blobs` -> `<blob>`
/// via `openat(O_NOFOLLOW | O_NONBLOCK)` on matching `st_dev` ([B1], [B2], [B7]).
///
/// Accepts `repo_root`, `rev_os`, `leaf_os`, and `original_symlink_error`. Returns
/// `(resolved_blob_path, raw_link_target, opened_blob_file)` or [`PathReject`].
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn open_hf_snapshot_pinned(
    repo_root: &Path,
    rev_os: &std::ffi::OsStr,
    leaf_os: &std::ffi::OsStr,
    original_symlink_error: std::io::Error,
) -> Result<(PathBuf, PathBuf, std::fs::File), PathReject> {
    use std::ffi::OsStr;
    use std::os::unix::fs::MetadataExt;

    let _no_materialize = NoMaterializeGuard::enter().map_err(PathReject::Open)?;
    let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    let blob_flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;

    let repo_fd = open_dir_pinned_from_root(repo_root)?;
    let snapshots_dir_path = repo_root.join("snapshots");
    let snapshots_fd = openat_component(&repo_fd, OsStr::new("snapshots"), dir_flags)
        .map_err(|err| classify_hf_open_error(err, &snapshots_dir_path))?;
    let rev_dir_path = snapshots_dir_path.join(rev_os);
    let rev_fd = openat_component(&snapshots_fd, rev_os, dir_flags)
        .map_err(|err| classify_hf_open_error(err, &rev_dir_path))?;
    let rev_meta = rev_fd.metadata().map_err(PathReject::Open)?;

    let raw_target_os = readlinkat_component(&rev_fd, leaf_os).map_err(|_| {
        PathReject::Symlink(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Hugging Face snapshot leaf is not a readable symbolic link",
        ))
    })?;
    let Some(blob_name_os) = parse_canonical_hf_blob_link_target(&raw_target_os) else {
        return Err(PathReject::Symlink(original_symlink_error));
    };

    let blobs_dir_path = repo_root.join("blobs");
    let blobs_fd = openat_component(&repo_fd, OsStr::new("blobs"), dir_flags)
        .map_err(|err| classify_hf_open_error(err, &blobs_dir_path))?;
    let blobs_meta = blobs_fd.metadata().map_err(PathReject::Open)?;
    if blobs_meta.dev() != rev_meta.dev() {
        return Err(PathReject::Symlink(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cross-device Hugging Face blobs directory rejected",
        )));
    }

    #[cfg(target_os = "macos")]
    if let Some(pre) = stat_entry_at(&blobs_fd, &blob_name_os).map_err(PathReject::Open)?
        && pre.is_dataless
    {
        return Err(PathReject::Open(dataless_placeholder_error()));
    }

    let resolved_blob = blobs_dir_path.join(&blob_name_os);
    let blob_file = openat_component(&blobs_fd, &blob_name_os, blob_flags)
        .map_err(|err| classify_hf_open_error(err, &resolved_blob))?;
    if is_dataless_descriptor(&blob_file).map_err(PathReject::Open)? {
        return Err(PathReject::Open(dataless_placeholder_error()));
    }
    let blob_meta = blob_file.metadata().map_err(PathReject::Open)?;
    if blob_meta.dev() != rev_meta.dev() {
        return Err(PathReject::Symlink(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cross-device Hugging Face snapshot blob rejected",
        )));
    }
    Ok((resolved_blob, PathBuf::from(raw_target_os), blob_file))
}

/// Validates that `name` is a single safe basename with no path separators, NULs, or dot links.
///
/// Accepts raw component bytes. Returns `true` only when non-empty, not `.` or `..`, and
/// free of `/`, `\`, and NUL bytes. Performs no I/O and cannot fail.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn is_single_safe_basename_bytes(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes != b"."
        && bytes != b".."
        && !bytes.iter().any(|&b| b == b'/' || b == b'\\' || b == 0)
}

/// Pinned companion lookup directory holding the verified parent directory descriptor and,
/// when inside a Hugging Face `models--<org>--<repo>/snapshots/<rev>` cache directory, the
/// single pinned `models--<org>--<repo>` repository handle from which both `snapshots/<rev>`
/// and `blobs` are derived ([W2-R6]).
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
struct PinnedCompanionDir {
    parent_fd: std::fs::File,
    hf_repo_fd: Option<std::fs::File>,
    parent_dev: u64,
}

/// Pins `parent_dir` from `"/"` via `openat(O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` in a
/// single root-to-leaf walk ([W2-R6]).
///
/// Accepts a parent directory path. When `parent_dir` matches
/// `.../models--<org>--<repo>/snapshots/<rev>`, pins `models--<org>--<repo>` ONCE and
/// derives `snapshots/<rev>` from that same descriptor so any subsequent `blobs` lookup
/// shares the exact same repository directory inode. Returns [`PinnedCompanionDir`] or an
/// `std::io::Error` on symlink, cross-device, or filesystem errors.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn pin_companion_dir(parent_dir: &Path) -> std::io::Result<PinnedCompanionDir> {
    use std::ffi::OsStr;
    use std::os::unix::fs::MetadataExt;

    let verified_parent = resolve_no_symlink_path(parent_dir).map_err(PathReject::into_io)?;
    let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;

    if let Some((repo_root, rev_os)) = verified_hf_snapshot_repo_root(&verified_parent) {
        let repo_fd = open_dir_pinned_from_root(&repo_root).map_err(PathReject::into_io)?;
        let repo_dev = repo_fd.metadata()?.dev();
        let snapshots_fd =
            openat_component(&repo_fd, OsStr::new("snapshots"), dir_flags).map_err(|e| {
                map_eloop_to_invalid_input(e, "Hugging Face snapshots directory is a symbolic link")
            })?;
        if snapshots_fd.metadata()?.dev() != repo_dev {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cross-device Hugging Face snapshots directory rejected",
            ));
        }
        let rev_fd = openat_component(&snapshots_fd, &rev_os, dir_flags).map_err(|e| {
            map_eloop_to_invalid_input(
                e,
                "Hugging Face snapshot revision directory is a symbolic link",
            )
        })?;
        let rev_dev = rev_fd.metadata()?.dev();
        if rev_dev != repo_dev {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cross-device Hugging Face snapshot revision directory rejected",
            ));
        }
        return Ok(PinnedCompanionDir {
            parent_fd: rev_fd,
            hf_repo_fd: Some(repo_fd),
            parent_dev: rev_dev,
        });
    }

    let parent_fd = open_dir_pinned_from_root(&verified_parent).map_err(PathReject::into_io)?;
    let parent_dev = parent_fd.metadata()?.dev();
    Ok(PinnedCompanionDir {
        parent_fd,
        hf_repo_fd: None,
        parent_dev,
    })
}

/// Converts a POSIX `ELOOP` error from `openat(..., O_NOFOLLOW)` into `ErrorKind::InvalidInput`.
///
/// Accepts the raw `std::io::Error` and a content-free message. Returns `InvalidInput`
/// when `err.raw_os_error() == Some(ELOOP_ERRNO)`, or passes `err` through unchanged.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn map_eloop_to_invalid_input(err: std::io::Error, message: &str) -> std::io::Error {
    if err.raw_os_error() == Some(ELOOP_ERRNO) {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, message)
    } else {
        err
    }
}

/// Normalized descriptor-relative stat snapshot returned by [`stat_entry_at`] on verified
/// Linux (`O_PATH`) and macOS (`fstatat(..., AT_SYMLINK_NOFOLLOW)`) targets.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
#[derive(Clone, Debug)]
struct EntryStat {
    is_file: bool,
    is_symlink: bool,
    len: u64,
    dev: u64,
    ino: u64,
    modified: Option<std::time::SystemTime>,
    ctime: i64,
    ctime_nsec: i64,
    #[cfg(target_os = "macos")]
    is_dataless: bool,
}

#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
impl EntryStat {
    /// Converts this entry snapshot into a comparable [`FileStatIdentity`].
    ///
    /// Accepts `&self`. Returns [`FileStatIdentity`] matching [`file_stat_identity`].
    /// Performs no I/O and cannot fail.
    fn file_stat_identity(&self) -> FileStatIdentity {
        FileStatIdentity {
            base: Observation {
                length: self.len,
                modified: self.modified,
                device: self.dev,
                inode: self.ino,
            },
            ctime: self.ctime,
            ctime_nsec: self.ctime_nsec,
        }
    }
}

/// Converts a Darwin `struct timespec` into `Option<std::time::SystemTime>`, matching
/// Rust's `std::fs::Metadata::modified()` semantics for both positive and negative epochs.
///
/// Accepts a [`DarwinTimespec`]. Returns `Some(SystemTime)` when `tv_nsec` is in
/// `0..1_000_000_000` and within `SystemTime` range, or `None` otherwise. Performs no I/O.
#[cfg(target_os = "macos")]
fn darwin_timespec_to_system_time(ts: DarwinTimespec) -> Option<std::time::SystemTime> {
    use std::time::{Duration, UNIX_EPOCH};
    if !(0..1_000_000_000).contains(&ts.tv_nsec) {
        return None;
    }
    let nanos = ts.tv_nsec as u32;
    if ts.tv_sec >= 0 {
        UNIX_EPOCH.checked_add(Duration::new(ts.tv_sec as u64, nanos))
    } else if nanos == 0 {
        UNIX_EPOCH.checked_sub(Duration::new(ts.tv_sec.unsigned_abs(), 0))
    } else {
        UNIX_EPOCH.checked_sub(Duration::new(
            ts.tv_sec.unsigned_abs().checked_sub(1)?,
            1_000_000_000 - nanos,
        ))
    }
}

/// Queries no-follow metadata for a single entry relative to a pinned directory descriptor
/// without opening the entry for reading ([W2-R6]).
///
/// Accepts a pinned directory handle `dir` and single normal component `name`.
/// - On verified Linux (`arm`, `aarch64`, `x86`, `x86_64`), uses descriptor-relative
///   `openat(O_PATH | O_NOFOLLOW | O_CLOEXEC)` + `fstat`.
/// - On macOS, calls POSIX `fstatat(dirfd, name, &mut stat64, AT_SYMLINK_NOFOLLOW)` directly
///   so mode-`0o000` files succeed without `EACCES`, FIFOs never block, iCloud placeholders
///   never hydrate, and `SF_DATALESS` is reported directly from `st_flags`.
///
/// Returns `Ok(None)` on `ENOENT`, `Ok(Some(EntryStat))` for any existing entry, or an
/// `std::io::Error`.
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64"
    )
))]
fn stat_entry_at(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
) -> std::io::Result<Option<EntryStat>> {
    use std::os::unix::fs::MetadataExt;
    match openat_component(dir, name, META_ONLY_NOFOLLOW_FLAGS) {
        Ok(meta_fd) => {
            let meta = meta_fd.metadata()?;
            Ok(Some(EntryStat {
                is_file: meta.is_file(),
                is_symlink: meta.file_type().is_symlink(),
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                modified: meta.modified().ok(),
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            }))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

/// Queries no-follow metadata on macOS via POSIX `fstatat(..., AT_SYMLINK_NOFOLLOW)`
/// without opening any leaf descriptor (works on `0o000` files without `EACCES`, never
/// blocks on FIFOs, never hydrates iCloud placeholders, and exposes `SF_DATALESS`).
///
/// Accepts a pinned directory handle `dir` and single normal component `name`. Returns
/// `Ok(None)` on `ENOENT`, `Ok(Some(EntryStat))` on success, or an `std::io::Error`.
#[cfg(target_os = "macos")]
fn stat_entry_at(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
) -> std::io::Result<Option<EntryStat>> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::AsRawFd;

    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.contains(&b'/') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "fstatat component must be a single non-empty filename",
        ));
    }
    let c_name = CString::new(bytes).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "fstatat component contains interior NUL byte",
        )
    })?;
    let mut raw = std::mem::MaybeUninit::<DarwinStat64>::zeroed();
    // SAFETY: `dir.as_raw_fd()` is a live directory descriptor owned by `dir`,
    // `c_name.as_ptr()` is a valid NUL-terminated C string, and `raw` points to valid
    // writable storage matching Darwin's 64-bit `struct stat` ABI verified by compile-time assertions.
    let rc = unsafe {
        fstatat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            raw.as_mut_ptr(),
            AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        return if err.kind() == std::io::ErrorKind::NotFound {
            Ok(None)
        } else {
            Err(err)
        };
    }
    // SAFETY: `fstatat` returned `0` and fully initialized `raw`.
    let st = unsafe { raw.assume_init() };
    let mode_type = st.st_mode & S_IFMT;
    Ok(Some(EntryStat {
        is_file: mode_type == S_IFREG,
        is_symlink: mode_type == S_IFLNK,
        len: u64::try_from(st.st_size).unwrap_or(0),
        dev: st.st_dev as u64,
        ino: st.st_ino,
        modified: darwin_timespec_to_system_time(st.st_mtimespec),
        ctime: st.st_ctimespec.tv_sec,
        ctime_nsec: st.st_ctimespec.tv_nsec,
        is_dataless: (st.st_flags & SF_DATALESS) != 0,
    }))
}

/// Opens the `blobs` subdirectory relative to a single already-pinned Hugging Face
/// repository handle and enforces matching `st_dev` ([W2-R6]).
///
/// Accepts the pinned `repo_fd` (`models--<org>--<repo>`) and expected `parent_dev`.
/// Returns the pinned `blobs` directory descriptor or an `std::io::Error` if `blobs`
/// is missing, a symlink, or resides on a different filesystem device.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn open_hf_blobs_from_pinned_repo(
    repo_fd: &std::fs::File,
    parent_dev: u64,
) -> std::io::Result<std::fs::File> {
    use std::ffi::OsStr;
    use std::os::unix::fs::MetadataExt;

    let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    let blobs_fd = openat_component(repo_fd, OsStr::new("blobs"), dir_flags).map_err(|e| {
        map_eloop_to_invalid_input(e, "Hugging Face blobs directory is a symbolic link")
    })?;
    if blobs_fd.metadata()?.dev() != parent_dev {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cross-device Hugging Face blobs directory rejected",
        ));
    }
    Ok(blobs_fd)
}

/// Opens a sibling companion file relative to `parent_dir` using single-walk root-to-leaf
/// `openat` directory pinning without exposing unsafe FFI to companion callers ([W2-B5], [W2-R6]).
///
/// Accepts a parent directory path and a single normal `filename`. Pins every directory
/// component of `parent_dir` from `"/"` via [`pin_companion_dir`] on verified Linux
/// (`arm`, `aarch64`, `x86`, `x86_64`) and macOS targets. Admits:
/// - A direct regular file in `parent_dir` on matching `st_dev`;
/// - A 1-hop same-directory regular-file symlink whose raw `readlinkat` target is a single
///   safe basename on matching `st_dev`;
/// - A 1-hop Hugging Face snapshot blob symlink (`../../blobs/<blob>`) when `parent_dir`
///   ends in `.../models--<org>--<repo>/snapshots/<rev>`, opening `blobs/<blob>` directly
///   from the SAME single pinned `repo_fd` handle (`O_NOFOLLOW`) on matching `st_dev`.
///
/// Returns `Ok(None)` when the companion entry itself is absent (`ENOENT`), `Ok(Some(File))`
/// when admitted, `Err(NotFound)` when a 1-hop companion symlink is dangling (target missing),
/// or `Err(InvalidInput | Unsupported | ...)` on cross-directory, absolute, directory, FIFO,
/// cross-device, dataless, or 2-hop (e.g. Xet) symlinks, or on unverified targets.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
pub(crate) fn open_companion_pinned(
    parent_dir: &Path,
    filename: &str,
) -> std::io::Result<Option<std::fs::File>> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    let _no_materialize = NoMaterializeGuard::enter()?;
    if !is_single_safe_basename_bytes(filename.as_bytes()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "companion filename must be a single normal basename",
        ));
    }

    let pinned = pin_companion_dir(parent_dir)?;
    let file_flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;

    #[cfg(target_os = "macos")]
    {
        let Some(pre) = stat_entry_at(&pinned.parent_fd, OsStr::new(filename))? else {
            return Ok(None);
        };
        if pre.is_dataless {
            return Err(dataless_placeholder_error());
        }
    }

    match openat_component(&pinned.parent_fd, OsStr::new(filename), file_flags) {
        Ok(file) => {
            if is_dataless_descriptor(&file)? {
                return Err(dataless_placeholder_error());
            }
            let meta = file.metadata()?;
            if !meta.is_file() || meta.dev() != pinned.parent_dev {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "companion entry is not a same-device regular file",
                ));
            }
            Ok(Some(file))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) if err.raw_os_error() == Some(ELOOP_ERRNO) => {
            let raw_target = readlinkat_component(&pinned.parent_fd, OsStr::new(filename))?;
            if is_single_safe_basename_bytes(raw_target.as_bytes()) {
                #[cfg(target_os = "macos")]
                {
                    let Some(pre) = stat_entry_at(&pinned.parent_fd, &raw_target)? else {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "companion symbolic link target is missing",
                        ));
                    };
                    if pre.is_dataless {
                        return Err(dataless_placeholder_error());
                    }
                }
                let target_file = match openat_component(&pinned.parent_fd, &raw_target, file_flags)
                {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "companion symbolic link target is missing",
                        ));
                    }
                    Err(e) => {
                        return Err(map_eloop_to_invalid_input(
                            e,
                            "multi-hop companion symbolic link rejected",
                        ));
                    }
                };
                if is_dataless_descriptor(&target_file)? {
                    return Err(dataless_placeholder_error());
                }
                let target_meta = target_file.metadata()?;
                if !target_meta.is_file() || target_meta.dev() != pinned.parent_dev {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "companion symlink target is not a same-device regular file",
                    ));
                }
                return Ok(Some(target_file));
            }

            if let Some(ref repo_fd) = pinned.hf_repo_fd
                && let Some(blob_name) = parse_canonical_hf_blob_link_target(&raw_target)
            {
                let blobs_fd = open_hf_blobs_from_pinned_repo(repo_fd, pinned.parent_dev)?;
                #[cfg(target_os = "macos")]
                {
                    let Some(pre) = stat_entry_at(&blobs_fd, &blob_name)? else {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "companion symbolic link target is missing",
                        ));
                    };
                    if pre.is_dataless {
                        return Err(dataless_placeholder_error());
                    }
                }
                let blob_file = match openat_component(&blobs_fd, &blob_name, file_flags) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "companion symbolic link target is missing",
                        ));
                    }
                    Err(e) => {
                        return Err(map_eloop_to_invalid_input(
                            e,
                            "multi-hop Hugging Face blob symbolic link rejected",
                        ));
                    }
                };
                if is_dataless_descriptor(&blob_file)? {
                    return Err(dataless_placeholder_error());
                }
                let blob_meta = blob_file.metadata()?;
                if !blob_meta.is_file() || blob_meta.dev() != pinned.parent_dev {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "Hugging Face companion blob is not a same-device regular file",
                    ));
                }
                return Ok(Some(blob_file));
            }

            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "companion symbolic link target escapes allowed directory boundary",
            ))
        }
        Err(err) => Err(err),
    }
}

/// Fail-closed fallback for `open_companion_pinned` on targets without verified POSIX
/// `openat`/`readlinkat` `O_DIRECTORY`/`O_NOFOLLOW` constants ([W2-B5]).
///
/// Accepts a parent directory path and single filename. Always returns
/// `Err(std::io::ErrorKind::Unsupported)` without opening any path.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
)))]
pub(crate) fn open_companion_pinned(
    _parent_dir: &Path,
    _filename: &str,
) -> std::io::Result<Option<std::fs::File>> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "pinned companion file opening is unsupported on this target",
    ))
}

/// Verified file length and filesystem inode identity `(dev, ino)` returned by
/// [`stat_companion_pinned`] and [`PinnedInspectSource::file_stat`] so companion
/// accounting can deduplicate hard links and symlinks by physical file identity
/// instead of basename.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompanionFileStat {
    pub len: u64,
    pub dev: u64,
    pub ino: u64,
}

/// Returns the verified regular-file length and inode identity `(dev, ino)` of a sibling
/// companion entry using single-walk pinned directory handles and metadata-only no-follow
/// probes that never open leaf files for reading ([W2-B5], [W2-R6]).
///
/// Accepts `parent_dir` and a single normal `filename`. Pins `parent_dir` (and the single
/// `models--<org>--<repo>` repository handle when inside an HF snapshot directory) via
/// [`pin_companion_dir`], then queries leaf metadata via [`stat_entry_at`]. Admits regular
/// files, 1-hop same-directory regular-file symlinks, and 1-hop HF snapshot `../../blobs/<blob>`
/// symlinks derived from the SAME pinned repository handle on matching `st_dev`. Returns
/// `Ok(None)` when absent, `Ok(Some(CompanionFileStat))` when admitted, or
/// `Err(InvalidInput | Unsupported | ...)` on FIFOs, directories, sockets, devices, chained
/// symlinks, escaping symlinks, or unverified targets without blocking or opening the leaf
/// for reading.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
pub(crate) fn stat_companion_pinned(
    parent_dir: &Path,
    filename: &str,
) -> std::io::Result<Option<CompanionFileStat>> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let _no_materialize = NoMaterializeGuard::enter()?;
    if !is_single_safe_basename_bytes(filename.as_bytes()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "companion filename must be a single normal basename",
        ));
    }

    let pinned = pin_companion_dir(parent_dir)?;
    let Some(meta) = stat_entry_at(&pinned.parent_fd, OsStr::new(filename))? else {
        return Ok(None);
    };

    if meta.is_file {
        if meta.dev != pinned.parent_dev {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "companion entry is on a different filesystem device",
            ));
        }
        return Ok(Some(CompanionFileStat {
            len: meta.len,
            dev: meta.dev,
            ino: meta.ino,
        }));
    }

    if meta.is_symlink {
        let raw_target = readlinkat_component(&pinned.parent_fd, OsStr::new(filename))?;
        if is_single_safe_basename_bytes(raw_target.as_bytes()) {
            let Some(target_meta) = stat_entry_at(&pinned.parent_fd, &raw_target)? else {
                return Ok(None);
            };
            if !target_meta.is_file || target_meta.dev != pinned.parent_dev {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "companion symlink target is not a same-device regular file",
                ));
            }
            return Ok(Some(CompanionFileStat {
                len: target_meta.len,
                dev: target_meta.dev,
                ino: target_meta.ino,
            }));
        }

        if let Some(ref repo_fd) = pinned.hf_repo_fd
            && let Some(blob_name) = parse_canonical_hf_blob_link_target(&raw_target)
        {
            let blobs_fd = open_hf_blobs_from_pinned_repo(repo_fd, pinned.parent_dev)?;
            let Some(blob_meta) = stat_entry_at(&blobs_fd, &blob_name)? else {
                return Ok(None);
            };
            if !blob_meta.is_file || blob_meta.dev != pinned.parent_dev {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Hugging Face companion blob is not a same-device regular file",
                ));
            }
            return Ok(Some(CompanionFileStat {
                len: blob_meta.len,
                dev: blob_meta.dev,
                ino: blob_meta.ino,
            }));
        }

        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "companion symbolic link target escapes allowed directory boundary",
        ));
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "companion entry is not a regular file",
    ))
}

/// Fail-closed fallback for `stat_companion_pinned` on targets without verified POSIX
/// descriptor-relative metadata constants ([W2-B5], [W2-R6]).
///
/// Accepts a parent directory path and single filename. Always returns
/// `Err(std::io::ErrorKind::Unsupported)` without probing any path.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
)))]
pub(crate) fn stat_companion_pinned(
    _parent_dir: &Path,
    _filename: &str,
) -> std::io::Result<Option<CompanionFileStat>> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "pinned companion file stat is unsupported on this target",
    ))
}

/// Attempts the narrow Hugging Face snapshot leaf-symlink resolution when `resolve_no_symlink_path`
/// rejected a symlink component (admitted strictly on verified Linux `arm`/`aarch64`/`x86`/`x86_64`
/// and macOS targets with full root-to-leaf `openat` + `readlinkat` pinning).
///
/// Accepts the original caller path and the initial symlink rejection error. Returns
/// `(logical_snapshot_path, resolved_blob_path, raw_link_target, opened_blob_file)`
/// on success, or [`PathReject`].
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn resolve_hf_snapshot_leaf_symlink(
    path: &Path,
    original_symlink_error: std::io::Error,
) -> Result<(PathBuf, PathBuf, PathBuf, std::fs::File), PathReject> {
    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(PathReject::Path)?
            .join(path)
    };
    let Some(Component::Normal(leaf_os)) = supplied.components().next_back() else {
        return Err(PathReject::Symlink(original_symlink_error));
    };
    if !has_recognized_model_suffix(leaf_os) {
        return Err(PathReject::Symlink(original_symlink_error));
    }
    let Some(parent_raw) = supplied.parent() else {
        return Err(PathReject::Symlink(original_symlink_error));
    };
    let verified_parent = match resolve_no_symlink_path(parent_raw) {
        Ok(parent) => parent,
        Err(_) => return Err(PathReject::Symlink(original_symlink_error)),
    };
    let Some((repo_root, rev_os)) = verified_hf_snapshot_repo_root(&verified_parent) else {
        return Err(PathReject::Symlink(original_symlink_error));
    };
    let snapshot_path = verified_parent.join(leaf_os);
    let (resolved, raw_target, file) =
        open_hf_snapshot_pinned(&repo_root, &rev_os, leaf_os, original_symlink_error)?;
    Ok((snapshot_path, resolved, raw_target, file))
}

/// On hosts without verified descriptor-relative `openat`/`readlinkat` flag tables,
/// rejects every symbolic link strictly without falling back to unpinned path opens ([B7]).
///
/// Accepts the caller path and original symlink error. Always returns
/// `Err(PathReject::Symlink(original_symlink_error))`. Performs no I/O.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
)))]
fn resolve_hf_snapshot_leaf_symlink(
    _path: &Path,
    original_symlink_error: std::io::Error,
) -> Result<(PathBuf, PathBuf, PathBuf, std::fs::File), PathReject> {
    Err(PathReject::Symlink(original_symlink_error))
}

/// Parses the Linux `/proc/self/fdinfo/<fd>` `mnt_id:` field into a `u64`.
///
/// Accepts the text contents of a Linux `fdinfo` file. Returns `Some(mount_id)` when a
/// `mnt_id:` line is present and parses as an unsigned 64-bit integer, or `None` otherwise.
/// Performs no I/O and cannot fail.
#[cfg(any(target_os = "linux", test))]
fn parse_fdinfo_mount_id(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("mnt_id:") {
            return rest.trim().parse::<u64>().ok();
        }
    }
    None
}

/// Returns the Linux mount ID (`mnt_id`) of an already-opened file or directory descriptor
/// by reading `/proc/self/fdinfo/<fd>` via standard library I/O (zero `unsafe`).
///
/// Accepts a live [`std::fs::File`] handle. On Linux, returns `Some(mnt_id)` when
/// `/proc/self/fdinfo/<fd>` is readable and contains a `mnt_id:` entry, or `None` when
/// `/proc` is unavailable. On non-Linux hosts, always returns `None`.
pub fn fd_mount_id(file: &std::fs::File) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let raw_fd = file.as_raw_fd();
        let content = std::fs::read_to_string(format!("/proc/self/fdinfo/{raw_fd}")).ok()?;
        parse_fdinfo_mount_id(&content)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        None
    }
}

/// Resolves and opens an inspection source, permitting regular no-follow paths and verified
/// one-hop Hugging Face snapshot model leaf symlinks under [`NoMaterializeGuard`].
///
/// Accepts a caller-supplied path. Returns `(logical_path, physical_path, opened_file,
/// optional_snapshot_link_binding)` or [`PathReject`]. Regular non-symlink paths open via
/// root-to-leaf anchored `openat(O_DIRECTORY | O_NOFOLLOW)` on verified Linux/macOS targets
/// (or [`open_no_follow`] elsewhere); rejected symlinks are admitted only when they pass
/// [`resolve_hf_snapshot_leaf_symlink`].
fn resolve_and_open_source(
    path: &Path,
) -> Result<
    (
        PathBuf,
        PathBuf,
        std::fs::File,
        Option<HfSnapshotLinkBinding>,
    ),
    PathReject,
> {
    let _no_materialize = NoMaterializeGuard::enter().map_err(PathReject::Open)?;
    match resolve_no_symlink_path(path) {
        Ok(absolute) => {
            #[cfg(any(
                all(
                    target_os = "linux",
                    any(
                        target_arch = "arm",
                        target_arch = "aarch64",
                        target_arch = "x86",
                        target_arch = "x86_64"
                    )
                ),
                target_os = "macos"
            ))]
            let file = open_no_follow_anchored_reject(&absolute)?;
            #[cfg(not(any(
                all(
                    target_os = "linux",
                    any(
                        target_arch = "arm",
                        target_arch = "aarch64",
                        target_arch = "x86",
                        target_arch = "x86_64"
                    )
                ),
                target_os = "macos"
            )))]
            let file = open_no_follow(&absolute).map_err(PathReject::Open)?;
            Ok((absolute.clone(), absolute, file, None))
        }
        Err(PathReject::Symlink(sym_err)) => {
            let (snapshot_path, resolved_blob_path, raw_link_target, file) =
                resolve_hf_snapshot_leaf_symlink(path, sym_err)?;
            let binding = HfSnapshotLinkBinding {
                snapshot_path: snapshot_path.clone(),
                raw_link_target,
                resolved_blob_path: resolved_blob_path.clone(),
            };
            Ok((snapshot_path, resolved_blob_path, file, Some(binding)))
        }
        Err(other) => Err(other),
    }
}

/// Typed admission outcome for a Hugging Face snapshot model leaf symlink candidate so
/// directory inventory maps each distinct rejection cause without brittle string matching.
#[derive(Debug)]
pub enum HfLeafAdmission {
    /// Verified one-hop regular blob opened and pinned for zero-reopen inspection.
    Admitted(PinnedInspectSource),
    /// Entry is absent or does not match the confined Hugging Face snapshot symlink contract.
    NotCandidate,
    /// Target blob is a macOS `SF_DATALESS` cloud placeholder rejected without hydrating.
    DatalessPlaceholder,
    /// Snapshot directory, `blobs` directory, or target blob crosses a device or mount boundary.
    CrossMountOrDevice(String),
    /// Target blob is a chained symlink, non-regular entry, or drifted from the anchored handle.
    SymlinkOrNonRegular(String),
}

/// Evaluates and opens one Hugging Face snapshot model leaf symlink relative to an enumerated
/// anchored directory handle, returning a typed [`HfLeafAdmission`] outcome separating
/// dataless cloud placeholders, mount/device boundary crossings, and symlink/non-regular
/// rejections cleanly.
///
/// Accepts the caller's already-opened `anchored_dir` handle for `dir_path`, the candidate
/// `entry_name`, optional `expected_root_mnt_id` (Linux mount ID of the inventory root), and
/// optional `expected_root_dev` (`st_dev` of the inventory root). Returns `Ok(HfLeafAdmission)`
/// for every recognized admission or policy rejection, or `Err(std::io::Error)` on unexpected
/// OS failures (such as `NoMaterializeGuard::enter()` failure).
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
pub fn admit_hf_snapshot_leaf(
    anchored_dir: &std::fs::File,
    dir_path: &Path,
    entry_name: &std::ffi::OsStr,
    expected_root_mnt_id: Option<u64>,
    expected_root_dev: Option<u64>,
) -> std::io::Result<HfLeafAdmission> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    #[cfg(not(target_os = "linux"))]
    let _ = expected_root_mnt_id;

    let _no_materialize = NoMaterializeGuard::enter()?;

    if !is_single_safe_basename_bytes(entry_name.as_bytes())
        || !has_recognized_model_suffix(entry_name)
    {
        return Ok(HfLeafAdmission::NotCandidate);
    }

    let Ok(verified_parent) = resolve_no_symlink_path(dir_path) else {
        return Ok(HfLeafAdmission::NotCandidate);
    };
    let Some((repo_root, _rev_os)) = verified_hf_snapshot_repo_root(&verified_parent) else {
        return Ok(HfLeafAdmission::NotCandidate);
    };

    let pinned = match pin_companion_dir(&verified_parent) {
        Ok(pinned) => pinned,
        Err(err) if err.kind() == std::io::ErrorKind::InvalidInput => {
            let msg = err.to_string();
            if msg.contains("cross-device") {
                return Ok(HfLeafAdmission::CrossMountOrDevice(msg));
            }
            return Ok(HfLeafAdmission::SymlinkOrNonRegular(msg));
        }
        Err(err) => return Err(err),
    };
    let Some(ref repo_fd) = pinned.hf_repo_fd else {
        return Ok(HfLeafAdmission::NotCandidate);
    };

    // Confirm the pinned revision directory inode matches the caller's enumerated anchored handle.
    let rev_meta = pinned.parent_fd.metadata()?;
    let anchored_meta = anchored_dir.metadata()?;
    if rev_meta.dev() != anchored_meta.dev() || rev_meta.ino() != anchored_meta.ino() {
        return Ok(HfLeafAdmission::SymlinkOrNonRegular(
            "Hugging Face snapshot directory changed relative to anchored directory".into(),
        ));
    }

    let expected_dev = expected_root_dev.unwrap_or(pinned.parent_dev);
    if pinned.parent_dev != expected_dev {
        return Ok(HfLeafAdmission::CrossMountOrDevice(
            "Hugging Face snapshot directory crosses filesystem device boundary".into(),
        ));
    }
    #[cfg(target_os = "linux")]
    if let Some(expected_mnt) = expected_root_mnt_id
        && fd_mount_id(&pinned.parent_fd) != Some(expected_mnt)
    {
        return Ok(HfLeafAdmission::CrossMountOrDevice(
            "Hugging Face snapshot directory crosses mount boundary".into(),
        ));
    }

    let raw_target_os = match readlinkat_component(&pinned.parent_fd, entry_name) {
        Ok(target) => target,
        // ENOENT or EINVAL (non-symlink entry) -> not a snapshot symlink candidate.
        Err(err)
            if err.kind() == std::io::ErrorKind::NotFound || err.raw_os_error() == Some(22) =>
        {
            return Ok(HfLeafAdmission::NotCandidate);
        }
        Err(err) => return Err(err),
    };
    let Some(blob_name_os) = parse_canonical_hf_blob_link_target(&raw_target_os) else {
        return Ok(HfLeafAdmission::NotCandidate);
    };

    let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    let blobs_fd = match openat_component(repo_fd, OsStr::new("blobs"), dir_flags) {
        Ok(fd) => fd,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(HfLeafAdmission::NotCandidate);
        }
        Err(err) if err.raw_os_error() == Some(ELOOP_ERRNO) => {
            return Ok(HfLeafAdmission::SymlinkOrNonRegular(
                "Hugging Face blobs directory is a symbolic link".into(),
            ));
        }
        Err(err) => return Err(err),
    };
    if blobs_fd.metadata()?.dev() != expected_dev {
        return Ok(HfLeafAdmission::CrossMountOrDevice(
            "cross-device Hugging Face blobs directory rejected".into(),
        ));
    }
    #[cfg(target_os = "linux")]
    if let Some(expected_mnt) = expected_root_mnt_id
        && fd_mount_id(&blobs_fd) != Some(expected_mnt)
    {
        return Ok(HfLeafAdmission::CrossMountOrDevice(
            "Hugging Face blobs directory crosses mount boundary".into(),
        ));
    }

    let file_flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;

    #[cfg(target_os = "macos")]
    let (blob_file, opened_meta) = {
        let Some(pre) = stat_entry_at(&blobs_fd, &blob_name_os)? else {
            return Ok(HfLeafAdmission::NotCandidate);
        };
        if pre.is_dataless {
            return Ok(HfLeafAdmission::DatalessPlaceholder);
        }
        if pre.dev != expected_dev {
            return Ok(HfLeafAdmission::CrossMountOrDevice(
                "Hugging Face snapshot blob crosses filesystem device boundary".into(),
            ));
        }
        if !pre.is_file {
            return Ok(HfLeafAdmission::SymlinkOrNonRegular(
                "Hugging Face snapshot blob is a symbolic link or non-regular file".into(),
            ));
        }
        let blob_file = match openat_component(&blobs_fd, &blob_name_os, file_flags) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(HfLeafAdmission::NotCandidate);
            }
            Err(e) if e.raw_os_error() == Some(ELOOP_ERRNO) => {
                return Ok(HfLeafAdmission::SymlinkOrNonRegular(
                    "multi-hop Hugging Face blob symbolic link rejected".into(),
                ));
            }
            Err(e) => return Err(e),
        };
        if is_dataless_descriptor(&blob_file)? {
            return Ok(HfLeafAdmission::DatalessPlaceholder);
        }
        let opened_meta = blob_file.metadata()?;
        if opened_meta.dev() != pre.dev {
            return Ok(HfLeafAdmission::CrossMountOrDevice(
                "Hugging Face snapshot blob crossed filesystem device during open".into(),
            ));
        }
        if !opened_meta.is_file() || opened_meta.ino() != pre.ino {
            return Ok(HfLeafAdmission::SymlinkOrNonRegular(
                "Hugging Face snapshot blob changed to non-regular or different inode during open"
                    .into(),
            ));
        }
        (blob_file, opened_meta)
    };

    #[cfg(target_os = "linux")]
    let (blob_file, opened_meta) = {
        let blob_file = match openat_component(&blobs_fd, &blob_name_os, file_flags) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(HfLeafAdmission::NotCandidate);
            }
            Err(e) if e.raw_os_error() == Some(ELOOP_ERRNO) => {
                return Ok(HfLeafAdmission::SymlinkOrNonRegular(
                    "multi-hop Hugging Face blob symbolic link rejected".into(),
                ));
            }
            Err(e) => return Err(e),
        };
        let opened_meta = blob_file.metadata()?;
        if !opened_meta.is_file() {
            return Ok(HfLeafAdmission::SymlinkOrNonRegular(
                "Hugging Face snapshot blob is not a regular file".into(),
            ));
        }
        if opened_meta.dev() != expected_dev {
            return Ok(HfLeafAdmission::CrossMountOrDevice(
                "Hugging Face snapshot blob crosses filesystem device boundary".into(),
            ));
        }
        if let Some(expected_mnt) = expected_root_mnt_id
            && fd_mount_id(&blob_file) != Some(expected_mnt)
        {
            return Ok(HfLeafAdmission::CrossMountOrDevice(
                "Hugging Face snapshot blob crosses mount boundary".into(),
            ));
        }
        (blob_file, opened_meta)
    };

    let snapshot_path = verified_parent.join(entry_name);
    let resolved_blob_path = repo_root.join("blobs").join(&blob_name_os);
    let binding = HfSnapshotLinkBinding {
        snapshot_path: snapshot_path.clone(),
        raw_link_target: PathBuf::from(raw_target_os),
        resolved_blob_path,
    };

    Ok(HfLeafAdmission::Admitted(PinnedInspectSource {
        path: snapshot_path,
        file: blob_file,
        file_len: opened_meta.len(),
        initial_identity: Some(file_stat_identity(&opened_meta)),
        snapshot_link_binding: Some(binding),
    }))
}

/// Fail-closed fallback for [`admit_hf_snapshot_leaf`] on targets without verified
/// descriptor-relative `openat`/`readlinkat` constants.
///
/// Accepts directory/entry parameters and always returns `Ok(HfLeafAdmission::NotCandidate)`
/// without opening any file.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
)))]
pub fn admit_hf_snapshot_leaf(
    _anchored_dir: &std::fs::File,
    _dir_path: &Path,
    _entry_name: &std::ffi::OsStr,
    _expected_root_mnt_id: Option<u64>,
    _expected_root_dev: Option<u64>,
) -> std::io::Result<HfLeafAdmission> {
    Ok(HfLeafAdmission::NotCandidate)
}

/// Admits and opens one Hugging Face snapshot model leaf symlink relative to an enumerated
/// anchored directory handle, delegating directly to [`admit_hf_snapshot_leaf`].
///
/// Accepts the caller's already-opened `anchored_dir` handle for `dir_path`, the candidate
/// `entry_name`, optional `expected_root_mnt_id`, and optional `expected_root_dev`. Returns:
/// - `Ok(Some(PinnedInspectSource))` when admitted;
/// - `Ok(None)` when the entry is absent or not an HF snapshot model symlink candidate;
/// - `Err(InvalidInput | ...)` with distinct non-conflated messages for dataless placeholders,
///   cross-mount/device rejections, and symlink/non-regular rejections.
pub fn open_admitted_hf_snapshot_leaf(
    anchored_dir: &std::fs::File,
    dir_path: &Path,
    entry_name: &std::ffi::OsStr,
    expected_root_mnt_id: Option<u64>,
    expected_root_dev: Option<u64>,
) -> std::io::Result<Option<PinnedInspectSource>> {
    match admit_hf_snapshot_leaf(
        anchored_dir,
        dir_path,
        entry_name,
        expected_root_mnt_id,
        expected_root_dev,
    )? {
        HfLeafAdmission::Admitted(source) => Ok(Some(source)),
        HfLeafAdmission::NotCandidate => Ok(None),
        HfLeafAdmission::DatalessPlaceholder => Err(dataless_placeholder_error()),
        HfLeafAdmission::CrossMountOrDevice(msg) | HfLeafAdmission::SymlinkOrNonRegular(msg) => {
            Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))
        }
    }
}

/// Verified one-hop Hugging Face `models--<org>--<repo>/snapshots/<rev>/<model>` leaf symlink
/// pinned to its same-device repo-local regular blob file for downstream inventory admission.
#[derive(Debug)]
pub struct PinnedHfSnapshotLeaf {
    /// Logical snapshot path (`.../models--<org>--<repo>/snapshots/<rev>/<name>`).
    pub logical_path: PathBuf,
    /// Resolved repo-local regular blob path (`.../models--<org>--<repo>/blobs/<blob>`).
    pub blob_path: PathBuf,
    /// Opened read-only handle pinned to the verified regular blob inode.
    pub file: std::fs::File,
}

/// Resolves the canonical repo-local blob path of a Hugging Face snapshot model leaf symlink
/// without opening the target blob file.
///
/// Accepts a candidate snapshot path. On verified Linux (`arm`, `aarch64`, `x86`, `x86_64`)
/// and macOS targets, verifies the non-symlink ancestor chain ends at
/// `.../models--<org>--<repo>/snapshots/<rev>`, confirms the leaf carries a recognized model
/// suffix (`.safetensors`, `.gguf`, `.onnx`), walks `repo_root -> snapshots -> <rev>` via
/// `openat(O_DIRECTORY | O_NOFOLLOW)`, reads the leaf via `readlinkat`, and validates the exact
/// raw byte spelling `../../blobs/<blob>`. Returns `Some(repo_root/blobs/<blob>)` when valid,
/// or `None` on any non-matching layout, escaping/multi-hop spelling, or unsupported target.
/// Opens zero regular files so callers can run mount-ID and cloud-placeholder checks first.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
pub fn resolve_hf_snapshot_leaf_blob_path(path: &Path) -> Option<PathBuf> {
    use std::ffi::OsStr;

    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let Component::Normal(leaf_os) = supplied.components().next_back()? else {
        return None;
    };
    if !has_recognized_model_suffix(leaf_os) {
        return None;
    }
    let parent_raw = supplied.parent()?;
    let verified_parent = resolve_no_symlink_path(parent_raw).ok()?;
    let (repo_root, rev_os) = verified_hf_snapshot_repo_root(&verified_parent)?;

    let dir_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    let repo_fd = open_dir_pinned_from_root(&repo_root).ok()?;
    let snapshots_fd = openat_component(&repo_fd, OsStr::new("snapshots"), dir_flags).ok()?;
    let rev_fd = openat_component(&snapshots_fd, &rev_os, dir_flags).ok()?;
    let raw_target_os = readlinkat_component(&rev_fd, leaf_os).ok()?;
    let blob_name_os = parse_canonical_hf_blob_link_target(&raw_target_os)?;
    Some(repo_root.join("blobs").join(blob_name_os))
}

/// Fail-closed fallback for [`resolve_hf_snapshot_leaf_blob_path`] on targets without verified
/// descriptor-relative `openat`/`readlinkat` constants.
///
/// Accepts a candidate snapshot path. Always returns `None`. Performs no I/O.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
)))]
pub fn resolve_hf_snapshot_leaf_blob_path(_path: &Path) -> Option<PathBuf> {
    None
}

/// Opens a verified one-hop Hugging Face snapshot model leaf symlink using root-to-leaf
/// `openat(O_DIRECTORY | O_NOFOLLOW)` and `readlinkat` confinement on matching `st_dev`.
///
/// Accepts a candidate snapshot path (`.../models--<org>--<repo>/snapshots/<rev>/<model>`).
/// Returns [`PinnedHfSnapshotLeaf`] when the leaf resolves in one hop to a same-device regular
/// file inside `.../models--<org>--<repo>/blobs/<blob>`, or a [`std::io::Error`] when
/// rejected (arbitrary symlinks, non-model suffixes, multi-hop Xet links, cross-device targets,
/// non-regular files, or unsupported targets).
pub fn open_hf_snapshot_leaf(path: &Path) -> std::io::Result<PinnedHfSnapshotLeaf> {
    let sym_err = std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "symbolic link does not match confined Hugging Face snapshot model leaf",
    );
    let (logical_path, blob_path, _raw_target, file) =
        resolve_hf_snapshot_leaf_symlink(path, sym_err).map_err(PathReject::into_io)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Hugging Face snapshot blob target is not a regular file",
        ));
    }
    Ok(PinnedHfSnapshotLeaf {
        logical_path,
        blob_path,
        file,
    })
}

/// Opens a validated regular file or verified one-hop Hugging Face snapshot model leaf symlink read-only.
///
/// Accepts a caller-supplied path. Returns [`ResolvedInspectSource`] with logical
/// path, physical blob path, opened regular [`std::fs::File`], byte length, and
/// optional [`HfSnapshotLinkBinding`]. Non-regular files, arbitrary symlinks, multi-hop
/// Xet links, and I/O errors return [`std::io::Error`].
#[allow(dead_code)]
pub(crate) fn open_inspect_source(path: &Path) -> std::io::Result<ResolvedInspectSource> {
    let (logical_path, physical_path, file, snapshot_link_binding) =
        resolve_and_open_source(path).map_err(PathReject::into_io)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "input is not a regular file",
        ));
    }
    Ok(ResolvedInspectSource {
        logical_path,
        physical_path,
        file,
        file_len: metadata.len(),
        snapshot_link_binding,
    })
}

/// Verifies a recorded [`HfSnapshotLinkBinding`] by re-walking the root-to-leaf single-repo
/// directory chain and performing an anchored metadata-only `stat_entry_at` check (zero
/// file/blob read-reopens) on verified Linux/macOS targets.
///
/// Accepts an [`HfSnapshotLinkBinding`] and expected [`FileStatIdentity`]. Returns `true`
/// only when the single-handle `pin_companion_dir` walk succeeds, `readlinkat` matches
/// `binding.raw_link_target` byte-for-byte, the resolved blob path matches, and metadata-only
/// [`stat_entry_at`] on `blobs/<blob>` describes a same-device regular file matching `expected`.
/// Returns `false` on any change, error, or unsupported platform.
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
))]
fn verify_hf_binding_pinned(binding: &HfSnapshotLinkBinding, expected: &FileStatIdentity) -> bool {
    let Some(parent) = binding.snapshot_path.parent() else {
        return false;
    };
    let Some(leaf_os) = binding.snapshot_path.file_name() else {
        return false;
    };
    let Some((repo_root, _rev_os)) = verified_hf_snapshot_repo_root(parent) else {
        return false;
    };
    let Ok(pinned) = pin_companion_dir(parent) else {
        return false;
    };
    let Some(ref repo_fd) = pinned.hf_repo_fd else {
        return false;
    };
    let Ok(raw_target_os) = readlinkat_component(&pinned.parent_fd, leaf_os) else {
        return false;
    };
    let Some(blob_name_os) = parse_canonical_hf_blob_link_target(&raw_target_os) else {
        return false;
    };
    if Path::new(&raw_target_os) != binding.raw_link_target
        || repo_root.join("blobs").join(&blob_name_os) != binding.resolved_blob_path
    {
        return false;
    }
    let Ok(blobs_fd) = open_hf_blobs_from_pinned_repo(repo_fd, pinned.parent_dev) else {
        return false;
    };
    let Ok(Some(blob_meta)) = stat_entry_at(&blobs_fd, &blob_name_os) else {
        return false;
    };
    blob_meta.is_file
        && blob_meta.dev == pinned.parent_dev
        && blob_meta.file_stat_identity() == *expected
}

/// Non-Linux/macOS stub for [`verify_hf_binding_pinned`] (never reached since HF links are rejected).
///
/// Accepts binding and expected identity. Always returns `false`. Performs no I/O.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64"
        )
    ),
    target_os = "macos"
)))]
fn verify_hf_binding_pinned(
    _binding: &HfSnapshotLinkBinding,
    _expected: &FileStatIdentity,
) -> bool {
    false
}

/// Checks whether the physical regular file path and any Hugging Face snapshot link binding still match `expected`.
///
/// Accepts the physical file path, optional [`HfSnapshotLinkBinding`], and expected
/// [`FileStatIdentity`]. For Hugging Face snapshot links, re-walks the root-to-leaf
/// `openat` + `readlinkat` chain via [`verify_hf_binding_pinned`]; for ordinary files on
/// verified Linux/macOS targets, probes via root-to-leaf `open_dir_pinned_from_root` +
/// [`stat_entry_at`] (falling back to `symlink_metadata` elsewhere). Returns `false` on
/// any mismatch or I/O error.
fn path_and_binding_match(
    physical_path: &Path,
    binding: Option<&HfSnapshotLinkBinding>,
    expected: &FileStatIdentity,
) -> bool {
    if let Some(binding) = binding {
        return verify_hf_binding_pinned(binding, expected);
    }
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    ))]
    if let (Some(parent), Some(leaf)) = (physical_path.parent(), physical_path.file_name())
        && physical_path.is_absolute()
    {
        return open_dir_pinned_from_root(parent)
            .ok()
            .and_then(|dir_fd| stat_entry_at(&dir_fd, leaf).ok().flatten())
            .filter(|metadata| metadata.is_file)
            .is_some_and(|metadata| metadata.file_stat_identity() == *expected);
    }
    std::fs::symlink_metadata(physical_path)
        .ok()
        .filter(|metadata| metadata.is_file())
        .is_some_and(|metadata| file_stat_identity(&metadata) == *expected)
}

/// Verifies that `path` (and an optional pinned file handle) still resolves to the exact
/// identity recorded in `expected`, including any Hugging Face snapshot leaf-symlink binding,
/// using metadata-only anchored probes (never reopening regular files or blobs for reading).
///
/// Accepts a validated logical path, an optional pinned [`std::fs::File`] handle,
/// and the initial [`IdentityObservation`] captured during hashing. For ordinary
/// files, re-verifies pinned-handle metadata, no-symlink path resolution, and anchored
/// metadata-only [`path_and_binding_match`]. For Hugging Face snapshot links, re-walks
/// the single-repo directory chain via [`verify_hf_binding_pinned`] with metadata-only
/// [`stat_entry_at`]. Returns `false` on any swap, mutation, symlink change, or I/O error.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn verify_unchanged_after_read(
    path: &Path,
    pinned_file: Option<&std::fs::File>,
    expected: &IdentityObservation,
) -> bool {
    if let Some(pinned) = pinned_file {
        let Ok(pinned_meta) = pinned.metadata() else {
            return false;
        };
        if !pinned_meta.is_file() || file_stat_identity(&pinned_meta) != expected.stat {
            return false;
        }
    }
    if let Some(binding) = &expected.snapshot_link_binding {
        return verify_hf_binding_pinned(binding, &expected.stat);
    }
    let Ok(validated) = resolve_no_symlink_path(path) else {
        return false;
    };
    path_and_binding_match(&validated, None, &expected.stat)
}

/// Verifies that `path` still resolves to the exact regular-file (or verified HF snapshot
/// leaf-symlink) identity recorded in `expected`.
///
/// Accepts a validated path and the initial [`IdentityObservation`] captured
/// during hashing. Delegates to [`verify_unchanged_after_read`] without a pinned
/// handle. Returns `false` on any symlink, open, metadata, target-binding, or
/// identity mismatch.
#[cfg(test)]
pub(crate) fn verify_identity(path: &Path, expected: &IdentityObservation) -> bool {
    verify_unchanged_after_read(path, None, expected)
}

/// Computes the ordered head, middle, and tail window offsets for sampled hashing.
///
/// Accepts the observed byte length of a regular file that is at least
/// `3 * SAMPLED_WINDOW_BYTES`. Returns `[0, (bytes - 1 MiB) / 2, bytes - 1 MiB]`
/// so the three 1 MiB windows never overlap. Performs no I/O and cannot fail
/// when the minimum length precondition holds.
fn sampled_window_offsets(bytes: u64) -> [u64; 3] {
    let tail = bytes - SAMPLED_WINDOW_BYTES;
    let middle = tail / 2;
    [0, middle, tail]
}

/// Streams a full SHA-256 digest through a bounded 64 KiB read buffer.
///
/// Accepts any readable source positioned at byte zero. Returns the
/// updated SHA-256 hasher, total bytes read, and any I/O error encountered.
/// Read errors stop streaming immediately and return the partial byte count.
fn stream_full_sha256<R: Read>(reader: &mut R) -> (Sha256, u64, Option<std::io::Error>) {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; HASH_BUFFER_SIZE];
    let mut total = 0_u64;
    let mut read_error = None;
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                hasher.update(&buffer[..count]);
                total = total.saturating_add(count as u64);
            }
            Err(error) => {
                read_error = Some(error);
                break;
            }
        }
    }
    (hasher, total, read_error)
}

/// Streams a domain-separated `glassbox-sampled-sha256/v1` fingerprint through a
/// bounded 64 KiB buffer.
///
/// Accepts a seekable readable source and its observed byte length (which must
/// be at least `3 * SAMPLED_WINDOW_BYTES`). Feeds the ASCII scheme tag, a single
/// `0x00` separator, the big-endian byte length, and the three 1 MiB head/middle/tail
/// windows prefixed by big-endian offset and length. Returns the updated hasher,
/// total bytes read, and any seek or read error encountered.
fn stream_sampled_sha256<R: Read + Seek>(
    reader: &mut R,
    bytes: u64,
) -> (Sha256, u64, Option<std::io::Error>) {
    let mut hasher = Sha256::new();
    hasher.update(SAMPLED_FINGERPRINT_SCHEME.as_bytes());
    hasher.update([0x00_u8]);
    hasher.update(bytes.to_be_bytes());
    let mut buffer = [0_u8; HASH_BUFFER_SIZE];
    let mut total = 0_u64;
    for offset in sampled_window_offsets(bytes) {
        hasher.update(offset.to_be_bytes());
        hasher.update(SAMPLED_WINDOW_BYTES.to_be_bytes());
        if let Err(error) = reader.seek(SeekFrom::Start(offset)) {
            return (hasher, total, Some(error));
        }
        let mut remaining = SAMPLED_WINDOW_BYTES;
        while remaining > 0 {
            let chunk = (remaining as usize).min(HASH_BUFFER_SIZE);
            match reader.read_exact(&mut buffer[..chunk]) {
                Ok(()) => {
                    hasher.update(&buffer[..chunk]);
                    total = total.saturating_add(chunk as u64);
                    remaining -= chunk as u64;
                }
                Err(error) => {
                    return (hasher, total, Some(error));
                }
            }
        }
    }
    (hasher, total, None)
}

/// Computes a full SHA-256 or sampled `glassbox-sampled-sha256/v1` digest directly on
/// borrowed bytes using the exact same policy and windowing as [`hash_file_with_policy`].
///
/// Accepts borrowed `bytes` and an explicit [`HashPolicy`]. Returns `(DigestReport, Vec<Diagnostic>)`
/// with full SHA-256 at or below [`DEFAULT_FULL_HASH_MAX_BYTES`] (or under [`HashPolicy::Full`])
/// and the domain-separated sampled fingerprint above threshold. Performs no filesystem I/O.
pub fn hash_bytes_with_policy(bytes: &[u8], policy: HashPolicy) -> (DigestReport, Vec<Diagnostic>) {
    hash_bytes_with_policy_and_threshold(bytes, policy, DEFAULT_FULL_HASH_MAX_BYTES)
}

/// Computes a full or sampled digest over borrowed bytes with an explicit full-hash byte threshold.
pub(crate) fn hash_bytes_with_policy_and_threshold(
    bytes: &[u8],
    policy: HashPolicy,
    full_hash_max_bytes: u64,
) -> (DigestReport, Vec<Diagnostic>) {
    let len = bytes.len() as u64;
    let sampled = policy == HashPolicy::SampledAboveThreshold
        && len > full_hash_max_bytes
        && len >= 3 * SAMPLED_WINDOW_BYTES;
    let mut cursor = std::io::Cursor::new(bytes);
    let (hasher, total, _read_error) = if sampled {
        stream_sampled_sha256(&mut cursor, len)
    } else {
        stream_full_sha256(&mut cursor)
    };
    let mut digest = DigestReport {
        algorithm: crate::reports::DigestAlgorithm::Sha256,
        digest: None,
        fingerprint: None,
        bytes_hashed: QualifiedCount {
            unit: NativeUnit::Byte,
            value: Some(total),
            source: FactSource::ByteScan,
            completeness: if sampled {
                Completeness::Partial
            } else {
                Completeness::Exact
            },
        },
        consistency: ConsistencyStatus::Consistent,
        source_identity: ConsistencyStatus::Consistent,
        snapshot_guarantee: SnapshotGuarantee::NotImmutable,
    };
    let mut diagnostics = Vec::new();
    if sampled {
        digest.fingerprint = Some(SampledFingerprint {
            scheme: SAMPLED_FINGERPRINT_SCHEME.to_owned(),
            value: format!("{:x}", hasher.finalize()),
        });
        diagnostics.push(diagnostic(
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Info,
            "fingerprint_sampled",
            "sampled fingerprint computed above full-hash byte threshold",
        ));
    } else {
        digest.digest = Some(format!("{:x}", hasher.finalize()));
    }
    (digest, diagnostics)
}

/// Hashes a regular file under [`HashPolicy::SampledAboveThreshold`] and rechecks
/// handle and path identity.
///
/// Accepts a regular-file path. Returns source identity, either a full SHA-256
/// digest (at or below [`DEFAULT_FULL_HASH_MAX_BYTES`]) or a sampled
/// `glassbox-sampled-sha256/v1` fingerprint (above threshold), diagnostics, and
/// whether metadata reading can proceed. Open/read/metadata failures and detected
/// identity, length, modification, or path replacement withhold both digest and
/// fingerprint; these checks do not create an immutable snapshot against
/// adversarial concurrent writes.
pub fn hash_file(path: &Path) -> HashOutcome {
    hash_file_with_policy(path, HashPolicy::SampledAboveThreshold)
}

/// Hashes a regular file under an explicit [`HashPolicy`] and rechecks handle
/// and path identity.
///
/// Accepts a regular-file path and [`HashPolicy`]. Returns source identity,
/// digest or sampled fingerprint facts, diagnostics, and whether metadata
/// reading can proceed. Under [`HashPolicy::Full`], every file streams a full
/// SHA-256 digest regardless of byte length; open/read/metadata failures and
/// concurrent source changes withhold both digest and fingerprint.
pub fn hash_file_with_policy(path: &Path, policy: HashPolicy) -> HashOutcome {
    hash_file_with_policy_and_threshold(path, policy, DEFAULT_FULL_HASH_MAX_BYTES)
}

/// Hashes a regular file using an explicit [`HashPolicy`] and byte threshold.
///
/// Accepts a regular-file path, [`HashPolicy`], and maximum byte length eligible
/// for full SHA-256 under [`HashPolicy::SampledAboveThreshold`]. Files smaller
/// than `3 * SAMPLED_WINDOW_BYTES` always fall back to full SHA-256 so sampled
/// windows never overlap. Returns the ordinary [`HashOutcome`] with the same
/// failure and mutation withholding behavior as [`hash_file_with_policy`].
pub(crate) fn hash_file_with_policy_and_threshold(
    path: &Path,
    policy: HashPolicy,
    full_hash_max_bytes: u64,
) -> HashOutcome {
    hash_file_with_recheck(path, policy, full_hash_max_bytes, || {})
}

/// Runs hashing with one deterministic pre-recheck callback for mutation tests.
///
/// Accepts a source path, [`HashPolicy`], full-hash byte threshold, and a
/// closure invoked after reading and before the final identity observations.
/// Returns the ordinary hash outcome. All production I/O failures and mutation
/// outcomes match [`hash_file_with_policy`]; the callback cannot fail.
fn hash_file_with_recheck(
    path: &Path,
    policy: HashPolicy,
    full_hash_max_bytes: u64,
    before_recheck: impl FnOnce(),
) -> HashOutcome {
    hash_file_with_hooks(path, policy, full_hash_max_bytes, || {}, before_recheck)
}

/// Hashes an already-admitted [`PinnedInspectSource`] under an explicit [`HashPolicy`]
/// without ever reopening its logical path.
///
/// Accepts a [`PinnedInspectSource`] (for example from [`PinnedInspectSource::from_admitted_file`]
/// or [`open_admitted_hf_snapshot_leaf`]) and [`HashPolicy`]. Verifies any admission-captured
/// stat identity and original [`HfSnapshotLinkBinding`] before and after streaming directly
/// from `source.file`, rewinds `source.file` to byte offset `0`, and returns [`HashOutcome`]
/// retaining `pinned_file` (even on rewind failure, where `input_valid = false`,
/// `rewind_failed = true`, and digests are withheld) plus the original `snapshot_link_binding`.
pub fn hash_pinned_source_with_policy(
    source: PinnedInspectSource,
    policy: HashPolicy,
) -> HashOutcome {
    hash_pinned_source_with_threshold(source, policy, DEFAULT_FULL_HASH_MAX_BYTES)
}

/// Hashes an already-admitted [`PinnedInspectSource`] with an explicit [`HashPolicy`]
/// and full-hash byte threshold.
///
/// Accepts a [`PinnedInspectSource`], [`HashPolicy`], and full-hash byte threshold.
/// Delegates to [`hash_opened_handle_with_hooks`] without reopening `source.path`.
pub(crate) fn hash_pinned_source_with_threshold(
    source: PinnedInspectSource,
    policy: HashPolicy,
    full_hash_max_bytes: u64,
) -> HashOutcome {
    let logical_path = source.path;
    let physical_path = source
        .snapshot_link_binding
        .as_ref()
        .map(|binding| binding.resolved_blob_path.clone())
        .unwrap_or_else(|| logical_path.clone());
    hash_opened_handle_with_hooks(
        logical_path,
        physical_path,
        source.file,
        source.initial_identity,
        source.snapshot_link_binding,
        policy,
        full_hash_max_bytes,
        || {},
        || {},
        |file| file.seek(SeekFrom::Start(0)),
    )
}

/// Runs hashing with deterministic pre-read and pre-recheck callbacks for mutation tests.
///
/// Accepts a source path, [`HashPolicy`], full-hash byte threshold, a pre-read
/// closure invoked after capturing initial handle/path metadata, and a
/// pre-recheck closure invoked after reading and before final identity checks.
/// Returns the ordinary hash outcome. In production callers both closures are
/// no-ops; full-hash length disagreement with `before.length` is treated as
/// source change and withholds any digest.
fn hash_file_with_hooks(
    path: &Path,
    policy: HashPolicy,
    full_hash_max_bytes: u64,
    before_read: impl FnOnce(),
    before_recheck: impl FnOnce(),
) -> HashOutcome {
    let identity = SourceIdentity {
        path: absolute_lexical(path).unwrap_or_else(|_| path.to_path_buf()),
        ..SourceIdentity::default()
    };
    let digest = DigestReport::default();
    let mut diagnostics = Vec::new();
    let (logical_path, physical_path, file, snapshot_binding) = match resolve_and_open_source(path)
    {
        Ok(resolved) => resolved,
        Err(PathReject::Path(error)) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "input_path_failed",
                error,
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: None,
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
        Err(PathReject::Symlink(error)) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "input_symlink_rejected",
                error,
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: None,
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
        Err(PathReject::Open(error)) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "input_open_failed",
                error,
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: None,
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
    };
    hash_opened_handle_with_hooks(
        logical_path,
        physical_path,
        file,
        None,
        snapshot_binding,
        policy,
        full_hash_max_bytes,
        before_read,
        before_recheck,
        |file| file.seek(SeekFrom::Start(0)),
    )
}

/// Core opened-handle hashing engine shared by pathname-opened and pre-admitted pinned sources.
///
/// Accepts the logical path, physical path, opened [`std::fs::File`], optional admission
/// [`FileStatIdentity`], optional [`HfSnapshotLinkBinding`], [`HashPolicy`], full-hash byte
/// threshold, test hooks (`before_read`, `before_recheck`), and a post-hash `rewind` hook.
/// Streams directly from `file`, verifies handle + path/link binding before and after reading,
/// and ALWAYS retains `pinned_file` when an open regular handle was acquired — failing closed
/// (`input_valid = false`, `rewind_failed = true`, digest withheld, `"source_rewind_failed"`
/// diagnostic) if rewinding to byte offset `0` fails.
#[allow(clippy::too_many_arguments)]
fn hash_opened_handle_with_hooks(
    logical_path: PathBuf,
    physical_path: PathBuf,
    mut file: std::fs::File,
    admitted_identity: Option<FileStatIdentity>,
    snapshot_binding: Option<HfSnapshotLinkBinding>,
    policy: HashPolicy,
    full_hash_max_bytes: u64,
    before_read: impl FnOnce(),
    before_recheck: impl FnOnce(),
    rewind: impl FnOnce(&mut std::fs::File) -> std::io::Result<u64>,
) -> HashOutcome {
    let mut identity = SourceIdentity {
        path: logical_path,
        ..SourceIdentity::default()
    };
    let mut digest = DigestReport::default();
    let mut diagnostics = Vec::new();
    let _no_materialize = match NoMaterializeGuard::enter() {
        Ok(guard) => guard,
        Err(error) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "no_materialize_guard_failed",
                format!("failed to enter macOS no-materialize guard: {error}"),
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: Some(file),
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
    };
    match is_dataless_descriptor(&file) {
        Ok(true) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "input_open_failed",
                dataless_placeholder_error(),
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: Some(file),
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
        Err(error) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "input_metadata_failed",
                error,
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: Some(file),
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
        Ok(false) => {}
    }
    let before_metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => {
            diagnostics.push(diagnostic(
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "input_metadata_failed",
                error,
            ));
            return HashOutcome {
                identity,
                digest,
                diagnostics,
                input_valid: false,
                observation: None,
                pinned_file: Some(file),
                snapshot_link_binding: None,
                rewind_failed: false,
            };
        }
    };
    if !before_metadata.is_file() {
        diagnostics.push(diagnostic(
            DiagnosticStage::Input,
            DiagnosticSeverity::Error,
            "input_not_regular_file",
            "input is not a regular file",
        ));
        return HashOutcome {
            identity,
            digest,
            diagnostics,
            input_valid: false,
            observation: None,
            pinned_file: None,
            snapshot_link_binding: None,
            rewind_failed: false,
        };
    }
    let before_stat = file_stat_identity(&before_metadata);
    let admission_matches = admitted_identity
        .as_ref()
        .is_none_or(|admitted| *admitted == before_stat);
    let before = &before_stat.base;
    identity.byte_size = Some(before.length);
    identity.opaque_file_id = opaque_id(before);
    let initial_path_matches =
        path_and_binding_match(&physical_path, snapshot_binding.as_ref(), &before_stat);
    if !admission_matches || !initial_path_matches {
        identity.consistency = ConsistencyStatus::SourceChanged;
        digest.source_identity = ConsistencyStatus::SourceChanged;
        digest.bytes_hashed = QualifiedCount {
            unit: NativeUnit::Byte,
            value: Some(0),
            source: FactSource::ByteScan,
            completeness: Completeness::Partial,
        };
        digest.consistency = ConsistencyStatus::Unavailable;
        digest.snapshot_guarantee = SnapshotGuarantee::NotImmutable;
        diagnostics.push(diagnostic(
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Error,
            "source_changed_before_hash",
            "admitted source identity or link binding changed before hashing; read aborted and digest withheld",
        ));
        let snapshot_link_binding = snapshot_binding.as_ref().map(|binding| {
            (
                binding.snapshot_path.clone(),
                binding.raw_link_target.clone(),
            )
        });
        let before_identity = IdentityObservation {
            stat: before_stat,
            snapshot_link_binding: snapshot_binding,
        };
        return HashOutcome {
            identity,
            digest,
            diagnostics,
            input_valid: false,
            observation: Some(before_identity),
            pinned_file: Some(file),
            snapshot_link_binding,
            rewind_failed: false,
        };
    }
    let sampled = policy == HashPolicy::SampledAboveThreshold
        && before.length > full_hash_max_bytes
        && before.length >= 3 * SAMPLED_WINDOW_BYTES;
    before_read();
    let pre_seek_error = if sampled {
        None
    } else {
        file.seek(SeekFrom::Start(0)).err()
    };
    let (hasher, total, read_error) = if let Some(err) = pre_seek_error {
        (Sha256::new(), 0, Some(err))
    } else if sampled {
        stream_sampled_sha256(&mut file, before.length)
    } else {
        stream_full_sha256(&mut file)
    };
    before_recheck();
    let after = file
        .metadata()
        .map(|metadata| file_stat_identity(&metadata))
        .ok();
    let recheck_failed = after.is_none();
    let path_matches =
        path_and_binding_match(&physical_path, snapshot_binding.as_ref(), &before_stat);
    let length_mismatch = !sampled && read_error.is_none() && total != before.length;
    let changed = !admission_matches
        || !initial_path_matches
        || after.as_ref() != Some(&before_stat)
        || !path_matches
        || length_mismatch;
    identity.consistency = if changed {
        ConsistencyStatus::SourceChanged
    } else {
        ConsistencyStatus::Consistent
    };
    digest.source_identity = identity.consistency;
    digest.bytes_hashed = QualifiedCount {
        unit: NativeUnit::Byte,
        value: Some(total),
        source: FactSource::ByteScan,
        completeness: if read_error.is_some() || sampled {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    };
    let truncated_by_concurrent_change = sampled
        && changed
        && read_error
            .as_ref()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::UnexpectedEof);
    if let Some(error) = read_error.filter(|_| !truncated_by_concurrent_change) {
        diagnostics.push(diagnostic(
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Error,
            "hashing_failed",
            error,
        ));
        digest.consistency = ConsistencyStatus::Unavailable;
    } else if changed {
        diagnostics.push(diagnostic(
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Warning,
            if recheck_failed {
                "source_recheck_failed"
            } else {
                "source_changed_during_hash"
            },
            if recheck_failed {
                "opened-handle metadata could not be rechecked; digest withheld"
            } else {
                "source identity, length, modification, or path identity changed during hashing; digest withheld"
            },
        ));
        digest.consistency = ConsistencyStatus::SourceChanged;
    } else if sampled {
        digest.fingerprint = Some(SampledFingerprint {
            scheme: SAMPLED_FINGERPRINT_SCHEME.to_owned(),
            value: format!("{:x}", hasher.finalize()),
        });
        digest.consistency = ConsistencyStatus::Consistent;
        diagnostics.push(diagnostic(
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Info,
            "fingerprint_sampled",
            "change detection used size and modification time only.",
        ));
    } else {
        digest.digest = Some(format!("{:x}", hasher.finalize()));
        digest.consistency = ConsistencyStatus::Consistent;
    }
    digest.snapshot_guarantee = SnapshotGuarantee::NotImmutable;
    let snapshot_link_binding = snapshot_binding.as_ref().map(|binding| {
        (
            binding.snapshot_path.clone(),
            binding.raw_link_target.clone(),
        )
    });
    let mut input_valid = true;
    let mut rewind_failed = false;
    if let Err(error) = rewind(&mut file) {
        rewind_failed = true;
        input_valid = false;
        digest.digest = None;
        digest.fingerprint = None;
        digest.consistency = ConsistencyStatus::Unavailable;
        diagnostics.push(diagnostic(
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Error,
            "source_rewind_failed",
            format!("opened source handle could not be rewound after hashing: {error}"),
        ));
    }
    let before_identity = IdentityObservation {
        stat: before_stat,
        snapshot_link_binding: snapshot_binding,
    };
    HashOutcome {
        identity,
        digest,
        diagnostics,
        input_valid,
        observation: Some(before_identity),
        pinned_file: Some(file),
        snapshot_link_binding,
        rewind_failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Creates a unique ignored hashing fixture directory.
    ///
    /// Accepts a label. Returns a new target path. Creation failures panic;
    /// no prior evidence or user file is removed or overwritten.
    fn workdir(label: &str) -> PathBuf {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "hashing-{label}-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    /// Creates a sparse test file of the requested byte length with distinct
    /// non-zero bytes at its head, middle, and tail windows.
    ///
    /// Accepts target path and total byte length (at least `3 * SAMPLED_WINDOW_BYTES`).
    /// Returns unit after flushing the file. Filesystem errors panic.
    fn create_sampled_fixture(path: &Path, length: u64) {
        use std::io::Write;
        let mut file = std::fs::File::create(path).unwrap();
        file.set_len(length).unwrap();
        for (index, offset) in sampled_window_offsets(length).into_iter().enumerate() {
            file.seek(SeekFrom::Start(offset)).unwrap();
            let marker = [0x11_u8.wrapping_add(index as u8); 4096];
            file.write_all(&marker).unwrap();
        }
        file.sync_data().unwrap();
    }

    /// Proves an in-place truncate/rewrite cannot retain a trusted digest.
    ///
    /// Accepts no parameters. Returns unit after deterministic mutation at the
    /// pre-recheck boundary. Test filesystem failures panic.
    #[test]
    fn concurrent_rewrite_withholds_digest() {
        let directory = workdir("rewrite");
        let path = directory.join("mutable.txt");
        std::fs::write(&path, vec![b'a'; HASH_BUFFER_SIZE * 2]).unwrap();
        let outcome = hash_file_with_recheck(
            &path,
            HashPolicy::SampledAboveThreshold,
            DEFAULT_FULL_HASH_MAX_BYTES,
            || {
                std::fs::write(&path, b"replacement").unwrap();
            },
        );
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::SourceChanged);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_hash")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves path replacement is detected even while the opened inode remains stable.
    ///
    /// Accepts no parameters. Returns unit after swapping the path to a second
    /// regular file. Test filesystem failures panic; no unknown file is removed.
    #[test]
    fn concurrent_path_swap_withholds_digest() {
        let directory = workdir("swap");
        let path = directory.join("mutable.txt");
        let replacement = directory.join("replacement.txt");
        std::fs::write(&path, vec![b'a'; HASH_BUFFER_SIZE * 2]).unwrap();
        std::fs::write(&replacement, b"other").unwrap();
        let outcome = hash_file_with_recheck(
            &path,
            HashPolicy::SampledAboveThreshold,
            DEFAULT_FULL_HASH_MAX_BYTES,
            || {
                std::fs::rename(&replacement, &path).unwrap();
            },
        );
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves concurrent rewrite in sampled mode withholds both digest and fingerprint.
    ///
    /// Accepts no parameters. Returns unit after mutating an above-threshold fixture
    /// at the pre-recheck boundary. Test filesystem failures panic.
    #[test]
    fn concurrent_rewrite_withholds_sampled_fingerprint() {
        let directory = workdir("sampled-rewrite");
        let path = directory.join("large.bin");
        let threshold = 4 * SAMPLED_WINDOW_BYTES;
        create_sampled_fixture(&path, threshold + 1);
        let outcome =
            hash_file_with_recheck(&path, HashPolicy::SampledAboveThreshold, threshold, || {
                std::fs::write(&path, b"mutated").unwrap();
            });
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::SourceChanged);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_hash")
        );
        assert!(
            !outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "fingerprint_sampled")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves concurrent path swap in sampled mode withholds both digest and fingerprint.
    ///
    /// Accepts no parameters. Returns unit after replacing the path at the pre-recheck
    /// boundary. Test filesystem failures panic.
    #[test]
    fn concurrent_path_swap_withholds_sampled_fingerprint() {
        let directory = workdir("sampled-swap");
        let path = directory.join("large.bin");
        let replacement = directory.join("replacement.bin");
        let threshold = 4 * SAMPLED_WINDOW_BYTES;
        create_sampled_fixture(&path, threshold + 1);
        std::fs::write(&replacement, b"other").unwrap();
        let outcome =
            hash_file_with_recheck(&path, HashPolicy::SampledAboveThreshold, threshold, || {
                std::fs::rename(&replacement, &path).unwrap();
            });
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::SourceChanged);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_hash")
        );
        assert!(
            !outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "fingerprint_sampled")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves threshold boundary switches cleanly between full SHA-256 and sampled fingerprint.
    ///
    /// Accepts no parameters. Returns unit after checking `T`, `T + 1`, and sub-3-MiB fallback.
    /// Unexpected digest/fingerprint presence or diagnostics panic.
    #[test]
    fn threshold_boundary_and_small_threshold_fallback() {
        let directory = workdir("threshold-unit");
        let threshold = 4 * SAMPLED_WINDOW_BYTES;
        let at_limit = directory.join("at-limit.bin");
        let over_limit = directory.join("over-limit.bin");
        let tiny = directory.join("tiny.bin");
        create_sampled_fixture(&at_limit, threshold);
        create_sampled_fixture(&over_limit, threshold + 1);
        std::fs::write(&tiny, b"small-file").unwrap();

        let exact = hash_file_with_policy_and_threshold(
            &at_limit,
            HashPolicy::SampledAboveThreshold,
            threshold,
        );
        assert!(exact.digest.digest.is_some());
        assert!(exact.digest.fingerprint.is_none());
        assert_eq!(exact.digest.bytes_hashed.value, Some(threshold));
        assert_eq!(exact.digest.bytes_hashed.completeness, Completeness::Exact);
        assert!(
            !exact
                .diagnostics
                .iter()
                .any(|d| d.code == "fingerprint_sampled")
        );

        let sampled = hash_file_with_policy_and_threshold(
            &over_limit,
            HashPolicy::SampledAboveThreshold,
            threshold,
        );
        assert!(sampled.digest.digest.is_none());
        let fp = sampled
            .digest
            .fingerprint
            .as_ref()
            .expect("sampled fingerprint expected above threshold");
        assert_eq!(fp.scheme, SAMPLED_FINGERPRINT_SCHEME);
        assert_eq!(fp.value.len(), 64);
        assert_eq!(
            sampled.digest.bytes_hashed.value,
            Some(3 * SAMPLED_WINDOW_BYTES)
        );
        assert_eq!(
            sampled.digest.bytes_hashed.completeness,
            Completeness::Partial
        );
        assert!(sampled.diagnostics.iter().any(|d| {
            d.code == "fingerprint_sampled"
                && d.severity == DiagnosticSeverity::Info
                && d.message == "change detection used size and modification time only."
        }));

        // Files smaller than 3 * SAMPLED_WINDOW_BYTES always fall back to full SHA-256
        // even if a test passes a threshold below 3 MiB.
        let fallback =
            hash_file_with_policy_and_threshold(&tiny, HashPolicy::SampledAboveThreshold, 1);
        assert!(fallback.digest.digest.is_some());
        assert!(fallback.digest.fingerprint.is_none());
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves a FIFO input cannot block the open path before rejection.
    ///
    /// Accepts no parameters. Returns unit after creating a named pipe with no
    /// writer and hashing it. A blocked open fails through the timeout channel
    /// instead of hanging; without `mkfifo` the invariant is left untested and
    /// the test returns. Test filesystem failures panic.
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    #[test]
    fn fifo_input_is_rejected_without_blocking() {
        let directory = workdir("fifo");
        let path = directory.join("bounded.fifo");
        let Ok(status) = std::process::Command::new("mkfifo").arg(&path).status() else {
            // mkfifo is unavailable in this environment; the descriptor-level
            // regular-file check remains the rejecting boundary.
            return;
        };
        assert!(status.success(), "mkfifo did not create the fixture pipe");
        let (sender, receiver) = std::sync::mpsc::channel();
        let moved = path.clone();
        std::thread::spawn(move || sender.send(hash_file(&moved)).unwrap());
        let outcome = receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("opening a FIFO must not block; O_NONBLOCK is required");
        assert!(!outcome.input_valid);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "input_not_regular_file")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves full-hash byte-count disagreement with `st_size` withholds any digest
    /// even when before/after handle and path metadata match identically.
    ///
    /// Accepts no parameters. Returns unit after simulating a same-tick transient
    /// resize whose length and mtime are restored before recheck. Test filesystem
    /// failures panic.
    #[test]
    fn full_hash_length_mismatch_withholds_digest_even_when_metadata_matches() {
        let directory = workdir("length-mismatch");
        let path = directory.join("transient.bin");
        let fixed_mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        std::fs::write(&path, vec![b'z'; 64]).unwrap();
        {
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_modified(fixed_mtime).unwrap();
        }
        let initial_obs = observation(&std::fs::symlink_metadata(&path).unwrap());
        assert_eq!(initial_obs.length, 64);

        let before_read_path = path.clone();
        let before_recheck_path = path.clone();
        let outcome = hash_file_with_hooks(
            &path,
            HashPolicy::Full,
            DEFAULT_FULL_HASH_MAX_BYTES,
            move || {
                // Shrink in place before reading so full-hash reads 16 bytes instead of 64.
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&before_read_path)
                    .unwrap();
                file.set_len(16).unwrap();
            },
            move || {
                // Restore original length and mtime so after == before and path_matches == true.
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&before_recheck_path)
                    .unwrap();
                file.set_len(64).unwrap();
                file.set_modified(fixed_mtime).unwrap();
                assert_eq!(
                    observation(&std::fs::symlink_metadata(&before_recheck_path).unwrap()),
                    initial_obs
                );
            },
        );
        assert!(outcome.input_valid);
        assert_eq!(outcome.digest.bytes_hashed.value, Some(16));
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::SourceChanged);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_hash")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves Linux virtual regular files reporting `st_size == 0` while streaming
    /// non-empty bytes are never reported as `Consistent`.
    ///
    /// Accepts no parameters. Returns unit after checking `/proc/version` when
    /// available with zero reported metadata length. Unexpected consistency or
    /// retained digests panic.
    #[cfg(target_os = "linux")]
    #[test]
    fn procfs_zero_st_size_virtual_file_withholds_digest() {
        let path = Path::new("/proc/version");
        let Ok(metadata) = std::fs::symlink_metadata(path) else {
            return;
        };
        if !metadata.is_file() || metadata.len() != 0 {
            return;
        }
        let outcome = hash_file(path);
        assert!(outcome.input_valid);
        assert!(outcome.digest.bytes_hashed.value.unwrap_or(0) > 0);
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::SourceChanged);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_hash")
        );
    }

    /// Proves `validate_regular_file` and `hash_file` reject a symlinked
    /// directory component before any `..` lexical folding (GB-AUD-15).
    ///
    /// Accepts no parameters. Returns unit after creating `symlink_dir/../real.txt`
    /// and asserting rejection by both helpers. Unexpected acceptance panics.
    #[cfg(unix)]
    #[test]
    fn symlink_before_parent_dir_is_rejected_before_folding() {
        let directory = workdir("symlink-dotdot");
        let real_dir = directory.join("real_dir");
        let symlink_dir = directory.join("symlink_dir");
        let real_file = directory.join("real.txt");
        std::fs::create_dir(&real_dir).unwrap();
        std::fs::write(&real_file, b"hello").unwrap();
        std::os::unix::fs::symlink(&real_dir, &symlink_dir).unwrap();

        let traversal = symlink_dir.join("..").join("real.txt");
        assert!(
            validate_regular_file(&traversal).is_err(),
            "validate_regular_file must reject symlink_dir/../real.txt"
        );
        let outcome = hash_file(&traversal);
        assert!(!outcome.input_valid);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.observation.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves `verify_identity` detects both atomic rename replacement and
    /// in-place mutation after initial observation (GB-AUD-15).
    ///
    /// Accepts no parameters. Returns unit after checking match before mutation,
    /// mismatch after in-place write, and mismatch after atomic rename.
    #[test]
    fn verify_identity_detects_replacement_and_modification() {
        let directory = workdir("verify-identity");
        let path = directory.join("target.txt");
        let replacement = directory.join("replacement.txt");
        std::fs::write(&path, b"version-1").unwrap();
        std::fs::write(&replacement, b"version-2").unwrap();

        let initial = hash_file(&path);
        let obs = initial.observation.expect("initial observation expected");
        assert!(verify_identity(&initial.identity.path, &obs));

        // In-place rewrite must fail identity verification.
        std::fs::write(&path, b"version-1-mutated").unwrap();
        assert!(!verify_identity(&initial.identity.path, &obs));

        // Re-hash after rewrite, then atomically replace via rename.
        let second = hash_file(&path);
        let second_obs = second.observation.expect("second observation expected");
        assert!(verify_identity(&second.identity.path, &second_obs));
        std::fs::rename(&replacement, &path).unwrap();
        assert!(!verify_identity(&second.identity.path, &second_obs));

        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves `resolve_no_symlink_path`, `validate_regular_file`, and
    /// `hash_file` reject parent traversal (`..`) after a non-directory file.
    ///
    /// Accepts no parameters. Returns unit after creating `regular.txt` and
    /// asserting that `regular.txt/../regular.txt` fails with `InvalidInput`.
    #[test]
    fn parent_dir_after_non_directory_is_rejected() {
        let directory = workdir("nondir-dotdot");
        let regular = directory.join("regular.txt");
        std::fs::write(&regular, b"hello").unwrap();

        let traversal = regular.join("..").join("regular.txt");
        let error = validate_regular_file(&traversal)
            .expect_err("validate_regular_file must reject file/../file");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        let outcome = hash_file(&traversal);
        assert!(!outcome.input_valid);
        assert!(outcome.digest.digest.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_open_failed")
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves a Unix `ctime` metadata mutation during hashing (with unchanged
    /// byte length and `mtime`) triggers `ConsistencyStatus::SourceChanged` and
    /// emits `source_changed_during_hash`.
    ///
    /// Accepts no parameters. Returns unit after changing file permissions from
    /// `0o644` to `0o640` in `before_recheck`, verifying `mtime` and length stay
    /// identical while `ctime` changes, restoring permissions, and removing the
    /// fixture directory. Unexpected consistency or retained digests panic.
    #[cfg(unix)]
    #[test]
    fn unix_ctime_change_during_hash_withholds_digest() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let directory = workdir("ctime-change");
        let path = directory.join("metadata-only.txt");
        std::fs::write(&path, b"stable-content-bytes").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();

        let before_meta = std::fs::symlink_metadata(&path).unwrap();
        let before_obs = observation(&before_meta);
        let before_ctime = (before_meta.ctime(), before_meta.ctime_nsec());

        let hook_path = path.clone();
        let outcome = hash_file_with_recheck(
            &path,
            HashPolicy::Full,
            DEFAULT_FULL_HASH_MAX_BYTES,
            move || {
                // Wait past coarse filesystem clock granularity so chmod updates ctime.
                let mut mode = 0o640;
                for _ in 0..50 {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    std::fs::set_permissions(&hook_path, std::fs::Permissions::from_mode(mode))
                        .unwrap();
                    let meta = std::fs::symlink_metadata(&hook_path).unwrap();
                    if (meta.ctime(), meta.ctime_nsec()) != before_ctime {
                        break;
                    }
                    mode = if mode == 0o640 { 0o644 } else { 0o640 };
                }
                let after_meta = std::fs::symlink_metadata(&hook_path).unwrap();
                assert_eq!(
                    observation(&after_meta),
                    before_obs,
                    "chmod must leave length, mtime, dev, and ino unchanged"
                );
                assert_ne!(
                    (after_meta.ctime(), after_meta.ctime_nsec()),
                    before_ctime,
                    "chmod must advance Unix ctime"
                );
            },
        );

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).ok();
        std::fs::remove_dir_all(&directory).ok();

        assert!(outcome.input_valid);
        assert_eq!(
            outcome.identity.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::SourceChanged);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_hash")
        );
    }

    /// Proves non-symlink `symlink_metadata` errors (such as `ENOTDIR` from
    /// traversing through a regular file) classify as `PathReject::Open` and
    /// emit `input_open_failed` instead of `input_symlink_rejected`.
    ///
    /// Accepts no parameters. Returns unit after checking `file.txt/child`
    /// through both `reject_symlink_components` and `hash_file`. Misclassified
    /// rejection variants or diagnostics panic.
    #[test]
    fn non_symlink_metadata_error_classifies_as_open_failure() {
        let directory = workdir("enotdir-child");
        let regular = directory.join("file.txt");
        std::fs::write(&regular, b"hello").unwrap();
        let child = regular.join("child");

        assert!(
            matches!(reject_symlink_components(&child), Err(PathReject::Open(_))),
            "reject_symlink_components must map ENOTDIR to PathReject::Open"
        );
        let outcome = hash_file(&child);
        std::fs::remove_dir_all(&directory).ok();

        assert!(!outcome.input_valid);
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_open_failed"),
            "expected input_open_failed diagnostic, got: {:?}",
            outcome.diagnostics
        );
        assert!(
            !outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "non-symlink metadata error must not emit input_symlink_rejected: {:?}",
            outcome.diagnostics
        );
    }

    /// Proves a valid one-hop Hugging Face `snapshots/<rev>/<model>` leaf symlink resolves
    /// to its repo-local blob, preserves the logical snapshot path, supplies a rewound
    /// pinned handle, and detects post-read symlink target swaps on verified Linux/macOS targets ([B7]).
    ///
    /// Accepts no parameters. Returns unit after checking valid resolution, rewound
    /// handle reuse, post-read binding verification, and target-swap rejection.
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    ))]
    #[test]
    fn hf_snapshot_valid_one_hop_leaf_symlink_succeeds_and_detects_swap() {
        let directory = workdir("hf-snapshot-valid");
        let repo_root = directory.join("models--Qwen--Qwen2.5-7B");
        let blobs_dir = repo_root.join("blobs");
        let snapshot_dir = repo_root.join("snapshots").join("rev1");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();

        let blob_a = blobs_dir.join("abc123");
        let blob_b = blobs_dir.join("def456");
        let payload = b"safetensors-blob-payload-bytes";
        std::fs::write(&blob_a, payload).unwrap();
        std::fs::write(&blob_b, b"replacement-blob-payload-bytes").unwrap();

        let snapshot_link = snapshot_dir.join("model.safetensors");
        std::os::unix::fs::symlink(Path::new("../../blobs/abc123"), &snapshot_link).unwrap();
        let expected_logical = absolute_lexical(&snapshot_link).unwrap();

        let outcome = hash_file(&snapshot_link);
        assert!(outcome.input_valid, "{:?}", outcome.diagnostics);
        assert_eq!(outcome.identity.path, expected_logical);
        assert_eq!(outcome.identity.byte_size, Some(payload.len() as u64));
        assert!(outcome.digest.digest.is_some());
        assert_eq!(
            outcome.snapshot_link_binding,
            Some((
                expected_logical.clone(),
                PathBuf::from("../../blobs/abc123")
            ))
        );

        let mut pinned = outcome
            .pinned_file
            .expect("pinned rewound File handle expected");
        let mut reread = Vec::new();
        pinned.read_to_end(&mut reread).unwrap();
        assert_eq!(reread, payload);

        let obs = outcome.observation.expect("observation expected");
        assert!(verify_unchanged_after_read(
            &snapshot_link,
            Some(&pinned),
            &obs
        ));
        assert!(verify_identity(&snapshot_link, &obs));

        // Swap the snapshot symlink to point at blob_b -> post-read recheck MUST fail!
        std::fs::remove_file(&snapshot_link).unwrap();
        std::os::unix::fs::symlink(Path::new("../../blobs/def456"), &snapshot_link).unwrap();
        assert!(!verify_unchanged_after_read(
            &snapshot_link,
            Some(&pinned),
            &obs
        ));
        assert!(!verify_identity(&snapshot_link, &obs));

        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves Hugging Face snapshot leaf symlinks fail closed with `input_symlink_rejected`
    /// on Unix targets without verified descriptor-relative `openat`/`readlinkat` flag tables ([B7]).
    ///
    /// Accepts no parameters. Returns unit after creating a canonical HF snapshot symlink
    /// and asserting rejection.
    #[cfg(all(
        unix,
        not(any(
            all(
                target_os = "linux",
                any(
                    target_arch = "arm",
                    target_arch = "aarch64",
                    target_arch = "x86",
                    target_arch = "x86_64"
                )
            ),
            target_os = "macos"
        ))
    ))]
    #[test]
    fn hf_snapshot_leaf_symlink_is_rejected_on_unverified_unix_targets() {
        let directory = workdir("hf-snapshot-fallback-reject");
        let repo_root = directory.join("models--Qwen--Qwen2.5-7B");
        let blobs_dir = repo_root.join("blobs");
        let snapshot_dir = repo_root.join("snapshots").join("rev1");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        std::fs::write(blobs_dir.join("abc123"), b"safetensors-blob-payload-bytes").unwrap();
        let snapshot_link = snapshot_dir.join("model.safetensors");
        std::os::unix::fs::symlink(Path::new("../../blobs/abc123"), &snapshot_link).unwrap();

        let outcome = hash_file(&snapshot_link);
        assert!(!outcome.input_valid);
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "expected input_symlink_rejected on fallback Unix target: {:?}",
            outcome.diagnostics
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    /// Proves 2-hop Hugging Face Xet symlinks, non-model snapshot leaf symlinks, and
    /// arbitrary symlinks outside `models--<org>--<repo>/snapshots/<rev>` are all rejected.
    ///
    /// Accepts no parameters. Returns unit after asserting `input_symlink_rejected` on
    /// every forbidden symlink class.
    #[cfg(unix)]
    #[test]
    fn hf_snapshot_rejects_two_hop_xet_non_model_and_arbitrary_symlinks() {
        let directory = workdir("hf-snapshot-reject");
        let repo_root = directory.join("models--org--repo");
        let blobs_dir = repo_root.join("blobs");
        let snapshot_dir = repo_root.join("snapshots").join("rev1");
        let xet_dir = directory.join("xet");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        std::fs::create_dir_all(&xet_dir).unwrap();

        let xet_target = xet_dir.join("external_blob");
        std::fs::write(&xet_target, b"xet-data").unwrap();
        let regular_blob = blobs_dir.join("regular_blob");
        std::fs::write(&regular_blob, b"regular-data").unwrap();

        // 1. 2-hop Xet symlink: snapshots/rev1/model.gguf -> ../../blobs/xet_hop -> ../../../xet/external_blob
        let xet_hop = blobs_dir.join("xet_hop");
        std::os::unix::fs::symlink(Path::new("../../../xet/external_blob"), &xet_hop).unwrap();
        let two_hop_link = snapshot_dir.join("model.gguf");
        std::os::unix::fs::symlink(Path::new("../../blobs/xet_hop"), &two_hop_link).unwrap();
        let two_hop_outcome = hash_file(&two_hop_link);
        assert!(!two_hop_outcome.input_valid);
        assert!(
            two_hop_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "expected input_symlink_rejected for 2-hop Xet link: {:?}",
            two_hop_outcome.diagnostics
        );

        // 2. Non-model leaf symlink inside snapshots/rev1/notes.txt -> ../../blobs/regular_blob
        let non_model_link = snapshot_dir.join("notes.txt");
        std::os::unix::fs::symlink(Path::new("../../blobs/regular_blob"), &non_model_link).unwrap();
        let non_model_outcome = hash_file(&non_model_link);
        assert!(!non_model_outcome.input_valid);
        assert!(
            non_model_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "expected input_symlink_rejected for non-model leaf symlink: {:?}",
            non_model_outcome.diagnostics
        );

        // 3. Arbitrary model symlink outside models--<org>--<repo>/snapshots/<rev>
        let outside_dir = directory.join("plain_dir");
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside_link = outside_dir.join("model.onnx");
        std::os::unix::fs::symlink(&regular_blob, &outside_link).unwrap();
        let outside_outcome = hash_file(&outside_link);
        assert!(!outside_outcome.input_valid);
        assert!(
            outside_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "expected input_symlink_rejected for arbitrary symlink: {:?}",
            outside_outcome.diagnostics
        );

        // 4. Non-canonical relative target with intermediate component + extra `..`
        //    (`sub/../../../blobs/regular_blob`) MUST be rejected without lexical folding ([B1]).
        let sub_dir = snapshot_dir.join("sub");
        std::fs::create_dir_all(&sub_dir).unwrap();
        let non_canonical_link = snapshot_dir.join("folded.safetensors");
        std::os::unix::fs::symlink(
            Path::new("sub/../../../blobs/regular_blob"),
            &non_canonical_link,
        )
        .unwrap();
        let non_canonical_outcome = hash_file(&non_canonical_link);
        assert!(!non_canonical_outcome.input_valid);
        assert!(
            non_canonical_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "expected input_symlink_rejected for non-canonical folded link target: {:?}",
            non_canonical_outcome.diagnostics
        );

        // 5. Leading `./` or extra `CurDir` component (`./../../blobs/regular_blob`) MUST be rejected ([B1]).
        let curdir_link = snapshot_dir.join("curdir.safetensors");
        std::os::unix::fs::symlink(Path::new("./../../blobs/regular_blob"), &curdir_link).unwrap();
        let curdir_outcome = hash_file(&curdir_link);
        assert!(!curdir_outcome.input_valid);
        assert!(
            curdir_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected"),
            "expected input_symlink_rejected for leading CurDir link target: {:?}",
            curdir_outcome.diagnostics
        );

        // 6. Raw target spelling with trailing slash or `/.` (`../../blobs/regular_blob/` and
        //    `../../blobs/regular_blob/.`) MUST be rejected BEFORE Path normalization ([B1]).
        for (name, target) in [
            ("trailing_slash.safetensors", "../../blobs/regular_blob/"),
            ("trailing_dot.safetensors", "../../blobs/regular_blob/."),
        ] {
            let bad_link = snapshot_dir.join(name);
            std::os::unix::fs::symlink(Path::new(target), &bad_link).unwrap();
            let bad_outcome = hash_file(&bad_link);
            assert!(!bad_outcome.input_valid);
            assert!(
                bad_outcome
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "input_symlink_rejected"),
                "expected input_symlink_rejected for raw spelling `{target}`: {:?}",
                bad_outcome.diagnostics
            );
        }

        std::fs::remove_dir_all(&directory).ok();
    }

    /// Verifies `open_companion_pinned` and `stat_companion_pinned` admit regular files,
    /// 1-hop same-directory symlinks, and 1-hop HF `../../blobs/<blob>` symlinks, return
    /// `Ok(None)` for missing entries, and reject cross-directory and 2-hop Xet symlinks ([W2-B5]).
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    ))]
    #[test]
    fn companion_pinned_open_and_stat_enforce_confinement_boundary() {
        use std::io::Read;

        let directory = workdir("companion-pinned");
        let repo_root = directory.join("models--org--demo");
        let blobs_dir = repo_root.join("blobs");
        let snapshot_dir = repo_root.join("snapshots").join("rev42");
        let outside_dir = directory.join("outside");
        let xet_dir = directory.join("xet");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::create_dir_all(&xet_dir).unwrap();

        // 1. Regular companion file.
        let cfg_bytes = br#"{"architectures":["LlamaForCausalLM"]}"#;
        std::fs::write(snapshot_dir.join("config.json"), cfg_bytes).unwrap();
        let mut opened = open_companion_pinned(&snapshot_dir, "config.json")
            .expect("regular companion should open")
            .expect("regular companion should exist");
        let mut read_back = Vec::new();
        opened.read_to_end(&mut read_back).unwrap();
        assert_eq!(read_back, cfg_bytes);
        let cfg_stat = stat_companion_pinned(&snapshot_dir, "config.json")
            .unwrap()
            .expect("regular companion stat should exist");
        assert_eq!(cfg_stat.len, cfg_bytes.len() as u64);

        // 2. 1-hop same-directory symlink shares exact `(dev, ino)` with target regular file.
        std::os::unix::fs::symlink(Path::new("config.json"), snapshot_dir.join("alias.json"))
            .unwrap();
        let alias_stat = stat_companion_pinned(&snapshot_dir, "alias.json")
            .unwrap()
            .expect("same-dir symlink stat should exist");
        assert_eq!(alias_stat, cfg_stat);

        // 3. 1-hop HF `../../blobs/<blob>` symlink shares exact `(dev, ino)` with blob target.
        let readme_bytes = b"---\nlicense: apache-2.0\n---\n";
        let readme_blob_path = blobs_dir.join("readme_blob");
        std::fs::write(&readme_blob_path, readme_bytes).unwrap();
        std::os::unix::fs::symlink(
            Path::new("../../blobs/readme_blob"),
            snapshot_dir.join("README.md"),
        )
        .unwrap();
        {
            use std::os::unix::fs::MetadataExt;
            let blob_meta = std::fs::metadata(&readme_blob_path).unwrap();
            let readme_stat = stat_companion_pinned(&snapshot_dir, "README.md")
                .unwrap()
                .expect("HF blob symlink stat should exist");
            assert_eq!(
                readme_stat,
                CompanionFileStat {
                    len: readme_bytes.len() as u64,
                    dev: blob_meta.dev(),
                    ino: blob_meta.ino(),
                }
            );
        }

        // 4. Missing companion returns Ok(None).
        assert!(
            open_companion_pinned(&snapshot_dir, "absent.json")
                .unwrap()
                .is_none()
        );
        assert_eq!(
            stat_companion_pinned(&snapshot_dir, "absent.json").unwrap(),
            None
        );

        // 5. Cross-directory symlink MUST be rejected.
        let outside_file = outside_dir.join("secret.json");
        std::fs::write(&outside_file, b"{}").unwrap();
        std::os::unix::fs::symlink(&outside_file, snapshot_dir.join("escape.json")).unwrap();
        let escape_err = open_companion_pinned(&snapshot_dir, "escape.json").unwrap_err();
        assert_eq!(escape_err.kind(), std::io::ErrorKind::InvalidInput);

        // 6. 2-hop HF Xet symlink (`snapshots/rev42/xet.json -> ../../blobs/xet_blob -> ../../../xet/target`) MUST be rejected.
        let xet_target = xet_dir.join("real_xet");
        std::fs::write(&xet_target, b"{}").unwrap();
        std::os::unix::fs::symlink(Path::new("../../xet/real_xet"), blobs_dir.join("xet_blob"))
            .unwrap();
        std::os::unix::fs::symlink(
            Path::new("../../blobs/xet_blob"),
            snapshot_dir.join("xet.json"),
        )
        .unwrap();
        let xet_err = open_companion_pinned(&snapshot_dir, "xet.json").unwrap_err();
        assert_eq!(xet_err.kind(), std::io::ErrorKind::InvalidInput);

        // 7. 2-hop same-dir symlink MUST be rejected.
        std::os::unix::fs::symlink(Path::new("alias.json"), snapshot_dir.join("twohop.json"))
            .unwrap();
        let twohop_err = open_companion_pinned(&snapshot_dir, "twohop.json").unwrap_err();
        assert_eq!(twohop_err.kind(), std::io::ErrorKind::InvalidInput);

        // 8. Traversal filename MUST be rejected.
        let bad_name_err = open_companion_pinned(&snapshot_dir, "../config.json").unwrap_err();
        assert_eq!(bad_name_err.kind(), std::io::ErrorKind::InvalidInput);

        // 9. `stat_companion_pinned` probes `0o000` unreadable regular files AND `0o000` HF
        //    blobs via 1-hop snapshot symlinks without ever opening the leaf for reading ([W2-R6]).
        {
            use std::os::unix::fs::PermissionsExt;
            let unreadable_reg = snapshot_dir.join("mode000.bin");
            std::fs::write(&unreadable_reg, b"unreadable_regular_payload").unwrap();
            std::fs::set_permissions(&unreadable_reg, std::fs::Permissions::from_mode(0o000))
                .unwrap();
            assert_eq!(
                stat_companion_pinned(&snapshot_dir, "mode000.bin")
                    .unwrap()
                    .map(|s| s.len),
                Some(26)
            );
            let unreadable_blob = blobs_dir.join("mode000_blob");
            std::fs::write(&unreadable_blob, b"unreadable_hf_blob").unwrap();
            std::fs::set_permissions(&unreadable_blob, std::fs::Permissions::from_mode(0o000))
                .unwrap();
            std::os::unix::fs::symlink(
                Path::new("../../blobs/mode000_blob"),
                snapshot_dir.join("mode000.onnx_data"),
            )
            .unwrap();
            assert_eq!(
                stat_companion_pinned(&snapshot_dir, "mode000.onnx_data")
                    .unwrap()
                    .map(|s| s.len),
                Some(18)
            );
            // Restore permissions so directory cleanup always succeeds.
            std::fs::set_permissions(&unreadable_reg, std::fs::Permissions::from_mode(0o644))
                .unwrap();
            std::fs::set_permissions(&unreadable_blob, std::fs::Permissions::from_mode(0o644))
                .unwrap();
        }

        // 10. `stat_companion_pinned` rejects FIFOs and directories fail-closed without blocking ([W2-R6]).
        let fifo_path = snapshot_dir.join("companion.fifo");
        let mkfifo_ok = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .is_ok_and(|s| s.success());
        if mkfifo_ok {
            let fifo_err = stat_companion_pinned(&snapshot_dir, "companion.fifo").unwrap_err();
            assert_eq!(fifo_err.kind(), std::io::ErrorKind::InvalidInput);
        }
        let subdir = snapshot_dir.join("nested_dir");
        std::fs::create_dir_all(&subdir).unwrap();
        let dir_err = stat_companion_pinned(&snapshot_dir, "nested_dir").unwrap_err();
        assert_eq!(dir_err.kind(), std::io::ErrorKind::InvalidInput);

        // 10b. Dangling 1-hop companion symlinks (same-dir and HF `../../blobs/<missing>`)
        //      MUST return `Err(NotFound)` rather than `Ok(None)` so callers distinguish
        //      broken companions from genuinely absent files.
        std::os::unix::fs::symlink(
            Path::new("missing_same_dir_target.json"),
            snapshot_dir.join("dangling_same.json"),
        )
        .unwrap();
        let dangling_same_err =
            open_companion_pinned(&snapshot_dir, "dangling_same.json").unwrap_err();
        assert_eq!(dangling_same_err.kind(), std::io::ErrorKind::NotFound);

        std::os::unix::fs::symlink(
            Path::new("../../blobs/missing_hf_blob"),
            snapshot_dir.join("dangling_hf.json"),
        )
        .unwrap();
        let dangling_hf_err = open_companion_pinned(&snapshot_dir, "dangling_hf.json").unwrap_err();
        assert_eq!(dangling_hf_err.kind(), std::io::ErrorKind::NotFound);

        // 11. Single pinned repository handle: once `pin_companion_dir` pins `models--org--demo`,
        //     swapping the repository directory on disk with another same-device directory CANNOT
        //     redirect `open_hf_blobs_from_pinned_repo` to the replacement repo's `blobs` ([W2-R6]).
        {
            use std::ffi::OsStr;
            use std::os::unix::fs::MetadataExt;
            let pinned = pin_companion_dir(&snapshot_dir).expect("pin HF snapshot dir");
            let repo_fd = pinned
                .hf_repo_fd
                .as_ref()
                .expect("HF snapshot dir must carry single pinned repo_fd");
            let orig_blobs_ino = std::fs::metadata(&blobs_dir).unwrap().ino();

            let moved_repo = directory.join("models--org--demo-moved");
            std::fs::rename(&repo_root, &moved_repo).unwrap();
            let decoy_blobs = repo_root.join("blobs");
            std::fs::create_dir_all(&decoy_blobs).unwrap();
            std::fs::write(decoy_blobs.join("readme_blob"), b"DECOY_WRONG_REPO_PAYLOAD").unwrap();
            let decoy_blobs_ino = std::fs::metadata(&decoy_blobs).unwrap().ino();
            assert_ne!(orig_blobs_ino, decoy_blobs_ino);

            let resolved_blobs_fd =
                open_hf_blobs_from_pinned_repo(repo_fd, pinned.parent_dev).unwrap();
            assert_eq!(
                resolved_blobs_fd.metadata().unwrap().ino(),
                orig_blobs_ino,
                "HF companion blobs lookup must stay bound to the original single pinned repo_fd"
            );
            let orig_meta = stat_entry_at(&resolved_blobs_fd, OsStr::new("readme_blob"))
                .unwrap()
                .unwrap();
            assert_eq!(orig_meta.len, readme_bytes.len() as u64);
        }

        std::fs::remove_dir_all(&directory).ok();
    }

    /// Verifies `parse_fdinfo_mount_id` parses Linux `fdinfo` text cleanly and `fd_mount_id`
    /// returns `Some(mnt_id)` for live Linux descriptors without unsafe code.
    #[test]
    fn fd_mount_id_parses_fdinfo_and_reads_live_linux_descriptor() {
        assert_eq!(
            parse_fdinfo_mount_id("pos:\t0\nflags:\t02100000\nmnt_id:\t42\nino:\t1234\n"),
            Some(42)
        );
        assert_eq!(parse_fdinfo_mount_id("pos:\t0\nino:\t1234\n"), None);
        assert_eq!(parse_fdinfo_mount_id("mnt_id:\tnot_a_number\n"), None);

        #[cfg(target_os = "linux")]
        {
            let directory = workdir("fd-mount-id");
            let path = directory.join("sample.bin");
            std::fs::write(&path, b"hello").unwrap();
            let file = open_no_follow(&path).unwrap();
            assert!(
                fd_mount_id(&file).is_some(),
                "expected Linux /proc/self/fdinfo/<fd> mnt_id to be readable"
            );
            std::fs::remove_dir_all(&directory).ok();
        }
    }

    /// Verifies that a post-hash rewind failure retains `pinned_file`, marks `input_valid = false`
    /// and `rewind_failed = true`, withholds any digest/fingerprint, and emits `source_rewind_failed`.
    #[test]
    fn rewind_failure_retains_pinned_handle_and_fails_closed() {
        let directory = workdir("rewind-fail");
        let path = directory.join("payload.bin");
        std::fs::write(&path, b"deterministic-rewind-payload").unwrap();
        let file = open_no_follow(&path).unwrap();
        let abs = absolute_lexical(&path).unwrap();

        let outcome = hash_opened_handle_with_hooks(
            abs.clone(),
            abs,
            file,
            None,
            None,
            HashPolicy::Full,
            DEFAULT_FULL_HASH_MAX_BYTES,
            || {},
            || {},
            |_f| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "injected rewind error",
                ))
            },
        );

        assert!(!outcome.input_valid);
        assert!(outcome.rewind_failed);
        assert!(
            outcome.pinned_file.is_some(),
            "pinned_file MUST be retained on rewind failure so callers never reopen by pathname"
        );
        assert!(outcome.digest.digest.is_none());
        assert!(outcome.digest.fingerprint.is_none());
        assert_eq!(outcome.digest.consistency, ConsistencyStatus::Unavailable);
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_rewind_failed"),
            "expected source_rewind_failed diagnostic: {:?}",
            outcome.diagnostics
        );

        std::fs::remove_dir_all(&directory).ok();
    }

    /// Verifies `open_admitted_hf_snapshot_leaf` and `hash_pinned_source_with_policy` bind
    /// to the enumerated anchored directory, check Linux mount ID / device, preserve the exact
    /// original raw HF link target (detecting same-inode retargeting), and hash directly from
    /// the admitted handle without reopening.
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64"
            )
        ),
        target_os = "macos"
    ))]
    #[test]
    fn open_admitted_hf_snapshot_leaf_and_pinned_hashing_preserve_original_binding() {
        use std::ffi::OsStr;
        use std::os::unix::fs::MetadataExt;

        let directory = workdir("admitted-hf-leaf");
        let repo_root = directory.join("models--org--pinned");
        let blobs_dir = repo_root.join("blobs");
        let snapshot_dir = repo_root.join("snapshots").join("rev7");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();

        let blob_a = blobs_dir.join("blob_a");
        let blob_bytes = b"GGUF\x03\x00\x00\x00pinned_model_payload";
        std::fs::write(&blob_a, blob_bytes).unwrap();
        let snap_link = snapshot_dir.join("model.gguf");
        std::os::unix::fs::symlink(Path::new("../../blobs/blob_a"), &snap_link).unwrap();

        let anchored_dir = std::fs::File::open(&snapshot_dir).unwrap();
        let root_dev = anchored_dir.metadata().unwrap().dev();
        let root_mnt = fd_mount_id(&anchored_dir);

        // 1. Valid 1-hop HF leaf admission succeeds and preserves exact original raw link target.
        let source = open_admitted_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("model.gguf"),
            root_mnt,
            Some(root_dev),
        )
        .expect("admitted HF leaf should succeed")
        .expect("admitted HF leaf should return Some");
        assert_eq!(source.file_len(), blob_bytes.len() as u64);
        assert_eq!(
            source
                .snapshot_link_binding()
                .map(HfSnapshotLinkBinding::raw_link_target),
            Some(Path::new("../../blobs/blob_a"))
        );

        // 2. Hash directly from PinnedInspectSource; digest succeeds and preserves binding.
        let outcome = hash_pinned_source_with_policy(source, HashPolicy::Full);
        assert!(outcome.input_valid);
        assert!(!outcome.rewind_failed);
        assert!(outcome.digest.digest.is_some());
        assert!(outcome.pinned_file.is_some());
        let obs = outcome.observation.as_ref().expect("observation present");
        assert!(verify_unchanged_after_read(
            &outcome.identity.path,
            outcome.pinned_file.as_ref(),
            obs
        ));

        // 3. Retarget symlink to a hard link of the EXACT SAME inode under a different name:
        //    `verify_unchanged_after_read` MUST still fail because the original raw link target changed!
        let blob_alias = blobs_dir.join("blob_a_hardlink");
        std::fs::hard_link(&blob_a, &blob_alias).unwrap();
        std::fs::remove_file(&snap_link).unwrap();
        std::os::unix::fs::symlink(Path::new("../../blobs/blob_a_hardlink"), &snap_link).unwrap();
        assert!(
            !verify_unchanged_after_read(&outcome.identity.path, outcome.pinned_file.as_ref(), obs),
            "retargeting HF symlink to a different name (even same inode) must fail verification"
        );

        // 4. Anchored directory mismatch MUST fail closed.
        let other_dir = std::fs::File::open(&directory).unwrap();
        let anchor_err = open_admitted_hf_snapshot_leaf(
            &other_dir,
            &snapshot_dir,
            OsStr::new("model.gguf"),
            root_mnt,
            Some(root_dev),
        )
        .unwrap_err();
        assert_eq!(anchor_err.kind(), std::io::ErrorKind::InvalidInput);

        // 5. Wrong device MUST fail closed.
        let dev_err = open_admitted_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("model.gguf"),
            root_mnt,
            Some(root_dev.wrapping_add(1)),
        )
        .unwrap_err();
        assert_eq!(dev_err.kind(), std::io::ErrorKind::InvalidInput);

        // 6. Linux mount-ID mismatch MUST fail closed.
        #[cfg(target_os = "linux")]
        if let Some(mnt) = root_mnt {
            let mnt_err = open_admitted_hf_snapshot_leaf(
                &anchored_dir,
                &snapshot_dir,
                OsStr::new("model.gguf"),
                Some(mnt.wrapping_add(1)),
                Some(root_dev),
            )
            .unwrap_err();
            assert_eq!(mnt_err.kind(), std::io::ErrorKind::InvalidInput);
        }

        // 7. Ordinary regular file via `PinnedInspectSource::from_admitted_file` hashes cleanly.
        let reg_path = directory.join("plain.bin");
        std::fs::write(&reg_path, b"ordinary-pinned-payload").unwrap();
        let reg_file = open_no_follow(&reg_path).unwrap();
        let reg_source =
            PinnedInspectSource::from_admitted_file(absolute_lexical(&reg_path).unwrap(), reg_file)
                .unwrap();
        assert!(reg_source.file_stat().is_some());
        let reg_outcome = hash_pinned_source_with_policy(reg_source, HashPolicy::Full);
        assert!(reg_outcome.input_valid);
        assert!(!reg_outcome.rewind_failed);
        assert!(reg_outcome.digest.digest.is_some());
        assert!(reg_outcome.pinned_file.is_some());

        // 8. `hash_pinned_source_with_policy` MUST abort BEFORE reading a single byte if the
        //    admitted ordinary file is swapped OR if the HF snapshot link target is swapped
        //    prior to hashing (0 bytes hashed, `input_valid == false`, digest withheld, pinned_file retained).
        let swapped_path = directory.join("swapped_before_hash.bin");
        std::fs::write(&swapped_path, b"original-contents-never-read").unwrap();
        let swapped_file = open_no_follow(&swapped_path).unwrap();
        let swapped_source = PinnedInspectSource::from_admitted_file(
            absolute_lexical(&swapped_path).unwrap(),
            swapped_file,
        )
        .unwrap();
        let replacement = directory.join("replacement.bin");
        std::fs::write(&replacement, b"replaced-contents").unwrap();
        std::fs::rename(&replacement, &swapped_path).unwrap();
        let swapped_outcome = hash_pinned_source_with_policy(swapped_source, HashPolicy::Full);
        assert!(!swapped_outcome.input_valid);
        assert_eq!(swapped_outcome.digest.bytes_hashed.value, Some(0));
        assert!(swapped_outcome.digest.digest.is_none());
        assert!(swapped_outcome.digest.fingerprint.is_none());
        assert_eq!(
            swapped_outcome.digest.consistency,
            ConsistencyStatus::Unavailable
        );
        assert!(swapped_outcome.pinned_file.is_some());
        assert!(
            swapped_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_before_hash"),
            "expected source_changed_before_hash diagnostic: {:?}",
            swapped_outcome.diagnostics
        );

        // Also test HF snapshot link swap prior to `hash_pinned_source_with_policy`:
        let hf_swap_link = snapshot_dir.join("swap_model.gguf");
        let blob_b = blobs_dir.join("blob_b");
        std::fs::write(&blob_b, b"GGUF\x03\x00\x00\x00other_blob").unwrap();
        std::os::unix::fs::symlink(Path::new("../../blobs/blob_a"), &hf_swap_link).unwrap();
        let hf_source = open_admitted_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("swap_model.gguf"),
            root_mnt,
            Some(root_dev),
        )
        .unwrap()
        .unwrap();
        std::fs::remove_file(&hf_swap_link).unwrap();
        std::os::unix::fs::symlink(Path::new("../../blobs/blob_b"), &hf_swap_link).unwrap();
        let hf_swapped_outcome = hash_pinned_source_with_policy(hf_source, HashPolicy::Full);
        assert!(!hf_swapped_outcome.input_valid);
        assert_eq!(hf_swapped_outcome.digest.bytes_hashed.value, Some(0));
        assert!(hf_swapped_outcome.digest.digest.is_none());
        assert!(hf_swapped_outcome.pinned_file.is_some());
        assert!(
            hf_swapped_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_before_hash")
        );

        // 9. `NoMaterializeGuard` and `is_dataless_descriptor` succeed cleanly on admitted handles.
        let _guard = NoMaterializeGuard::enter().expect("NoMaterializeGuard::enter should succeed");
        assert!(
            !is_dataless_descriptor(reg_outcome.pinned_file.as_ref().unwrap())
                .expect("is_dataless_descriptor should succeed")
        );

        // 10. Distinct typed `HfLeafAdmission` rejection reasons (and non-conflated error messages
        //     from `open_admitted_hf_snapshot_leaf` so non-dataless rejections never say "dataless").
        let xet_target = directory.join("xet_real_target");
        std::fs::write(&xet_target, b"GGUF\x03\x00\x00\x00xet").unwrap();
        std::os::unix::fs::symlink(
            Path::new("../../xet_real_target"),
            blobs_dir.join("xet_blob"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            Path::new("../../blobs/xet_blob"),
            snapshot_dir.join("xet.safetensors"),
        )
        .unwrap();
        let xet_admission = admit_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("xet.safetensors"),
            root_mnt,
            Some(root_dev),
        )
        .expect("2-hop Xet symlink should return typed outcome");
        assert!(
            matches!(xet_admission, HfLeafAdmission::SymlinkOrNonRegular(_)),
            "expected SymlinkOrNonRegular for 2-hop Xet symlink, got {xet_admission:?}"
        );
        let xet_err = open_admitted_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("xet.safetensors"),
            root_mnt,
            Some(root_dev),
        )
        .unwrap_err();
        assert!(!xet_err.to_string().contains("dataless"));

        let dir_blob = blobs_dir.join("dir_blob");
        std::fs::create_dir_all(&dir_blob).unwrap();
        std::os::unix::fs::symlink(
            Path::new("../../blobs/dir_blob"),
            snapshot_dir.join("dir_model.gguf"),
        )
        .unwrap();
        let dir_admission = admit_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("dir_model.gguf"),
            root_mnt,
            Some(root_dev),
        )
        .expect("directory blob should return typed outcome");
        assert!(
            matches!(dir_admission, HfLeafAdmission::SymlinkOrNonRegular(_)),
            "expected SymlinkOrNonRegular for directory blob, got {dir_admission:?}"
        );
        let dir_err = open_admitted_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("dir_model.gguf"),
            root_mnt,
            Some(root_dev),
        )
        .unwrap_err();
        assert!(!dir_err.to_string().contains("dataless"));

        let dev_admission = admit_hf_snapshot_leaf(
            &anchored_dir,
            &snapshot_dir,
            OsStr::new("model.gguf"),
            root_mnt,
            Some(root_dev.wrapping_add(1)),
        )
        .expect("wrong device should return typed outcome");
        assert!(
            matches!(dev_admission, HfLeafAdmission::CrossMountOrDevice(_)),
            "expected CrossMountOrDevice for device mismatch, got {dev_admission:?}"
        );
        assert!(!dev_err.to_string().contains("dataless"));

        #[cfg(target_os = "linux")]
        if let Some(mnt) = root_mnt {
            let mnt_admission = admit_hf_snapshot_leaf(
                &anchored_dir,
                &snapshot_dir,
                OsStr::new("model.gguf"),
                Some(mnt.wrapping_add(1)),
                Some(root_dev),
            )
            .expect("wrong Linux mount ID should return typed outcome");
            assert!(
                matches!(mnt_admission, HfLeafAdmission::CrossMountOrDevice(_)),
                "expected CrossMountOrDevice for Linux mount-ID mismatch, got {mnt_admission:?}"
            );
        }

        let anchor_admission = admit_hf_snapshot_leaf(
            &other_dir,
            &snapshot_dir,
            OsStr::new("model.gguf"),
            root_mnt,
            Some(root_dev),
        )
        .expect("drifted anchor should return typed outcome");
        assert!(
            matches!(anchor_admission, HfLeafAdmission::SymlinkOrNonRegular(_)),
            "expected SymlinkOrNonRegular for anchored dir mismatch, got {anchor_admission:?}"
        );

        std::fs::remove_dir_all(&directory).ok();
    }
}
