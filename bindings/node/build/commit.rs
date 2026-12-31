// The commit an addon is built from (E69), shared by build.rs (`include!`)
// and the crate's own unit tests, so the rules are tested without a build.
//
// 1. `PIXL_BUILD_COMMIT` from the environment, when set and not blank: the
//    release workflow sets it to the commit it checked out
//    (`${{ github.sha }}`), a tarball or container build to whatever it
//    knows. Taken as it stands; the tree is not asked whether it is dirty.
// 2. Otherwise git, when it is installed and the source sits in a checkout
//    it can read: `git rev-parse HEAD`, and dirty when `git status
//    --porcelain --untracked-files=no` lists a tracked file.
// 3. Otherwise `unknown`, dirty unknown. A build never fails over this: the
//    dev container mounts a worktree whose `.git` points outside it.
//
// The kind is `release` exactly when `PIXL_RELEASE` is `1` (release.yml
// sets it), `development` otherwise.

/// What the build script found: the commit, whether the tree had changes to
/// tracked files (`None` when nothing could tell), and the kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildCommit {
    pub commit: String,
    pub dirty: Option<bool>,
    pub kind: &'static str,
}

/// Resolve the commit from the environment's two variables and a way to run
/// git (`git(args)` is its trimmed standard output when it ran and
/// succeeded, `None` otherwise).
pub fn resolve_commit(
    env_commit: Option<&str>,
    env_release: Option<&str>,
    git: &dyn Fn(&[&str]) -> Option<String>,
) -> BuildCommit {
    let kind = if env_release == Some("1") {
        "release"
    } else {
        "development"
    };
    if let Some(c) = env_commit.map(str::trim).filter(|c| !c.is_empty()) {
        return BuildCommit {
            commit: c.to_string(),
            dirty: None,
            kind,
        };
    }
    match git(&["rev-parse", "HEAD"]).filter(|h| is_commit(h)) {
        Some(head) => BuildCommit {
            commit: head,
            dirty: git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty()),
            kind,
        },
        None => BuildCommit {
            commit: "unknown".to_string(),
            dirty: None,
            kind,
        },
    }
}

/// A full commit id: 40 (SHA-1) or 64 (SHA-256) hex digits.
fn is_commit(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
}
