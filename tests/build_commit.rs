//! The rules by which the Node addon names the commit it was built from
//! (E69): `bindings/node/build/commit.rs`, which the addon's build script
//! includes, tested here without a build (the binding crate is a cdylib
//! whose test binary cannot link without Node).

include!("../bindings/node/build/commit.rs");

fn no_git(_: &[&str]) -> Option<String> {
    None
}

const HEAD: &str = "a4fb1a8000000000000000000000000000000000";

#[test]
fn the_environment_wins_and_is_taken_as_it_stands() {
    let git = |_: &[&str]| -> Option<String> { panic!("git is not asked") };
    let c = resolve_commit(Some(" 0123abc "), Some("1"), &git);
    assert_eq!(
        c,
        BuildCommit {
            commit: "0123abc".into(),
            dirty: None,
            kind: "release"
        }
    );
}

#[test]
fn without_git_the_build_still_succeeds_as_unknown() {
    // The dev container: no .git it can read (E69).
    for env in [None, Some(""), Some("   ")] {
        let c = resolve_commit(env, None, &no_git);
        assert_eq!(c.commit, "unknown");
        assert_eq!(c.dirty, None);
        assert_eq!(c.kind, "development");
    }
}

#[test]
fn git_gives_the_head_and_whether_tracked_files_changed() {
    let clean = |a: &[&str]| -> Option<String> {
        Some(if a[0] == "rev-parse" {
            HEAD.into()
        } else {
            String::new()
        })
    };
    let c = resolve_commit(None, Some("0"), &clean);
    assert_eq!(
        (c.commit.as_str(), c.dirty, c.kind),
        (HEAD, Some(false), "development")
    );
    let dirty = |a: &[&str]| -> Option<String> {
        Some(if a[0] == "rev-parse" {
            HEAD.into()
        } else {
            "M src/lib.rs".into()
        })
    };
    assert_eq!(resolve_commit(None, None, &dirty).dirty, Some(true));
    // Status that cannot be read leaves dirty unknown.
    let no_status = |a: &[&str]| -> Option<String> { (a[0] == "rev-parse").then(|| HEAD.into()) };
    assert_eq!(resolve_commit(None, None, &no_status).dirty, None);
    // Something that is not a commit id is not taken for one.
    let odd = |_: &[&str]| -> Option<String> { Some("fatal: not a git repository".into()) };
    assert_eq!(resolve_commit(None, None, &odd).commit, "unknown");
}

/// The build script's own way of asking git, run for real in a directory
/// that is no checkout (what the dev container's mounted worktree is to
/// git, or a machine without git at all): the commit is `unknown`, and
/// nothing fails.
#[test]
fn a_real_git_outside_a_checkout_gives_unknown() {
    let dir = std::env::temp_dir().join(format!("pixl-build-commit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let parent = dir.parent().unwrap().to_path_buf();
    let git = |args: &[&str]| -> Option<String> {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(&dir)
            .env("GIT_CEILING_DIRECTORIES", &parent)
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let c = resolve_commit(None, None, &git);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(c.commit, "unknown");
    assert_eq!(c.dirty, None);
    assert_eq!(c.kind, "development");
}
