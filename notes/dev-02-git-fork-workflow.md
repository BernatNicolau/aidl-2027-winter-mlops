# Git: fork + upstream

## Remotes

| Name       | URL                                                       | Purpose                           |
|------------|-----------------------------------------------------------|-----------------------------------|
| `origin`   | https://github.com/BernatNicolau/aidl-2027-winter-mlops   | My fork. I push my solutions here |
| `upstream` | https://github.com/upcschool-ai/aidl-2027-winter-mlops    | Course repo. I only pull from it  |

Local `main` tracks `origin/main`, so a plain `git push` goes to my fork.

### How it was set up

The repo was cloned from the course repo, so `origin` pointed at it. After forking:

```bash
git remote rename origin upstream
git remote add origin https://github.com/BernatNicolau/aidl-2027-winter-mlops.git
git fetch origin
git branch -u origin/main main     # main tracks my fork
git remote -v                      # verify
```

## Getting new sessions from the course repo

Commit (or stash) my work first, then:

```bash
git fetch upstream
git merge upstream/main --no-edit   # brings in e.g. session-3/, keeps my commits
git push origin main                # update my fork on GitHub
```

`--no-edit` accepts Git's default merge message. Without it, a merge where both sides have
new commits opens an editor (`vim`): `Esc`, `:wq`, `Enter` to save. Details below.

Alternative: **Sync fork** on my fork's GitHub page, then `git pull`. If GitHub offers
**Discard commits**, do NOT click it: it deletes my solutions. Use **Update branch**.

New sessions normally add new folders, so conflicts are unlikely. If one happens,
resolve it manually; nothing is lost. Do not edit the course's own READMEs (that is
what causes conflicts); keep personal notes in separate files.

## Checking where a push will go

```bash
git remote -v         # origin = my fork
git branch -vv        # main should show [origin/main]
git push --dry-run    # prints the target URL without pushing
```

A commit is always local; only `git push` sends it anywhere. Never `git push upstream`.

## Can `git pull` lose work?

- `git pull` = `git fetch` + `git merge`. It does not silently overwrite: with uncommitted
  changes in a file the pull would touch it **aborts** ("local changes would be overwritten");
  other uncommitted files are left alone; conflicting commits stop the merge with conflict
  markers (`git merge --abort` returns to the previous state); ignored/untracked files
  (e.g. `session-2/data/`) are never touched.
- What really loses work: `git reset --hard`, `git checkout .` / `git restore .` (uncommitted
  edits, no undo), `git clean -fd` (untracked files), `git stash drop`. History-rewriting
  (`pull --rebase`, force push) is recoverable from `git reflog` but harder.
- Safe habit: `git status` (commit or stash first) -> `git fetch` -> `git log HEAD..origin/main
  --oneline` to preview -> `git pull`. In a fork, `origin` only changes when you push; new
  course content comes from `upstream` (see above), so commit before merging it.
- Quick state check: `git rev-list --left-right --count HEAD...origin/main` prints
  `ahead behind`. Fetch first: remote-tracking refs (`upstream/main`) are only as fresh as
  the last `git fetch`, so counts taken before fetching can be stale.
- "origin" vs "upstream": in a fork, `origin` = your fork, `upstream` = the original course
  repo. "Pull the new session" means `upstream`: `git fetch upstream && git merge upstream/main`.
  When both sides have commits (ahead and behind) this creates a merge commit; add
  `--no-edit` to skip the message editor.
- A merge with both sides ahead opens the commit-message editor (`.git/MERGE_MSG`), usually
  `vim`. The default message is fine: `Esc`, then `:wq` + `Enter` (or `ZZ`) commits the merge.
  `Esc` then `:cq` + `Enter` exits with an error so Git aborts the commit (then
  `git merge --abort`). `:q!` does not abort: the non-empty message is still committed.
  Avoid the editor with `git merge upstream/main --no-edit`, or set one permanently:
  `git config --global core.editor "code --wait"`.
- Preview a merge without changing anything: `git log HEAD..upstream/main --oneline` (incoming
  commits), `git diff --stat HEAD...upstream/main` (incoming files), then
  `git merge --no-commit --no-ff upstream/main` followed by `git merge --abort` (dry run;
  uncommitted files survive). Conflicts only happen when both sides edited the same file; that
  is why the course root `README.md` and session READMEs are never edited locally.

## Ignoring files

`.gitignore` only affects untracked files. VS Code still shows ignored files in the
Explorer (dimmed); check with `git check-ignore -v <path>`.
