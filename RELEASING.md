# Releasing

This is the list for the maintainer who publishes a version. The workflow `release` builds and tries all files but publishes
nothing. Every step that does is a command below, which you run by hand.

## What cannot be undone

| where | what stays |
| --- | --- |
| crates.io | A version can never be replaced. `cargo yank` only keeps new projects from choosing it. Within 72 hours, the owner can delete a crate on which no other crate depends. |
| PyPI | A file can be deleted, but its name is used up, and with it the version. |
| GitHub | A draft, a release and a tag can be deleted. |

So a mistake that you find after publishing needs a new version for all packages.

## Accounts and tokens

Type a token only where a program asks for it. Do not write it into a file, a command or a chat, and do not store it in the
settings of the repository. Delete both tokens after the release.

- **crates.io:** log in with GitHub and confirm your email address in the
  [settings](https://crates.io/settings/profile). Make a [token](https://crates.io/settings/tokens) with the scopes
  `publish-new` and `publish-update`, for crates that match `torch2rust*`, which expires after a few days.
- **PyPI:** the account needs two-factor authentication. Make a [token](https://pypi.org/manage/account/token/). For the
  first release it has to be for the whole account, because the project does not exist yet.

## 1. Prepare

1. Decide whether to measure the speed again: `cargo xtask bench --save`, on a Mac on which nothing else runs. It writes
   `benches/RESULTS.md` and the table of the README. Otherwise the texts keep the word "preliminary", as for 0.1.0.
2. For a new version, run `cargo xtask version 0.2.0` and describe it in `CHANGELOG.md`. For 0.1.0, both are done.
3. Read `README.md` once more. crates.io and PyPI show the README of a version for ever.
4. `cargo xtask verify`, commit on a branch `check/release-<version>` and push it. The README there can describe the new
   version, while the one on `main` still describes what users can install.
5. `gh workflow run verify.yml --ref check/release-<version>`, and wait until it passes.

## 2. Build

Pushing the branch has started the workflow `release`:

```sh
version=$(cargo xtask version)
gh run list --workflow release.yml --commit "$(git rev-parse HEAD)" --limit 1
gh run watch <number> --exit-status
files=target/release-files
gh run download <number> --name release --dir $files
.venv/bin/python tests/release/check.py $files
```

- **The second command shows the number of the run.** It prints nothing until the run exists; repeat it then. It has to be the
  run of this commit, because the packages contain the README.
- **The last command** looks into all files, also whether they have this README, and prints their SHA-256.
- **All jobs have to pass.** GitHub sometimes has no Mac free and then cancels a job with "not acquired by Runner".
  `gh run rerun <number> --failed` starts it again.
- **The machines of GitHub do not offer `mps`.** On a Mac with macOS 15, this trains there as well:
  `tests/release/wheel.sh .venv/bin/python $files/*macosx*.whl data`
- **Publish these files,** and none that you have built yourself. The table has to be the one on the page of the run.
- **The packages for crates.io are made again** when you publish them, so `git status` has to be clean, and
  `git rev-parse HEAD` the commit of the run.

## 3. Draft on GitHub

Nobody but you sees a draft, so this is a good moment to stop and look:

```sh
(cd $files && shasum -a 256 torch2rust-c-*.tar.gz > SHA256SUMS)
gh release create "v$version" $files/torch2rust-c-*.tar.gz $files/SHA256SUMS --draft \
    --target "$(git rev-parse HEAD)" --title "torch2rust $version" --notes "See CHANGELOG.md."
```

Then bring `main` to the same commit, because nothing that follows can be undone, and the published README links to `main`.
If `main` has moved on since, git refuses this. Begin again with step 1 then, from the new `main`:

```sh
git push origin HEAD:main
```

## 4. crates.io

Cargo asks for the token and stores it in the keychain of macOS. Stay in this shell until `cargo logout` at the end, because
another one does not know the setting, and the token would stay in the keychain:

```sh
export CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS=cargo:macos-keychain
cargo login
```

**The first release** has 12 new crates, and crates.io allows five at once and then one every ten minutes. Before that day,
you can ask help@crates.io for a higher limit, which they give only in exceptional cases. So plan 70 minutes. Each crate
comes after those that it needs:

```sh
for name in torch2rust-c10 torch2rust-codegen torch2rust-macros torch2rust-aten torch2rust-autograd; do
    cargo publish --locked --package "$name" || break
done
for name in torch2rust-cpu torch2rust-data torch2rust-gpu torch2rust-serialize torch2rust-nn torch2rust-optim \
    torch2rust; do
    sleep 610
    cargo publish --locked --package "$name" || break
done
```

**Later releases** have new versions of known crates, for which the limit is 30 at once. Cargo knows the order:

```sh
cargo publish --workspace --locked
```

**If it stops in the middle,** nothing is broken: nobody uses the parts before `torch2rust` is there, which comes last. Read
the message.

- *Too many new crates:* it names the time from which on you can go on.
- *A timeout while waiting for the index:* look at `https://crates.io/crates/<name>` whether the crate has arrived.
- *Anything else:* solve it without changing the files of a crate that is published already.

Then run the loop again with the crates that are missing, from the same commit. If a file of a published crate has to change,
choose a new version, begin again with step 1, and yank the old one: `cargo yank --version <old> <name>`.

At the end, `cargo logout`.

## 5. PyPI

twine asks for the token:

```sh
python3 -m venv target/twine && target/twine/bin/pip install twine
target/twine/bin/twine upload --username __token__ $files/*.whl "$files/torch2rust-$version.tar.gz"
```

If it stops in the middle, repeat it with `--skip-existing`. To rehearse, use `--repository testpypi`, for which you need an
account and a token of <https://test.pypi.org>.

After the first release, make a token for the project `torch2rust` alone for the next one.

## 6. Publish the draft

```sh
gh release edit "v$version" --draft=false
```

This also makes the tag, so the branch is no longer needed: `git push origin --delete "check/release-$version"`.

## 7. Check

As somebody who has never seen the repository, in an empty folder:

```sh
python3 -m venv new && new/bin/pip install torch2rust
new/bin/python -c "import torch2rust as torch; print(torch.__version__, torch.ones(2, 3))"

cargo new trial && cd trial && cargo add torch2rust && cargo build --release
```

- The pages <https://pypi.org/project/torch2rust/> and <https://crates.io/crates/torch2rust> show the README with working
  links.
- <https://docs.rs/torch2rust> has the documentation after some minutes. If its build fails, the page of the crate there has
  the log.
- Download the archive for C from the release and run `tests/release/c.sh <archive>`.

Delete both tokens on the pages where you made them. Then say in `docs/tracking/status.md` and in the description of the
repository on GitHub that the version is out.
