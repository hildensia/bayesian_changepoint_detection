# Contributing

Read [`AGENTS.md`](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/AGENTS.md)
before you touch the algorithms. It lists the conventions that are easy to get
wrong, such as the two unrelated `StudentT` classes and the index conventions.

## Development setup

Install a [Rust toolchain](https://rustup.rs), 1.85 or later. The editable
install compiles the module `bayesian_changepoint_detection/_native` from
`libbcpd/` with optimization. Run it again after you change Rust code.

```bash
git clone https://github.com/hildensia/bayesian_changepoint_detection.git
cd bayesian_changepoint_detection
python -m venv .venv && source .venv/bin/activate   # or: uv venv && source .venv/bin/activate
pip install -e ".[dev]"                             # or: uv pip install -e ".[dev]"
pre-commit install                                  # runs ruff on each commit
pytest                                              # under a minute on a CPU
```

Before you push, run what CI runs:

```bash
ruff check . && ruff format .
pytest
```

For a change under `libbcpd/`, also run
[the checks of the Rust crates](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/libbcpd/README.md#run-the-checks).

CI also runs the scripts and notebooks in `examples/`, builds the documentation
site, and installs the built wheel in a clean environment. It tests Python 3.9 to
3.13 with the CPU build of PyTorch. Tool settings are in `pyproject.toml`. mypy is
configured but not enforced.

To check the packaging yourself, run
`pip install build twine && python -m build && twine check --strict dist/*`.

## Tests

Tests live in `tests/`, one file per area. To run a subset:

```bash
pytest tests/test_online_detection.py          # one file
pytest -k "multivariate and not slow"          # by name
pytest -m math                                 # only the tests that check the mathematics
pytest -m gpu                                  # only the GPU tests
pytest --cov=bayesian_changepoint_detection    # with coverage
```

Mark every test with exactly one of these two markers. Collection fails
otherwise.

- `math` checks a value against an independent computation, such as `scipy`, an
  exhaustive enumeration, a closed form from a cited paper, or a derivation that
  shares no code with the one under test. These tests fail when the mathematics
  is wrong.
- `behavior` pins what the library does today, such as input validation, device
  handling, detection on synthetic data, and values from an earlier version. These
  tests tell you that behavior changed, not whether the change is correct.

To mark a whole file, use `pytestmark = pytest.mark.math`.

Other rules for tests:

- Say in a comment where a pinned number came from.
- Pass `device="cpu"` unless the test is about devices. The suite is much slower
  on an accelerator.
- Mark a test that needs a GPU with `@pytest.mark.gpu`, and make it skip when
  there is none.
- Register a new marker in `pyproject.toml`, or collection fails. A typo in a
  `-m` expression raises no error and selects nothing, so check the collected
  count.

CI fails when coverage drops below 94% of statements. If your PR raises coverage,
raise the floor in `.github/workflows/ci.yml`. Never lower it to make a PR pass.

## Documentation

The site is in `docs/`, and `mkdocs.yml` configures it. Each topic lives on one
page. The README is a short front page that links to the site, so put new material
in `docs/`.

The home and citing pages include sections of `README.md`. HTML comments such as
`--8<-- [start:intro]` mark those sections. Keep the markers when you edit the
README. The API pages come from the docstrings. The test suite runs the Python
blocks in `README.md` and `docs/*.md`.

```bash
pip install -e ".[docs]"
mkdocs serve            # preview at http://127.0.0.1:8000
mkdocs build --strict   # what CI runs; warnings fail the build
```

A workflow on the maintainer's fork
(`estcarisimo/bayesian_changepoint_detection`, `.github/workflows/pages.yml`)
publishes `master` to <https://estcarisimo.github.io/bayesian_changepoint_detection/>
every day. Run it by hand to publish at once.

## Conventions

- Use American English for identifiers, docstrings, and `AGENTS.md`. To rename a
  public name, keep the old one as a deprecated alias.
- Write NumPy-style docstrings on public functions and classes. Cite the paper and
  equation behind a formula.
- Add a test and a line under `[Unreleased]` in `CHANGELOG.md` for every behavior
  change.
- Follow "Changing the math" in `AGENTS.md` when you change the mathematics.
- Keep PRs small. Do not mix refactors with statistical fixes.

## Making a change

Every change reaches `master` through a pull request, including those from
maintainers and their agents. Never push to `master` directly, and never
force-push to it. To undo something, open a PR that reverts it.

1. Branch from the current `master` with `git switch -c <type>/<short-name>`. The
   types are `fix`, `feat`, `docs`, `perf`, `refactor`, `build`, `ci`, and
   `chore`.
2. Commit in small steps and push the branch to your fork.
3. Open a PR against `hildensia/bayesian_changepoint_detection:master`. Say what
   changes, why, and how you verified it. Include the numbers for a numerical
   change.
4. Request the automated review the repository has enabled, or ask a person. Answer
   every comment with a fix or with the reason it does not apply.
5. Merge when CI is green and the review is done. Squash a single logical change.
   Use a merge commit when the individual commits matter. Then delete the branch.

Merging needs write access to the upstream repository. Branch protection, secrets,
PyPI credentials, and review settings need the repository owner.

## Releasing

1. Bump `version` under `[workspace.package]` in `libbcpd/Cargo.toml`, the only
   place the version lives, and run `cargo check` in `libbcpd/` so that
   `Cargo.lock` follows. The crates and the Python distribution share it. Write
   a pre-release as Cargo does, such as `1.4.0-rc.1`. Maturin converts it to
   `1.4.0rc1`.
2. Move the `[Unreleased]` section of `CHANGELOG.md` under a new
   `[X.Y.Z] — YYYY-MM-DD` heading.
3. Update `version` and `date-released` in `CITATION.cff`, and the version in
   the BibTeX entry of the README.
4. Measure the speed table in `docs/performance.md` again with
   `benchmarks/performance.py --versions current`, as `benchmarks/README.md`
   describes.
5. Open a PR with these changes and merge it.
6. Rehearse. `gh workflow run cd.yml -f target=none -f version=X.Y.Z` builds
   and checks the files and uploads nothing. `version` is the version in the
   sdist name, so write `1.4.0rc1` for the pre-release `1.4.0-rc.1`. With `-f target=testpypi` the
   workflow also uploads them to TestPyPI, and you can install the result in a
   clean environment. TestPyPI accepts a version once.
7. Tag and create the GitHub release on the upstream repository, not on a fork.
   The PyPI publisher is bound to `hildensia/bayesian_changepoint_detection`.
   The tag is `v` and the version of the sdist name, so the tag of the
   pre-release `1.4.0-rc.1` is `v1.4.0rc1`.

    ```bash
    git tag vX.Y.Z && git push <upstream-remote> vX.Y.Z
    gh release create vX.Y.Z --repo hildensia/bayesian_changepoint_detection --generate-notes
    ```

The release starts the `CD` workflow, which runs these steps in order.

1. It calls the `CI` workflow on the tagged commit. A CI job that fails stops
   the release before any upload.
2. It collects the sdist of the `build` job and the four wheels of the
   `wheels` job: Linux x86-64, Linux ARM64, macOS ARM64, and Windows x86-64.
3. It stops unless it has exactly those five files, all of the version in the
   sdist name, and that version equals the tag without the `v`. It also runs
   `twine check --strict`.
4. It uploads the five files to PyPI with Trusted Publishing, which needs no
   stored token.
5. It attaches the five files to the GitHub release.

On a platform without a wheel, `pip` builds the sdist, which needs a Rust
toolchain. The install also needs a Torch wheel for that platform.

The PyPI publisher of `bayesian-changepoint` is configured for this repository
and the `cd.yml` workflow, with the environment left blank. The upload job runs
in the `pypi` GitHub environment, or `testpypi` for rehearsals, so that the
upload shows up under "Deployments" on the repository page. A new distribution
name needs a matching publisher on PyPI before the first upload.

## Reporting issues

Open a GitHub issue with a minimal example. Include the data or a seeded generator,
the likelihood, the hazard or prior, the device, and your Python and PyTorch
versions.

Do not post security problems in a public issue. Follow
[SECURITY.md](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/SECURITY.md).
