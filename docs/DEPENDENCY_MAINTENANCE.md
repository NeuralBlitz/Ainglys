# Dependency maintenance

Root Python dependencies are resolved by the committed uv lock. Dependabot groups related HTTP runtime and test-tooling minor/patch version updates to reduce lockfile merge contention. Major upgrades and unrelated ML/runtime packages remain separately reviewable. Security updates are not included in these version-update groups.

Before merging, confirm the exact PR head passes lockfile, Python, Docker and security checks; after each lockfile change, rebase conflicting upgrades and rerun validation. Do not resolve conflicts by replacing the entire lockfile with an older branch. Maintain Linux CPU PyTorch source selection. Grouped updates still require compatibility review. Existing open PRs may not immediately be regrouped by a configuration change.
