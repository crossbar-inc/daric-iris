# Contributing

Describe a reproducible problem with the application version, repository commit, Windows version, input type and expected and observed behavior. Prefer a small generated input. Inspection packages can include original recordings and file names. Share them only when you have permission.

Develop in `software/iris-fusion` using its lockfiles. Run the public tests and check affected workflows. Preserve exact source reconstruction, validity masks, verification scope and the separation between primary images and processed views. Include a focused regression test for a change that affects these guarantees. [Build and test instructions](software/iris-fusion/README.md)

From the repository root, enable the optional pre-commit guard with `git config core.hooksPath .githooks`. Run `python software/iris-fusion/tools/check_repo_hygiene.py --staged` after staging your change. It checks the exact indexed blobs. The reviewed Daric ZIP is allow-listed by path and SHA-256. Document the provenance, rights and checksum of any proposed replacement before updating that rule.

For the rig, keep `hardware/bom/*.csv` as the master parts lists and update the tables in `docs/rig/` to match. Preview docs changes with `mkdocs serve` and check `mkdocs build --strict` passes. A docs image must be resized (1600 px max) and added to the image allow-list in the hygiene check.

Discuss redistribution rights with the repository owner before contributing third-party source, imagery, layouts or branding.
