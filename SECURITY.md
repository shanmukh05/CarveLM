# Security and privacy

## Report an issue privately

Use the maintainer's [TensorWrites contact link](https://tensorwrites.com) with the subject **CarveLM security report**. Include the version, affected command or API, expected behavior, observed impact and a minimal reproduction using non-sensitive files. Do not attach private checkpoint data, access tokens or a real user archive. Please coordinate disclosure privately before opening a public issue.

## What to protect

| Surface | What an operator should know |
|---|---|
| Weights and lookup | CarveLM provides no encryption. The lookup exposes keys, lengths, locations and hashes. Treat the checkpoint as carrying the full contents of your files. |
| Recovery | `carvelm.restore` contains displaced bits from the base model. Keep it with its matching index. A clean export leaves earlier local copies and Hub history intact. |
| Integrity | Hashes are checked against the supplied index. Anyone able to replace both files and index can supply new hashes. Use a trusted source and pin the revision. |
| Directory operations | Pack only a dedicated, trusted folder. Review the dry run. Visible files can contain secrets even when hidden paths and symlinks are skipped. Avoid changing the folder during packing. |
| Extraction | Use a new directory, check available disk space and inspect files before opening them. The reader treats bytes as data. Do not run recovered programs automatically. |
| Local API | The built-in server binds to loopback and has no authentication. Other local clients can access the archive. Keep it off public interfaces. |
| Remote services | `ask()` sends the question and excerpts to the chosen backend. Scoring sends evaluation text. Review the destination and data before connecting. |
| Publishing | Review the upload plan, including copied model assets, lookup, recovery file and payloads. Keep credentials out of source files, command history and logs. |

Report unexpected writes, unintended file disclosure, path handling errors, integrity bypasses or credential exposure through the private channel above. For ordinary usage questions, see the [usage guide](docs/USAGE.md).
