# Lobotomy project guidance

## Prefer clean breaks

When replacing an internal API, config format, or checkpoint format, prefer a clean break. Update current callers and remove the old implementation in the same migration. Do not add compatibility shims, legacy modes, or fallback readers unless compatibility is an explicit requirement.

Reject unsupported old configs and checkpoints with a clear error where practical. To resume an old training run exactly, use the code revision that created the checkpoint rather than preserving old data-loading behavior in the new implementation.

A clean break does not require one large commit. Develop and test the replacement in small steps without retaining parallel implementations after the cutover.
