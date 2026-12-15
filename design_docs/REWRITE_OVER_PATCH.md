# Rewrite over patch

A principle for every change in NeuroPy and neuromap.

## Rule

If a bug cannot be fixed confidently in one round, the logic behind it has decayed: rounds of additions and patches,
with redundancy never trimmed. Do not patch again. Rewrite that part:

1. Read the whole subsystem first: every caller, every path that reaches the behaviour.
2. Reorganize the architecture around one model: one source of truth, one path per concept, no parallel copies.
3. Keep every feature exactly as it was. A rewrite that drops behaviour is a regression, not a cleanup.
4. Delete what the rewrite replaces in the same change: uncalled code, duplicated paths, compatibility shims.
5. Verify end to end, with a real-mouse test for anything interactive, before reporting.

## Why

Each patch on decayed logic fixes one path and breaks another. Repeated small fixes cost more than one clean rewrite,
and the breakage lands in features nobody asked to touch. A clean structure is what makes later changes fast.

## Effort is the signal

Reading the code, tracing the call stacks and writing a fix that stays clear of other features should be easy. When it
feels effortful, that effort is the signal: refactor instead of patching. As features accumulate, rewrite again so the
structure fits the fuller picture they now make, rather than stretching an older one.

## Signs it is time

- the same bug, or the same area, comes back;
- a fix needs a special case for one caller;
- two code paths do the same thing differently (one shows the data, the other does not);
- you cannot say with confidence why the current code fails.
