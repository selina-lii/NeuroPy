# Inference result store: every mode kept, cheap to write and read

## Problem
- Each mode (normal, sub-ms, trough, ripple) has its own `jitter/{tag}_results.npy`, holding every session in one pickled dict. The normal file is about 930 MB.
- `save_pair_results` reads and rewrites the whole file every 10 pairs: about 1.8 GB of IO per checkpoint.
- The neuromap server loads the whole file whenever it changes, even to show one session.
- An entry is about 67 KB. 99% of that is `diagnostics`: ten float64 curves of 801 lags plus int64 `lags_samples`.

## Model
One store per mode, one shard per session:

```
jitter/{tag}/{session}.npy     # {"{ref}_{tgt}_{res}_{seg}": entry}
```

- `cd.pair_results_path(tag, session)` names a shard.
- `save_pair_results(tag)` rewrites only the shards that changed (a dirty set per tag).
- `load_pair_results(tag, sessions=None)` reads only the shards asked for.
- Curves are stored as float32, and `lags_samples` as int32. Readers stay as they are (`np.asarray`), and every field is kept.
- Jitter (`.hkl`) is unchanged.

## Effect
- Checkpoint IO: one session (about 60 MB at float32), not the whole file twice.
- Entry size: about 67 KB → 34 KB.
- The neuromap server loads one session's shard per mode, keyed by shard mtime.

## Web
- The server lists the modes that have a store, and serves the focused session's shard for the chosen mode.
- A mode picker sits next to the existing method picker (conv / inference). It chooses which mode inference draws and sorts by. Defaults to normal.

## Migration
- Back up each `{tag}_results.npy`, then split it into shards with the float32 cast.
- Verify the entry count per session and the estimates (exact), and that the curves match to float32 precision.
- Then remove the monolithic file, keeping the backup.
- Run only once the queue runner is idle: the runner holds the old layout in memory.
