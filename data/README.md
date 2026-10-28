# data/

Everything here is gitignored. Two trees, same layout:

```
data/demo/raw/        MIMIC-IV Clinical Database Demo v2.2 (open access, 100 patients)
data/demo/processed/  pipeline outputs on the demo
data/full/raw/        MIMIC-IV v2.2 (+ ED, Note), credentialed. CLUSTER ONLY.
data/full/processed/  pipeline outputs on full data.            CLUSTER ONLY.
```

On the cluster, `data/full/` may instead be a path set in `MIMIC_FULL_DIR`.

## Rules

- `data/demo/` is the only tree an AI coding tool may read. See `CLAUDE.md`.
- `data/full/` never exists on a laptop. Do not copy it, sync it, or mount it locally.
- Processed outputs from full data are still patient data and follow the same rule.

## Getting the demo

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/demo/raw https://physionet.org/files/mimic-iv-demo/2.2/
```

The demo has the same `hosp/` and `icu/` tables as the full data, so every pipeline script is
developed and tested against it first.
