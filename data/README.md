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
python scripts/00_download_demo.py --data demo
```

Standard library only, so it runs on any laptop and on the cluster. It fetches the open demo zip
from PhysioNet, places `hosp/` and `icu/` under `data/demo/raw/`, checks that the tables the
pipeline needs are present, and does nothing if they already are. CSVs stay gzipped; pandas reads
them directly and it mirrors the credentialed layout.

The demo has the same `hosp/` and `icu/` tables as the credentialed data, so every pipeline
script is developed and tested against it first.

## Getting the credentialed data (humans, cluster only)

Never scripted in this repo. On the cluster, with your own PhysioNet login, use PhysioNet's
recursive `wget` command from the project page (add `--user` and `--ask-password`, plus
`-nH --cut-dirs=2`) into the `raw/` folder under the path named by the environment variable
in the Rules section above. Repeat for the ED and Note modules if a workstream needs them.
Do not run this from inside any AI coding tool.
