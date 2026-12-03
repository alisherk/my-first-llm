# Standardized Project Gutenberg Corpus
Easily generate a local, up-to-date copy of the Standardized Project Gutenberg Corpus (SPGC).

The Standardized Project Gutenberg Corpus was presented in 

[A standardized Project Gutenberg corpus for statistical analysis of natural language and quantitative linguistics](https://arxiv.org/abs/1812.08092)  
M. Gerlach, F. Font-Clos, arXiv:1812.08092, Dec 2018

acompanied by a 'frozen' version of the corpus (SPGC-2018-07-18) as a Zenodo dataset: 

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.2422560.svg)](https://doi.org/10.5281/zenodo.2422560)

SPGC-2018-07-18 contains the `tokens/` and `counts/` files of all books that were part of Project Gutenbergh (PG) as of Jul 18, 2018, matching exactly those used in the paper. Since then, a few more thousands books have been added to PG, so if you want to exactly reproduce the results of the paper, then you should use SPGC-2018-07-18.

For **most other use cases**, however, you probably want the latest, most recent version of the corpus, in which case you should use this repository to **generate the corpus locally** on your computer. In particular, you will need to generate the corpus locally if you need to work with the original full text files in `raw/` and `text/`, since these are not included in the SPGC-2018-07-18 Zenodo dataset.


## Installation
Install [uv](https://docs.astral.sh/uv/getting-started/installation/). This project requires Python 3.11 or newer; uv can install Python if needed.

From the main project root, enter the `gutenberg` directory:

```bash
cd src/pretraining/gutenberg
```

Install the project's dependencies and download NLTK's sentence tokenizer data:

```bash
uv sync
uv run python -m nltk.downloader -d src/nltk_data punkt_tab
```

## Getting the data
The full download can require tens of gigabytes or more. Check free space with
`df -h .` before starting. To download the full collection, run the following
from the `gutenberg` directory (requires `rsync`):
```
uv run python get_data.py
```
This will download a copy of all UTF-8 books in PG and will create a csv file with metadata (e.g. author, title, year, ...).

Notice that if you already have some of the data, the program will only download those you are missing (we use `rsync` for this). It is hence easy to update the dataset periodically to keep it up-to-date by just running `get_data.py`.

### Download a bounded subset

The full downloader does **not** support a maximum size or book count. Instead,
select individual English books by their Project Gutenberg IDs. From the
`gutenberg` directory, run the following; this example selects three books:

```bash
uv run python - 11 84 1342 <<'PY'
import csv
import subprocess
import sys
from pathlib import Path

ids = sys.argv[1:]
if not ids or any(not book_id.isascii() or not book_id.isdigit() or len(book_id) < 2 for book_id in ids):
    raise SystemExit("Provide numeric Gutenberg IDs with at least two digits.")

raw_dir = Path("data/raw")
metadata_path = Path("metadata/metadata.csv")
for directory in (raw_dir, Path("data/text"), Path("data/tokens"), Path("data/counts")):
    directory.mkdir(parents=True, exist_ok=True)
metadata_path.parent.mkdir(parents=True, exist_ok=True)

if metadata_path.exists():
    with metadata_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        if not fields or not {"id", "language"}.issubset(fields):
            raise SystemExit("Existing metadata must have id and language columns.")
        rows = list(reader)
else:
    fields = ["id", "language"]
    rows = []

for book_id in ids:
    path = "/".join(book_id[:-1])
    source = f"gutenberg.pglaf.org::gutenberg/{path}/{book_id}/{book_id}-0.txt"
    target = raw_dir / f"PG{book_id}_raw.txt"
    subprocess.run(["rsync", "-av", "--ignore-existing", source, str(target)], check=True)
    if not any(row["id"] == f"PG{book_id}" for row in rows):
        rows.append({"id": f"PG{book_id}", "language": "['en']"})

with metadata_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
PY
```

Change the IDs after `python -` to select a different count. For example, the
15-book subset used in this project is:

```text
11 84 1342 98 2701 1661 1400 174 76 1952 43 74 46 345 1260
```

Use only IDs known to be English: the example records `en` in the minimal
metadata needed for processing. Not every book has a `-0.txt` file at this
mirror path; rsync will report an error if it is unavailable. Existing raw
files and metadata rows are not overwritten. If a download fails, correct the
IDs or connection and rerun the command before processing.

There is no exact size cap: book sizes vary. Start with a few IDs and check
`du -sh data metadata` and `df -h .` before adding more. The 15-book subset
used approximately 26 MB after processing, but sizes may change. The data and
metadata are ignored by Git and must be downloaded separately in a fresh clone.


## Processing the data
To process all the data in the `raw/` directory, run
```bash
uv run python process_data.py
```
This will fill in the `text/`, `tokens/` and `counts/` folders.
