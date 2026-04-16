import os
from pathlib import Path

from datasets import load_dataset
import pandas as pd
import warnings

warnings.filterwarnings("ignore", message=".*promote_options.*")
warnings.filterwarnings("ignore", message=".*precompiled_charsmap.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GCC3M_TSV = "Train_GCC-training_with_header.tsv"


def _candidate_gcc3m_paths() -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("OBS_DIFF_GCC3M_TSV")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(REPO_ROOT / "data" / DEFAULT_GCC3M_TSV)
    candidates.append(Path.cwd() / "data" / DEFAULT_GCC3M_TSV)

    deduped: list[Path] = []
    seen = set()
    for path in candidates:
        resolved = path.resolve(strict=False)
        if resolved in seen:
            continue
        deduped.append(path)
        seen.add(resolved)
    return deduped


def _resolve_gcc3m_tsv_path() -> Path:
    tried_paths = _candidate_gcc3m_paths()
    for path in tried_paths:
        if path.exists():
            return path
    tried = ", ".join(str(path) for path in tried_paths)
    raise FileNotFoundError(
        f"GCC3M TSV file not found. Tried: {tried}. "
        "Set OBS_DIFF_GCC3M_TSV to override the dataset path."
    )


def get_gcc3m(num_samples):
    try:
        tsv_path = _resolve_gcc3m_tsv_path()
        df = pd.read_csv(tsv_path, sep="\t", encoding="utf-8")
        print(f"Successfully read TSV file: {tsv_path}")
        print(f"Total number of rows: {len(df)}")
        print(f"Column names: {list(df.columns)}")

        prompts = df["caption"].head(num_samples).tolist()
        print(f"Extracted {len(prompts)} prompts from GCC3M")

        return prompts

    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return []
    except Exception as exc:
        print(f"Error occurred while reading the file: {str(exc)}")
        return []


def get_loaders(name, num_samples=50):
    if name == "gcc3m":
        return get_gcc3m(num_samples)
    raise ValueError(f"Unknown dataset: {name}")
