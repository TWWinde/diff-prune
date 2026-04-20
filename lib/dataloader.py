import csv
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


def get_local_prompts(dataset_dir, num_samples, prompt_column="prompt"):
    """
    Load prompts from a locally generated dataset directory.

    Expected layout (compatible with
    `/home/dh2121/code/diff-fintune-prune/data/generated_dataset_auto`):

        <dataset_dir>/
            metadata.csv      # header: id,prompt,image_relpath,seed,width,height
            images/...

    Only the `prompt` column is needed for Wanda / OBS-Diff calibration because
    the pipeline runs text-to-image forwards to accumulate activations; images
    are regenerated from the prompts by the diffusion pipeline itself.
    """
    dataset_path = Path(dataset_dir).expanduser()
    csv_path = dataset_path / "metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"metadata.csv not found under {dataset_path}. "
            "Expected a directory containing metadata.csv with a `prompt` column."
        )

    prompts = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or prompt_column not in reader.fieldnames:
            raise ValueError(
                f"{csv_path} has no `{prompt_column}` column; "
                f"found columns: {reader.fieldnames}"
            )
        for row in reader:
            prompt = (row.get(prompt_column) or "").strip()
            if not prompt:
                continue
            prompts.append(prompt)
            if len(prompts) >= num_samples:
                break

    if not prompts:
        raise ValueError(f"No usable prompts parsed from {csv_path}.")

    print(f"Successfully read local CSV: {csv_path}")
    print(f"Extracted {len(prompts)} prompts from local dataset")
    return prompts


def get_loaders(name, num_samples=50):
    if name == "gcc3m":
        return get_gcc3m(num_samples)

    # Treat `name` as a local dataset directory path if it resolves to one.
    candidate = Path(name).expanduser()
    if candidate.is_dir():
        return get_local_prompts(candidate, num_samples)

    # Also accept env-var override for local dataset when passing a short tag.
    if name == "local":
        env_dir = os.environ.get("DIFF_PRUNE_LOCAL_DATASET_DIR")
        if not env_dir:
            raise ValueError(
                "--dataset local requires DIFF_PRUNE_LOCAL_DATASET_DIR env var "
                "pointing at a directory with metadata.csv."
            )
        return get_local_prompts(env_dir, num_samples)

    raise ValueError(f"Unknown dataset: {name}")
