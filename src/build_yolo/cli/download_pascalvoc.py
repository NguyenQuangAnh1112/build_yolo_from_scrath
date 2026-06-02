import argparse
import os
from pathlib import Path


DATASET_SLUG = "aladdinpersson/pascalvoc-yolo"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_env_file(env_file):
    env_path = Path(env_file)
    if not env_path.is_absolute():
        env_path = PROJECT_ROOT / env_path
    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_kaggle_api():
    kaggle_dir = Path.home() / ".kaggle"
    has_env_auth = bool(
        os.getenv("KAGGLE_API_TOKEN")
        or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    )
    has_file_auth = (kaggle_dir / "access_token").exists() or (
        kaggle_dir / "kaggle.json"
    ).exists()
    if not has_env_auth and not has_file_auth:
        raise SystemExit(
            "Missing Kaggle credentials. Upload kaggle.json, run `kaggle auth login`, "
            "or set KAGGLE_API_TOKEN/KAGGLE_USERNAME/KAGGLE_KEY."
        )

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as error:
        raise SystemExit("Missing kaggle package. Run `pip install kaggle`.") from error

    api = KaggleApi()
    api.authenticate()
    return api


def count_files(path, pattern):
    return len(list(path.rglob(pattern))) if path.exists() else 0


def download_full_dataset(output_dir, force=False):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    api = get_kaggle_api()
    api.dataset_download_files(
        DATASET_SLUG,
        path=output_dir,
        force=force,
        quiet=False,
        unzip=True,
    )

    image_count = sum(
        count_files(output_dir / "images", pattern)
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    )
    label_count = count_files(output_dir / "labels", "*.txt")
    csv_count = count_files(output_dir, "*.csv")

    print(f"dataset: {DATASET_SLUG}")
    print(f"output_dir: {output_dir}")
    print(f"images: {image_count}")
    print(f"labels: {label_count}")
    print(f"csv_files: {csv_count}")


def parse_args():
    parser = argparse.ArgumentParser(description="Download full PascalVOC_YOLO dataset.")
    parser.add_argument("--output-dir", default="data/pascalvoc-yolo-full")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    load_env_file(args.env_file)
    download_full_dataset(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
