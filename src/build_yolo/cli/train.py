import argparse

from build_yolo.training import run_training


def parse_args():
    parser = argparse.ArgumentParser(description="Train object detector on YOLO labels.")
    parser.add_argument("--data-dir", default="data/pascalvoc-yolo-100")
    parser.add_argument("--csv-file", default="100examples.csv")
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--label-dir", default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of training samples. By default, use the full dataset.",
    )
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--S", type=int, default=7)
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--C", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--lambda-box", type=float, default=5.0)
    parser.add_argument("--lambda-obj", type=float, default=1.0)
    parser.add_argument("--lambda-noobj", type=float, default=0.5)
    parser.add_argument("--lambda-class", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--multi-gpu", action="store_true", default=True)
    parser.add_argument("--single-gpu", action="store_false", dest="multi_gpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", default="model/detector.pth")
    return parser.parse_args()


def main():
    run_training(parse_args())


if __name__ == "__main__":
    main()
