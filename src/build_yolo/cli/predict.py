import argparse
from pathlib import Path

import torch
from PIL import Image

from build_yolo.data.voc_yolo import image_to_tensor
from build_yolo.inference import decode_predictions, draw_boxes, load_model
from build_yolo.utils import auto_device


def parse_args():
    parser = argparse.ArgumentParser(description="Draw YOLO detection boxes on an image.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--checkpoint", default="model/detector.pth")
    parser.add_argument("--output", default="outputs/prediction.jpg")
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--min-box-size", type=float, default=0.18)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument(
        "--always-draw-best",
        action="store_true",
        help="Draw the highest-scoring prediction even when it is below --threshold.",
    )
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--S", type=int, default=7)
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--C", type=int, default=20)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.B != 2:
        raise ValueError("The current prediction decoder expects B=2.")

    image_path = Path(args.image)
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)

    image = Image.open(image_path).convert("RGB")
    image_width, image_height = image.size

    device = auto_device(args.device)
    model = load_model(checkpoint_path, device, args.S, args.B, args.C)
    image_tensor = image_to_tensor(image, args.image_size).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(image_tensor)

    boxes = decode_predictions(
        predictions,
        image_width,
        image_height,
        S=args.S,
        C=args.C,
        threshold=args.threshold,
        max_boxes=args.max_boxes,
        nms_threshold=args.nms_threshold,
        always_draw_best=args.always_draw_best,
        min_box_size=args.min_box_size,
    )

    output_image = draw_boxes(image, boxes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_image.save(output_path)

    print(f"image: {image_path}")
    print(f"boxes: {len(boxes)}")
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
