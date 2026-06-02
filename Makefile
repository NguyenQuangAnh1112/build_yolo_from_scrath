.PHONY: help predict predict-gui predict-file eval-coco eval-voc

export PYTHONPATH := src

help:
	@printf "Commands:\n"
	@printf "  make predict                         Open file picker and run prediction\n"
	@printf "  make predict-file IMAGE=path/to.jpg  Run prediction on a specific image\n"
	@printf "  make predict ARGS='--device cpu'     Pass extra arguments to predict CLI\n"
	@printf "  make eval-coco ARGS='--limit 100'    Evaluate checkpoint on COCO val2017\n"
	@printf "  make eval-voc ARGS='--device cuda'   Evaluate checkpoint on VOC2007 test\n"

predict:
	./predict_image.sh $(ARGS)

predict-gui:
	./predict_image.sh

predict-file:
	@test -n "$(IMAGE)" || (echo "Usage: make predict-file IMAGE=path/to/image.jpg"; exit 1)
	uv run python -m build_yolo.cli.predict --image "$(IMAGE)" $(ARGS)

eval-coco:
	uv run python -m build_yolo.cli.eval_coco $(ARGS)

eval-voc:
	uv run python -m build_yolo.cli.eval_voc $(ARGS)
