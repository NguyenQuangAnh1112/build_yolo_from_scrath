#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

CHECKPOINT="${CHECKPOINT:-model/detector.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
ARGS="${ARGS:-}"

cd "$PROJECT_DIR"

info() {
    printf '%s\n' "$*"
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

resolve_project_path() {
    local path="$1"
    if [[ "$path" = /* ]]; then
        printf '%s\n' "$path"
    else
        printf '%s/%s\n' "$PROJECT_DIR" "$path"
    fi
}

require_command() {
    local command_name="$1"
    local install_hint="$2"

    if ! command -v "$command_name" >/dev/null 2>&1; then
        fail "Missing '$command_name'. $install_hint"
    fi
}

pick_with_zenity() {
    zenity \
        --file-selection \
        --title="Select an image for YOLO prediction" \
        --file-filter="Image files | *.jpg *.jpeg *.png *.bmp *.webp" \
        2>/dev/null
}

pick_with_kdialog() {
    kdialog \
        --title "Select an image for YOLO prediction" \
        --getopenfilename "$HOME" \
        "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
}

pick_with_tkinter() {
    python3 -c '
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.update()
path = filedialog.askopenfilename(
    title="Select an image for YOLO prediction",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
        ("JPEG files", "*.jpg *.jpeg"),
        ("PNG files", "*.png"),
    ],
)
root.destroy()
print(path)
'
}

pick_image() {
    local selected=""

    if command -v zenity >/dev/null 2>&1; then
        selected="$(pick_with_zenity || true)"
    elif command -v kdialog >/dev/null 2>&1; then
        selected="$(pick_with_kdialog || true)"
    elif command -v python3 >/dev/null 2>&1; then
        selected="$(pick_with_tkinter)" || fail "Python tkinter file picker failed. Install zenity, kdialog, or python3-tk."
    else
        fail "No file picker is available. Install zenity, kdialog, or python3 with tkinter."
    fi

    if [[ -z "$selected" ]]; then
        return 2
    fi

    printf '%s\n' "$selected"
}

is_image_file() {
    local path="$1"
    local mime_type=""
    local extension=""

    if command -v file >/dev/null 2>&1; then
        mime_type="$(file --brief --mime-type "$path")"
        [[ "$mime_type" == image/* ]] && return 0
        return 1
    fi

    extension="${path##*.}"
    extension="${extension,,}"
    [[ "$extension" =~ ^(jpg|jpeg|png|bmp|webp)$ ]]
}

open_output_image() {
    local output_path="$1"

    require_command "xdg-open" "Install xdg-utils or open the output image manually: $output_path"
    xdg-open "$output_path" >/dev/null 2>&1 &
}

notify_done() {
    local output_path="$1"

    info "Prediction complete: $output_path"

    if command -v notify-send >/dev/null 2>&1; then
        notify-send "YOLO prediction complete" "$output_path" >/dev/null 2>&1 || true
    fi
}

main() {
    require_command "uv" "Install uv first: https://docs.astral.sh/uv/"

    [[ -f "$PROJECT_DIR/src/build_yolo/cli/predict.py" ]] || fail "predict CLI not found in $PROJECT_DIR/src/build_yolo/cli"

    local checkpoint_path=""
    checkpoint_path="$(resolve_project_path "$CHECKPOINT")"
    [[ -f "$checkpoint_path" ]] || fail "Checkpoint not found: $checkpoint_path"

    local selected_image=""
    local picker_status=0
    set +e
    selected_image="$(pick_image)"
    picker_status=$?
    set -e

    if [[ "$picker_status" -eq 2 ]]; then
        info "No image selected."
        exit 0
    elif [[ "$picker_status" -ne 0 ]]; then
        exit "$picker_status"
    fi

    [[ -f "$selected_image" ]] || fail "Selected file does not exist: $selected_image"
    is_image_file "$selected_image" || fail "Selected file is not an image: $selected_image"

    local output_dir_path=""
    output_dir_path="$(resolve_project_path "$OUTPUT_DIR")"
    mkdir -p "$output_dir_path"

    local timestamp=""
    timestamp="$(date +"%Y%m%d_%H%M%S")"

    local output_path="$output_dir_path/prediction_$timestamp.jpg"
    local extra_args=()
    if [[ -n "$ARGS" ]]; then
        read -r -a extra_args <<< "$ARGS"
    fi

    info "Selected image: $selected_image"
    info "Running prediction..."

    PYTHONPATH="$PROJECT_DIR/src" uv run python -m build_yolo.cli.predict \
        --checkpoint "$checkpoint_path" \
        --image "$selected_image" \
        --output "$output_path" \
        "${extra_args[@]}" \
        "$@"

    notify_done "$output_path"
    open_output_image "$output_path"
}

main "$@"
