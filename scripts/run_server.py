import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def find_latest_weights(weights_dir):
    """Find the latest best_model.pth in experiment subdirectories."""
    weights_dir = Path(weights_dir)
    candidates = []

    # Check root level
    root_best = weights_dir / 'best_model.pth'
    if root_best.exists():
        candidates.append(root_best)

    # Check experiment subdirectories
    for exp_dir in weights_dir.iterdir():
        if exp_dir.is_dir():
            best = exp_dir / 'best_model.pth'
            if best.exists():
                candidates.append(best)

    if not candidates:
        return None

    # Return the most recently modified
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def main():
    parser = argparse.ArgumentParser(description='Start Food Detection API server')
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to model weights (auto-detect if not specified)')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    # Auto-detect weights if not specified
    if args.weights is None:
        weights_dir = Path(__file__).resolve().parent.parent / 'weights'
        args.weights = find_latest_weights(weights_dir)
        if args.weights is None:
            print("ERROR: No model weights found in weights/ directory.")
            print("Please train a model first or specify --weights path.")
            return
        print(f"Auto-detected weights: {args.weights}")
    else:
        weights_path = Path(args.weights)
        if not weights_path.is_absolute():
            weights_path = Path(__file__).resolve().parent.parent / weights_path
            args.weights = str(weights_path)

    os.environ['MODEL_WEIGHTS'] = args.weights
    os.environ['CONF_THRESHOLD'] = str(args.conf)
    os.environ['IOU_THRESHOLD'] = str(args.iou)
    if args.device:
        os.environ['DEVICE'] = args.device

    import uvicorn
    uvicorn.run(
        'backend.app:app',
        host=args.host,
        port=args.port,
        reload=False,
        log_level='info',
    )


if __name__ == '__main__':
    main()
