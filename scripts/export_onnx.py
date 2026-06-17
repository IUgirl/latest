"""
Export trained YOLOv11 model to ONNX format for deployment.
"""
import os
import sys
import yaml
import argparse
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models import YOLOv11FoodDetection


def export_onnx(config_path, weights_path, output_path=None, img_size=640, simplify=True, opset=17):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = torch.device('cpu')
    model_cfg = config.get('model', {})

    model = YOLOv11FoodDetection(
        num_classes=model_cfg.get('num_classes', 20),
        backbone_type=model_cfg.get('backbone_type', 'efficientnet_b2'),
        backbone_pretrained=False,
        use_cbam=model_cfg.get('use_cbam', True),
        use_swin=model_cfg.get('use_swin', True),
    ).to(device)

    weights_path = Path(weights_path)
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path

    checkpoint = torch.load(str(weights_path), map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    if output_path is None:
        output_path = weights_path.with_suffix('.onnx')
    else:
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, img_size, img_size, device=device)

    print(f"Exporting model to ONNX...")
    print(f"  Input shape: (1, 3, {img_size}, {img_size})")
    print(f"  Classes: {model_cfg.get('num_classes', 20)}")
    print(f"  Output: {output_path}")

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['cls_outputs', 'reg_outputs'],
        dynamic_axes={
            'images': {0: 'batch_size'},
            'cls_outputs': {0: 'batch_size'},
            'reg_outputs': {0: 'batch_size'},
        },
    )

    print(f"  ONNX export complete: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")

    if simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify

            print(f"\nSimplifying ONNX model...")
            onnx_model = onnx.load(str(output_path))
            model_sim, ok = onnx_simplify(onnx_model)
            if ok:
                onnx.save(model_sim, str(output_path))
                print(f"  Simplified: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
            else:
                print(f"  Simplification failed, keeping original")
        except ImportError:
            print(f"  Skipping simplification (install onnxsim: pip install onnxsim)")
        except Exception as e:
            print(f"  Simplification error: {e}")

    # Verify
    try:
        import onnxruntime as ort
        print(f"\nVerifying ONNX model...")
        session = ort.InferenceSession(str(output_path))
        outputs = session.run(None, {'images': dummy_input.numpy()})
        print(f"  Output shapes: cls={outputs[0].shape}, reg={outputs[1].shape}")
        print(f"  Verification passed")
    except ImportError:
        print(f"  Skipping verification (install onnxruntime: pip install onnxruntime)")
    except Exception as e:
        print(f"  Verification error: {e}")

    print(f"\nDone!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export model to ONNX')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml')
    parser.add_argument('--weights', type=str, default='weights/best_model.pth')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--no-simplify', action='store_true')
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    export_onnx(
        args.config,
        args.weights,
        args.output,
        args.img_size,
        simplify=not args.no_simplify,
        opset=args.opset,
    )
