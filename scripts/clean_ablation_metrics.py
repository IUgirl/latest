"""
清洗消融实验数据：剔除Targets=0的无效类别，重新计算整体指标。
输入: results/ablation/ablation_results.json
输出: results/ablation/ablation_results_cleaned.json + 终端报告
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / 'results' / 'ablation' / 'ablation_results.json'
OUTPUT_PATH = PROJECT_ROOT / 'results' / 'ablation' / 'ablation_results_cleaned.json'


def recalculate_metrics(result):
    """从per_class_metrics中剔除Targets=0的类别，重新计算overall指标"""
    pcm = result['per_class_metrics']
    
    # 统计
    total_classes = len(pcm)
    valid = {k: v for k, v in pcm.items() if v.get('Targets', 0) > 0}
    invalid = {k: v for k, v in pcm.items() if v.get('Targets', 0) == 0}
    n_valid = len(valid)
    n_invalid = len(invalid)
    
    if n_valid == 0:
        print(f"  WARNING: 无有效类别!", file=sys.stderr)
        return result, 0, 0, list(invalid.keys())
    
    # 重新计算整体指标（仅基于有效类别的均值）
    new_overall = {}
    for metric in ['mAP@0.5', 'mAP@0.75', 'AP@0.5:0.95', 'Precision', 'Recall', 'F1']:
        # per_class key 用的是 AP@0.5 而非 mAP@0.5
        pc_key = metric.replace('mAP', 'AP')
        values = [v[pc_key] for v in valid.values() if pc_key in v]
        if values:
            new_overall[metric] = sum(values) / len(values)
    
    # 保留 FPS 和 Avg_Inference_Time_ms（模型级指标，不受类别过滤影响）
    for key in ['FPS', 'Avg_Inference_Time_ms']:
        if key in result['overall_metrics']:
            new_overall[key] = result['overall_metrics'][key]
    
    # 构建新结果
    new_result = {
        'ablation_name': result['ablation_name'],
        'config': result['config'],
        'overall_metrics': new_overall,
        'per_class_metrics': valid,
        'best_val_loss': result['best_val_loss'],
        'epochs_trained': result['epochs_trained'],
        'training_history': result['training_history'],
    }
    
    return new_result, n_valid, n_invalid, list(invalid.keys())


def main():
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"加载消融实验数据: {len(results)} 组配置")
    print(f"原始类别数: {len(results[0]['per_class_metrics'])}")
    print()
    
    cleaned = []
    invalid_classes_set = None
    
    for result in results:
        new_result, n_valid, n_invalid, invalid_names = recalculate_metrics(result)
        cleaned.append(new_result)
        
        if invalid_classes_set is None:
            invalid_classes_set = set(invalid_names)
        
        old_m = result['overall_metrics']
        new_m = new_result['overall_metrics']
        
        print(f"{'='*70}")
        print(f"配置: {result['ablation_name']}")
        print(f"  有效类别: {n_valid} / {n_valid + n_invalid}  (剔除 {n_invalid} 个 Targets=0 的类别)")
        print()
        print(f"  {'指标':<20} {'原始值':>10} {'清洗后':>10} {'变化':>10}")
        print(f"  {'-'*52}")
        for metric in ['mAP@0.5', 'mAP@0.75', 'AP@0.5:0.95', 'Precision', 'Recall', 'F1']:
            old_v = old_m.get(metric, 0)
            new_v = new_m.get(metric, 0)
            delta = new_v - old_v
            sign = '+' if delta >= 0 else ''
            print(f"  {metric:<20} {old_v:>10.4f} {new_v:>10.4f} {sign}{delta:>9.4f}")
        print(f"  {'FPS':<20} {old_m.get('FPS', 0):>10.2f} {new_m.get('FPS', 0):>10.2f}")
        print()
    
    if invalid_classes_set:
        print(f"{'='*70}")
        print(f"被剔除的无效类别 ({len(invalid_classes_set)} 个):")
        for name in sorted(invalid_classes_set):
            print(f"  - {name}")
        print()
    
    # 保存清洗后的JSON
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)
    print(f"清洗后数据已保存: {OUTPUT_PATH}")
    
    # 汇总表
    print()
    print(f"{'='*70}")
    print("消融实验指标汇总 (仅有效类别)")
    print(f"{'='*70}")
    header = f"{'配置':<45} {'mAP@0.5':>9} {'mAP@0.75':>9} {'mAP@.5:.95':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FPS':>8}"
    print(header)
    print("-" * 110)
    
    for r in cleaned:
        m = r['overall_metrics']
        print(
            f"{r['ablation_name']:<45} "
            f"{m.get('mAP@0.5', 0):>9.4f} "
            f"{m.get('mAP@0.75', 0):>9.4f} "
            f"{m.get('AP@0.5:0.95', 0):>10.4f} "
            f"{m.get('Precision', 0):>10.4f} "
            f"{m.get('Recall', 0):>8.4f} "
            f"{m.get('F1', 0):>8.4f} "
            f"{m.get('FPS', 0):>8.1f}"
        )
    print()


if __name__ == '__main__':
    main()
