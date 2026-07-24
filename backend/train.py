#!/usr/bin/env python3
"""大规模训练脚本 —— 喂入十亿级采样点，跨系统跨音阶产电给模型。"""

import sys
import os
import time
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.sample_points import ChaosSampleEngine
from engine.virtual_electricity import VirtualPowerGrid
from engine.training import ModelTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Virtual Music Model 大规模训练")
    parser.add_argument("--points", type=int, default=12_000_000, help="每个组合的采样点数 (默认 12M, 共 6x14=84 组合 = ~1B)")
    parser.add_argument("--batch", type=int, default=500_000, help="批次大小 (默认 500K)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--systems", nargs="*", default=None, help="指定训练的系统 (默认全部 6 个)")
    parser.add_argument("--scales", nargs="*", default=None, help="指定训练的音阶 (默认全部 14 个)")
    parser.add_argument("--output", type=str, default="/workspace/trained_model.json", help="输出路径")
    return parser.parse_args()


def main():
    args = parse_args()

    system_list = args.systems or ModelTrainer.SYSTEMS
    scale_list = args.scales or ModelTrainer.SCALES
    n_combinations = len(system_list) * len(scale_list)
    total_points_est = n_combinations * args.points

    print("=" * 60)
    print("  Virtual Music Model — 大规模训练")
    print("=" * 60)
    print(f"  系统数: {len(system_list)} ({', '.join(system_list)})")
    print(f"  音阶数: {len(scale_list)} ({', '.join(scale_list)})")
    print(f"  组合数: {n_combinations}")
    print(f"  每种组合: {args.points:,} 点")
    print(f"  批次大小: {args.batch:,}")
    print(f"  预估总点: {total_points_est:,} (~{total_points_est / 1e9:.1f}B)")
    print(f"  输出路径: {args.output}")
    print("-" * 60)

    sample_engine = ChaosSampleEngine()
    power_grid = VirtualPowerGrid()
    trainer = ModelTrainer(sample_engine, power_grid)

    last_report = [time.time()]

    def progress_callback(completed, total, overall, batch_progress):
        now = time.time()
        if now - last_report[0] < 2 and completed < total:
            return
        last_report[0] = now
        bar_len = 30
        filled = int(bar_len * overall)
        bar = "[" + "#" * filled + "-" * (bar_len - filled) + "]"
        pct = overall * 100
        print(f"\r  {bar} {pct:5.1f}% | 组合 {completed}/{total} | 批次内 {batch_progress*100:.0f}%", end="", flush=True)

    trainer.set_progress_callback(progress_callback)

    start = time.time()
    print("\n  开始训练...\n")

    model = trainer.train_full(
        points_per_combination=args.points,
        batch_size=args.batch,
        seed=args.seed,
        systems=system_list,
        scales=scale_list,
    )

    elapsed = time.time() - start
    print("\n")
    print("-" * 60)
    print(model.summary())
    print(f"  实际训练耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  吞吐量: {model.total_points / elapsed:.0f} 点/秒")
    print("-" * 60)

    model.save(args.output)
    print(f"  模型已保存: {args.output}")
    print(f"  文件大小: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")
    print("=" * 60)

    return model


if __name__ == "__main__":
    main()
