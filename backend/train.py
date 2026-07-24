#!/usr/bin/env python3
"""大规模训练脚本 —— 支持极速/完整/混合三种训练模式"""

import sys
import os
import time
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.sample_points import ChaosSampleEngine
from engine.virtual_electricity import VirtualPowerGrid
from engine.training import ModelTrainer
from engine.fast_training import FastTrainer


MODES = ["fast", "full", "mixed"]


def run_fast(args):
    trainer = FastTrainer()

    last_report = [time.time()]

    def progress_callback(completed, total, overall, batch_progress):
        now = time.time()
        if now - last_report[0] < 1 and completed < total:
            return
        last_report[0] = now
        bar_len = 30
        filled = int(bar_len * overall)
        bar = "[" + "#" * filled + "-" * (bar_len - filled) + "]"
        pct = overall * 100
        print(f"\r  {bar} {pct:5.1f}% | 组合 {completed}/{total} | 批次内 {batch_progress*100:.0f}%", end="", flush=True)

    trainer.set_progress_callback(progress_callback)

    systems = args.systems or FastTrainer.SYSTEMS
    scales = args.scales or FastTrainer.SCALES
    n = len(systems) * len(scales)
    total_est = n * args.points

    print("=" * 60)
    print("  Virtual Music Model — 极速训练 (Fast Mode)")
    print("=" * 60)
    print(f"  系统数: {len(systems)} ({', '.join(systems)})")
    print(f"  音阶数: {len(scales)} ({', '.join(scales)})")
    print(f"  组合数: {n}")
    print(f"  每种组合: {args.points:,} 点")
    print(f"  批次大小: {args.batch:,}")
    print(f"  预估总点: {total_est:,} (~{total_est / 1e6:.1f}M)")
    print(f"  输出路径: {args.output}")
    print("-" * 60)

    start = time.time()
    print("\n  开始训练...\n")

    model = trainer.train_full(
        points_per_combination=args.points,
        batch_size=args.batch,
        seed=args.seed,
        systems=systems,
        scales=scales,
    )

    elapsed = time.time() - start
    print("\n")
    print("-" * 60)
    print(model.summary())
    print(f"  极速训练耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  吞吐量: {model.total_points / elapsed:.0f} 点/秒")
    print("-" * 60)

    model.save(args.output)
    print(f"  模型已保存: {args.output}")
    print(f"  文件大小: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")
    print("=" * 60)
    return model


def run_full(args):
    train_file = __import__("train_legacy", fromlist=[""]).train_legacy
    return train_file(args)


def run_mixed(args):
    trainer = FastTrainer()

    last_report = [time.time()]

    def progress_callback(completed, total, overall, batch_progress):
        now = time.time()
        if now - last_report[0] < 1 and completed < total:
            return
        last_report[0] = now
        bar_len = 30
        filled = int(bar_len * overall)
        bar = "[" + "#" * filled + "-" * (bar_len - filled) + "]"
        pct = overall * 100
        print(f"\r  {bar} {pct:5.1f}% | 进度 {completed}/{total}", end="", flush=True)

    trainer.set_progress_callback(progress_callback)

    n = len(FastTrainer.SYSTEMS) * len(FastTrainer.SCALES)
    total_est = n * args.points + args.theory_points

    print("=" * 60)
    print("  Virtual Music Model — 混合训练 (Mixed Mode)")
    print("=" * 60)
    print(f"  混沌组合数: {n} (6系统 × 14音阶)")
    print(f"  每种组合: {args.points:,} 点")
    print(f"  音乐理论点: {args.theory_points:,} 点")
    print(f"  批次大小: {args.batch:,}")
    print(f"  预估总点: {total_est:,} (~{total_est / 1e6:.1f}M)")
    print(f"  输出路径: {args.output}")
    print("-" * 60)

    start = time.time()
    print("\n  开始训练...\n")

    model = trainer.train_mixed(
        chaos_points=args.points,
        theory_points=args.theory_points,
        batch_size=args.batch,
        seed=args.seed,
    )

    elapsed = time.time() - start
    print("\n")
    print("-" * 60)
    print(model.summary())
    print(f"  混合训练耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  吞吐量: {model.total_points / elapsed:.0f} 点/秒")
    print("-" * 60)

    model.save(args.output)
    print(f"  模型已保存: {args.output}")
    print(f"  文件大小: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")
    print("=" * 60)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Virtual Music Model 大规模训练")
    parser.add_argument("--mode", type=str, default="fast", choices=MODES,
                        help="训练模式: fast(极速) / full(完整虚拟电) / mixed(混沌+音乐理论)")
    parser.add_argument("--points", type=int, default=300_000,
                        help="每种组合的混沌采样点数 (fast/mixed 默认 300K)")
    parser.add_argument("--theory-points", type=int, default=3_000_000,
                        help="音乐理论训练点数 (仅 mixed 模式, 默认 3M)")
    parser.add_argument("--batch", type=int, default=500_000,
                        help="批次大小 (默认 500K)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--systems", nargs="*", default=None,
                        help="指定训练的系统 (默认全部 6 个)")
    parser.add_argument("--scales", nargs="*", default=None,
                        help="指定训练的音阶 (默认全部 14 个)")
    parser.add_argument("--output", type=str,
                        default="/workspace/trained_model.json",
                        help="输出路径")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "fast":
        run_fast(args)
    elif args.mode == "mixed":
        run_mixed(args)
    elif args.mode == "full":
        sample_engine = ChaosSampleEngine()
        power_grid = VirtualPowerGrid()
        trainer = ModelTrainer(sample_engine, power_grid)

        last_report = [time.time()]

        def progress_callback(completed, total, overall, batch_progress):
            now = time.time()
            if now - last_report[0] < 1 and completed < total:
                return
            last_report[0] = now
            bar_len = 30
            filled = int(bar_len * overall)
            bar = "[" + "#" * filled + "-" * (bar_len - filled) + "]"
            pct = overall * 100
            print(f"\r  {bar} {pct:5.1f}% | 组合 {completed}/{total} | 批次内 {batch_progress*100:.0f}%", end="", flush=True)

        trainer.set_progress_callback(progress_callback)

        systems = args.systems or ModelTrainer.SYSTEMS
        scales = args.scales or ModelTrainer.SCALES
        n = len(systems) * len(scales)
        total_est = n * args.points

        print("=" * 60)
        print("  Virtual Music Model — 完整训练 (Full Mode)")
        print("=" * 60)
        print(f"  系统数: {len(systems)} ({', '.join(systems)})")
        print(f"  音阶数: {len(scales)} ({', '.join(scales)})")
        print(f"  组合数: {n}")
        print(f"  每种组合: {args.points:,} 点")
        print(f"  批次大小: {args.batch:,}")
        print(f"  预估总点: {total_est:,} (~{total_est / 1e9:.1f}B)")
        print(f"  输出路径: {args.output}")
        print("-" * 60)

        start = time.time()
        print("\n  开始训练...\n")

        model = trainer.train_full(
            points_per_combination=args.points,
            batch_size=args.batch,
            seed=args.seed,
            systems=systems,
            scales=scales,
        )

        elapsed = time.time() - start
        print("\n")
        print("-" * 60)
        print(model.summary())
        print(f"  完整训练耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
        print(f"  吞吐量: {model.total_points / elapsed:.0f} 点/秒")
        print("-" * 60)

        model.save(args.output)
        print(f"  模型已保存: {args.output}")
        print(f"  文件大小: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")
        print("=" * 60)


if __name__ == "__main__":
    main()
