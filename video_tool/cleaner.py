# -*- coding: utf-8 -*-
"""功能二：以「带标签图片」文件夹为基准，同步清理「原图」文件夹。

用户手动删除部分带标签图片后，本模块找出原图文件夹中已经没有对应标注图的
那些原图，并移除它们，使两个文件夹一一对应。默认移动到备份目录而非彻底删除。
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .utils import LogFn, list_images, noop_log


@dataclass
class CleanConfig:
    labeled_dir: str = ""
    images_dir: str = ""
    mode: str = "trash"          # trash = 移动到备份目录；delete = 彻底删除
    backup_root: str = ""        # 留空则使用 images_dir 同级的 _discarded
    also_remove_orphan_labels: bool = False


@dataclass
class CleanPlan:
    to_remove: list[Path] = field(default_factory=list)
    kept: list[Path] = field(default_factory=list)
    orphan_labeled: list[Path] = field(default_factory=list)
    labeled_count: int = 0
    images_count: int = 0

    @property
    def summary(self) -> str:
        return (
            f"带标签图片 {self.labeled_count} 张，原图 {self.images_count} 张；"
            f"将移除原图 {len(self.to_remove)} 张，保留 {len(self.kept)} 张，"
            f"孤立标注图 {len(self.orphan_labeled)} 张"
        )


def scan(cfg: CleanConfig) -> CleanPlan:
    """只做扫描，不改动任何文件。"""
    labeled = list_images(cfg.labeled_dir)
    images = list_images(cfg.images_dir)
    labeled_stems = {f.stem for f in labeled}
    image_stems = {f.stem for f in images}

    to_remove = [f for f in images if f.stem not in labeled_stems]
    kept = [f for f in images if f.stem in labeled_stems]
    orphan = [f for f in labeled if f.stem not in image_stems]
    return CleanPlan(
        to_remove=to_remove, kept=kept, orphan_labeled=orphan,
        labeled_count=len(labeled), images_count=len(images),
    )


def apply(plan: CleanPlan, cfg: CleanConfig, log: LogFn = noop_log,
          pause_gate=None) -> dict:
    """执行清理。返回统计字典。pause_gate 可选，支持网页界面暂停 / 恢复。"""
    stats = {"removed": 0, "failed": 0, "backup": "", "orphan_removed": 0}

    if cfg.mode == "trash":
        root = Path(cfg.backup_root) if cfg.backup_root else \
            Path(cfg.images_dir).parent / "_discarded"
        dest = root / time.strftime("%Y%m%d_%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        stats["backup"] = str(dest)
        log(f"备份目录：{dest}")
    else:
        dest = None
        log("模式：彻底删除（不可恢复）")

    for f in plan.to_remove:
        if pause_gate is not None:
            pause_gate.wait()
        try:
            if dest is not None:
                target = dest / f.name
                # 避免同名覆盖
                i = 1
                while target.exists():
                    target = dest / f"{f.stem}_{i}{f.suffix}"
                    i += 1
                shutil.move(str(f), str(target))
            else:
                f.unlink()
            stats["removed"] += 1
        except Exception as e:
            stats["failed"] += 1
            log(f"[失败] {f.name}: {e}")

    if cfg.also_remove_orphan_labels and plan.orphan_labeled:
        for f in plan.orphan_labeled:
            try:
                f.unlink()
                stats["orphan_removed"] += 1
            except Exception as e:
                log(f"[失败] 孤立标注图 {f.name}: {e}")

    log(f"完成：移除原图 {stats['removed']} 张，失败 {stats['failed']} 张，"
        f"保留 {len(plan.kept)} 张")
    return stats
