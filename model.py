"""Train battery-binder screening models from tabular measurements."""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PUBLIC_DATA = DATA / "public-lfp.csv"
DEFAULT_LAB_DATA = DATA / "lab.csv"

ISOCYANATES = ("IPDI", "HMDI", "MDI")
PTMG_GRADES = (500, 800, 1000, 1200, 1500, 2000)
EXTENDERS = ("S–S", "Se–Se")
BATTERIES = {"LFP": "磷酸铁锂", "Li-S": "锂硫", "AZIB": "水系锌"}
INGREDIENTS = {
    "ipdi": "IPDI",
    "ptmg": "PTMG 1000",
    "moca": "MOCA",
    "bdo": "BDO",
    "nmp": "NMP",
    "litfsi": "LiTFSI",
    "catalyst": "DBTDL",
}
PUBLIC_FEATURES = ("ipdi", "moca", "bdo", "nmp")
PUBLIC_TARGET = "rate_1c_mah_g"
METRICS = {
    PUBLIC_TARGET: ("1 C 放电比容量", "mAh/g", 1),
    "peel_n_mm": ("180° 极片剥离", "N/mm", 3),
    "retention_pct": ("循环容量保持率", "%", 1),
    "cycle_final_mah_g": ("末圈放电比容量", "mAh/g", 1),
    "cv_peak_gap_mv": ("CV 对应峰间距", "mV", 1),
    "platform_gap_mv": ("恒流平台电压差", "mV", 1),
}
SOURCE = {
    "title": "CN114497562B · 原文表 2",
    "url": "https://patentimages.storage.googleapis.com/e5/f1/cd/c9475c725ceb16/CN114497562B.pdf#page=10",
    "note": "配方取说明书实施例及对比例，1 C 标签取授权 PDF 第 10 页表 2。",
}
PUBLIC_NOTES = [
    "IPDI · PTMG 1000 · MOCA/BDO · 磷酸铁锂/锂半电池",
    "公开模型按两份已有配方的重量份做理论插值。溶剂和聚合物配比会同时变化。",
    "排除了投料记载冲突的实施例 3、6 及对比例 2。PVDF 配浆口径不同，另列于原文。",
    "原文 500 圈保持率仅作溯源记录。循环图与表的口径有差异，未用于拟合。",
]


def solve(matrix, values):
    """Solve a small positive definite linear system with pivoting."""
    augmented = [row[:] + [value] for row, value in zip(matrix, values)]
    size = len(augmented)
    for column in range(size):
        pivot = max(range(column, size), key=lambda index: abs(augmented[index][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for index, row in enumerate(augmented):
            if index == column:
                continue
            factor = row[column]
            augmented[index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(row, augmented[column])
            ]
    return [row[-1] for row in augmented]


@dataclass
class Ridge:
    center: list
    scale: list
    coefficients: list
    intercept: float

    @classmethod
    def fit(cls, features, targets, alpha=3.0):
        columns = list(zip(*features))
        center = [mean(column) for column in columns]
        scale = [pstdev(column) or 1.0 for column in columns]
        standardized = [
            [(value - mu) / sigma for value, mu, sigma in zip(row, center, scale)]
            for row in features
        ]
        columns = list(zip(*standardized))
        intercept = mean(targets)
        matrix = [
            [
                sum(a * b for a, b in zip(first, second)) + (alpha if i == j else 0)
                for j, second in enumerate(columns)
            ]
            for i, first in enumerate(columns)
        ]
        rhs = [sum(value * (y - intercept) for value, y in zip(col, targets)) for col in columns]
        return cls(center, scale, solve(matrix, rhs), intercept)

    def predict(self, features):
        return self.intercept + sum(
            coefficient * (value - mu) / sigma
            for coefficient, value, mu, sigma in zip(
                self.coefficients, features, self.center, self.scale
            )
        )


@dataclass
class FittedMetric:
    model: Ridge
    n: int
    mae: float
    baseline_mae: float

    @classmethod
    def fit(cls, features, targets):
        model_errors = []
        baseline_errors = []
        for index, (row, actual) in enumerate(zip(features, targets)):
            train_rows = features[:index] + features[index + 1 :]
            train_targets = targets[:index] + targets[index + 1 :]
            model_errors.append(abs(Ridge.fit(train_rows, train_targets).predict(row) - actual))
            baseline_errors.append(abs(mean(train_targets) - actual))
        return cls(Ridge.fit(features, targets), len(targets), mean(model_errors), mean(baseline_errors))

    def summary(self, key):
        return {
            **metric_spec(key),
            "n": self.n,
            "mae": self.mae,
            "baselineMae": self.baseline_mae,
            "method": "岭回归 · 留一配方验证",
        }


def metric_spec(key):
    label, unit, precision = METRICS[key]
    return {"key": key, "label": label, "unit": unit, "precision": precision}


def metric_result(key, fitted=None, value=None, note=""):
    if fitted is None:
        return {
            **metric_spec(key), "n": 0, "mae": None, "baselineMae": None,
            "method": None, "value": None, "note": note,
        }
    return {**fitted.summary(key), "value": value, "note": note}


def read_public(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            row["id"]: {
                "id": row["id"],
                "label": row["label"],
                "ingredients": {key: float(row[key]) for key in INGREDIENTS},
                "observed": {
                    metric: float(row[metric])
                    for metric in (PUBLIC_TARGET, "retention_500_reported_pct")
                },
            }
            for row in csv.DictReader(handle)
        }


def lab_features(isocyanate, mn):
    scale = (mn - 1000) / 1000
    identities = [int(isocyanate == kind) for kind in ISOCYANATES[1:]]
    return [scale, *identities, *(scale * match for match in identities)]


def read_lab(path):
    if not path.exists():
        return {}, 0

    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    protocols = {}
    batches = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"recipe_id", "batch_id", "protocol", "battery", "isocyanate", "ptmg_mn", "extender"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("组内 CSV 缺少配方、批次、测试口径或原料列。")

        for line, row in enumerate(reader, 2):
            try:
                if any(row[key] is None for key in required):
                    raise ValueError("此行缺少配方字段。")
                battery, iso = row["battery"].strip(), row["isocyanate"].strip().upper()
                extender = row["extender"].strip().replace("-", "–")
                protocol, recipe, batch = (
                    row[key].strip() for key in ("protocol", "recipe_id", "batch_id")
                )
                mn = int(row["ptmg_mn"])
                if battery not in BATTERIES or iso not in ISOCYANATES or extender not in EXTENDERS:
                    raise ValueError("无效的电池、异氰酸酯或扩链剂。")
                if mn not in PTMG_GRADES or not (protocol and recipe and batch):
                    raise ValueError("需填写有效的 PTMG 牌号、配方编号、批次和测试口径。")
                group_key = (battery, extender)
                if protocols.setdefault(group_key, protocol) != protocol:
                    raise ValueError("同一电池与扩链剂组需使用同一测试口径。")
                identity = (group_key, iso, mn, batch)
                if identity in batches:
                    raise ValueError("该组合和批次已存在。先汇总同批试条或电芯的测量。")
                for key in METRICS:
                    if key == PUBLIC_TARGET or not (row.get(key) or "").strip():
                        continue
                    target = float(row[key])
                    if not math.isfinite(target) or target < 0:
                        raise ValueError(f"{key} 应为非负有限数值。")
                    groups[group_key][key][(iso, mn)].append(target)
                batches.add(identity)
            except ValueError as error:
                raise ValueError(f"组内 CSV 第 {line} 行：{error}") from error

    trained = defaultdict(dict)
    for group, metrics in groups.items():
        for key, recipes in metrics.items():
            if len(recipes) < 6:
                continue
            features = [lab_features(iso, mn) for iso, mn in recipes]
            targets = [mean(values) for values in recipes.values()]
            trained[group][key] = (FittedMetric.fit(features, targets), recipes, protocols[group])
    return trained, len(batches)


class ScreeningModels:
    def __init__(self, public_path=PUBLIC_DATA, lab_path=DEFAULT_LAB_DATA):
        self.public = read_public(public_path)
        rows = list(self.public.values())
        features = [[row["ingredients"][key] for key in PUBLIC_FEATURES] for row in rows]
        targets = [row["observed"][PUBLIC_TARGET] for row in rows]
        self.public_model = FittedMetric.fit(features, targets)
        self.lab, self.lab_count = read_lab(lab_path)

    def catalog(self):
        return {
            "source": SOURCE,
            "public": {
                "recipes": list(self.public.values()),
                "defaultLeft": "E1",
                "defaultRight": "E2",
                "notes": PUBLIC_NOTES,
            },
            "lab": {
                "batteries": [{"value": value, "label": label} for value, label in BATTERIES.items()],
                "isocyanates": ISOCYANATES,
                "ptmg": PTMG_GRADES,
                "extenders": EXTENDERS,
                "sampleCount": self.lab_count,
            },
            "metrics": [metric_spec(key) for key in METRICS],
            "validation": [self.public_model.summary(PUBLIC_TARGET)],
            "templateUrl": "/lab-template.csv",
        }

    def predict(self, inputs):
        if not isinstance(inputs, dict):
            raise ValueError("配方请求应为 JSON 对象。")
        mode = inputs.get("mode")
        if mode == "public":
            return self.predict_public(inputs)
        if mode == "lab":
            return self.predict_lab(inputs)
        raise ValueError("请选择公开演示或组内方案。")

    def predict_public(self, inputs):
        left, right = inputs.get("left"), inputs.get("right")
        fraction = inputs.get("fraction")
        if not isinstance(left, str) or not isinstance(right, str):
            raise ValueError("请选择两个已公开的配方。")
        if left not in self.public or right not in self.public:
            raise ValueError("请选择两个已公开的配方。")
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("第二个配方的插值权重须在 0% 到 100% 之间。")
        first = self.public[left]["ingredients"]
        second = self.public[right]["ingredients"]
        recipe = {key: first[key] + fraction * (second[key] - first[key]) for key in INGREDIENTS}
        features = [recipe[key] for key in PUBLIC_FEATURES]
        value = self.public_model.model.predict(features)
        metrics = [
            metric_result(
                PUBLIC_TARGET, self.public_model, value,
                "以专利表 2 的 1 C 放电比容量训练。插值点尚需独立实验验证。",
            )
        ]
        for key in METRICS:
            if key == PUBLIC_TARGET:
                continue
            note = "公开来源未给出可用于拟合的同口径测量。"
            if key == "retention_pct":
                note = "专利循环图与表的测试口径需复核，500 圈数值仅保留为来源记录。"
            metrics.append(metric_result(key, note=note))
        message = "已计算 1 C 容量演示值。"
        if self.public_model.mae >= self.public_model.baseline_mae:
            message += "留一验证中，岭回归的误差未低于均值基线。"
        return {
            "status": "partial",
            "message": message,
            "formulation": [
                {"label": label, "value": round(recipe[key], 3), "unit": "份"}
                for key, label in INGREDIENTS.items()
            ],
            "metrics": metrics,
            "context": "磷酸铁锂/锂半电池 · IPDI · PTMG 1000 · MOCA/BDO 体系",
        }

    def predict_lab(self, inputs):
        battery, iso, mn, extender = (
            inputs.get(key) for key in ("battery", "isocyanate", "ptmgMn", "extender")
        )
        if not isinstance(battery, str) or battery not in BATTERIES or iso not in ISOCYANATES:
            raise ValueError("请选择有效的电池和异氰酸酯。")
        if type(mn) is not int or mn not in PTMG_GRADES or extender not in EXTENDERS:
            raise ValueError("请选择有效的 PTMG 牌号和扩链剂。")

        available = self.lab.get((battery, extender), {})
        metrics = []
        protocol = None
        for key in METRICS:
            if key == PUBLIC_TARGET:
                continue
            if key not in available:
                metrics.append(metric_result(key, note="同一测试口径下至少需要 6 种有该指标的配方。"))
                continue
            fitted, recipes, protocol = available[key]
            grades = [grade for kind, grade in recipes if kind == iso]
            value = None
            note = "所选异氰酸酯的实测分子量范围内估计。"
            if grades and min(grades) <= mn <= max(grades):
                estimate = fitted.model.predict(lab_features(iso, mn))
                if estimate >= 0:
                    value = estimate
                    if fitted.mae >= fitted.baseline_mae:
                        note += "当前留一误差未低于均值基线。"
                else:
                    note = "该模型返回无效物理值，需要复核并补充实测。"
            else:
                note = "所选异氰酸酯与分子量超出这项指标的实测覆盖。"
            metrics.append(metric_result(key, fitted, value, note))

        count = sum(metric["value"] is not None for metric in metrics)
        status = "unsupported" if count == 0 else ("prediction" if count == len(metrics) else "partial")
        return {
            "status": status,
            "message": f"已计算 {count} 项组内预测。" if count else "该候选暂无可用实测覆盖。",
            "formulation": [
                {"label": "异氰酸酯", "value": iso, "unit": ""},
                {"label": "PTMG 标称分子量", "value": mn, "unit": "g/mol"},
                {"label": "扩链剂", "value": extender, "unit": ""},
            ],
            "metrics": metrics,
            "context": f"{BATTERIES[battery]} · {protocol or '组内候选'}",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练配方模型，并输出留一验证指标。")
    parser.add_argument("--lab-data", type=Path, default=DEFAULT_LAB_DATA)
    args = parser.parse_args()
    models = ScreeningModels(lab_path=args.lab_data)
    print(json.dumps({
        "公开模型": models.public_model.summary(PUBLIC_TARGET),
        "组内批次": models.lab_count,
        "组内模型": [
            {"电池": battery, "扩链剂": extender, "口径": protocol, **fitted.summary(key)}
            for (battery, extender), metrics in models.lab.items()
            for key, (fitted, _, protocol) in metrics.items()
        ],
    }, ensure_ascii=False, indent=2))
