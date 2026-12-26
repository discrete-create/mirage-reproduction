"""Report first-five controls from sealed E1 results without generating or rejudging."""

from pathlib import Path
import re

from run_queue import E1_CONTROL_GROUPS, E5_CONTROL_GROUPS, REGISTRY, atomic, digest, read


CONTROL = re.compile(r"(forward_k032|reverse_k032|dose_\d+)_(uniform|norm|high_change)_(\d+)")


def report(model):
    workspace = Path(model["workspace"])
    source = workspace / "results/E1"
    receipt = read(source / "COMPLETE.json")
    summary_path, arms_path = (source / name for name in ("SUMMARY.json", "ARMS.json"))
    inputs = {str(path.relative_to(workspace)): digest(path) for path in (summary_path, arms_path)}
    assert all(receipt["artifacts_sha256"][key] == value for key, value in inputs.items())
    original = read(summary_path)
    rates = original["all"]["rates"]
    panels = {}
    groups = {"top32": 0, "head_count_scan": 0, "rank4": 0}

    for row in read(arms_path)["arms"]:
        side, arm = row["condition"], row["arm"]
        key = f"{side}/{arm}"
        control = CONTROL.fullmatch(arm)
        if control and int(control.group(3)) >= E1_CONTROL_GROUPS:
            continue
        prefix = {"full_top32": "forward_k032", "reverse_top32": "reverse_k032"}.get(arm)
        if control:
            prefix = control.group(1)
        elif arm.startswith("dose_") and arm.endswith("_top"):
            prefix = arm.removesuffix("_top")
        if prefix is None:
            continue
        stage = "head_count_scan" if prefix.startswith("dose_") else "top32"
        groups[stage] += 1
        panel_name = f"{side}/{prefix}"
        panel = panels.setdefault(panel_name, {"controls": {}})
        if control:
            panel["controls"].setdefault(control.group(2), {})[arm] = rates[key]["mirage"]
        else:
            panel["target_mirage"] = rates[key]["mirage"]
            baseline = "R1_neutral" if prefix == "reverse_k032" else "M"
            panel["baseline_mirage"] = rates[f"{side}/{baseline}"]["mirage"]
            panel["n"] = rates[key]["n"]

    groups["rank4"] = sum(key.split("/", 1)[1].startswith("rank4_") for key in rates)
    for name, panel in panels.items():
        sign = -1 if name.endswith("/reverse_k032") else 1
        assert panel["n"] == 2000
        panel["effect_pp"] = sign * 100 * (panel["baseline_mirage"] - panel["target_mirage"])
        panel["control_max_effect_pp"] = {
            family: max(sign * 100 * (panel["baseline_mirage"] - value) for value in values.values())
            for family, values in panel["controls"].items()
        }
    dest = source / "first5"
    atomic(dest / "SUMMARY.json", {"source_sha256": inputs, "rule": "first five control arm IDs from each family",
                                  "groups": groups, "responses": 2000 * sum(groups.values()), "panels": panels})
    lines = [
        f"# {model['directory']} E1｜每类前五组对照", "",
        f"整头双向主实验 {groups['top32']} 组，头数扫描 {groups['head_count_scan']} 组，"
        f"rank‑4 {groups['rank4']} 组。每组 2,000 道留出题。", "",
        "按原始任务表的编号取每类前五组。正向以 MIRAGE 下降为正，反向以 MIRAGE 上升为正。"
        "以下为逐组比较，已封存的原始结果仍保留。", "",
        "| 输入与条件 | 入选头变化（pp） | 同层随机 n／最大变化 | 范数匹配 n／最大变化 | 高变化头 n／最大变化 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, panel in panels.items():
        cells = []
        for family in ("uniform", "norm", "high_change"):
            count = len(panel["controls"].get(family, ()))
            value = panel["control_max_effect_pp"].get(family)
            cells.append(f"{count}／{value:+.2f}" if count else "0／—")
        lines.append(f"| {name} | {panel['effect_pp']:+.2f} | {' | '.join(cells)} |")
    (dest / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    return groups


def report_e5(model):
    workspace = Path(model["workspace"])
    source = workspace / "results/E5"
    receipt = read(source / "COMPLETE.json")
    summary, plan = (source / name for name in ("SUMMARY.json", "ARMS.json"))
    inputs = {str(path.relative_to(workspace)): digest(path) for path in (summary, plan)}
    assert all(receipt["artifacts_sha256"][key] == value for key, value in inputs.items())
    rates = read(summary)["all"]["rates"]
    plan = read(plan)
    reused = {f"{old.split('/')[0]}/{new}" for old, new in plan["reused"].items()}
    panels = {}
    kept = set()
    doc = [
        f"# {model['directory']} E5｜每套名单前五组同层对照", "",
        "固定 T 或 X 的原题 M 作受体，换入同题 R1 输出。每组 2,000 题。"
        "按原任务编号保留每套头名单的前五组随机对照。", "",
        "| 输入 | 头名单 | 原生 MIRAGE | 换头后 MIRAGE | 随机组数 | 随机最大降幅 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for side in ("T", "X"):
        baseline = rates[f"{side}/M"]["mirage"]
        for roster in plan["rosters"]:
            key = f"{side}/{roster}"
            if key not in rates:
                continue
            kept.add(key)
            actual = rates[key]
            controls = {arm: rates[arm]["mirage"] for i in range(E5_CONTROL_GROUPS)
                        if (arm := f"{key}_uniform_{i:03d}") in rates}
            kept.update(controls)
            assert all(rates[arm]["n"] == actual["n"] == 2000 for arm in (key, *controls))
            max_delta = f"{100*(baseline - min(controls.values())):+.2f} pp" if controls else "—"
            panels[key] = {"target_mirage": actual["mirage"], "baseline_mirage": baseline,
                           "controls": controls, "n": actual["n"]}
            doc.append(f"| {side} | {roster} | {baseline:.2%} | {actual['mirage']:.2%} | {len(controls)} | {max_delta} |")
    dest = source / "first5"
    metadata = {"source_sha256": inputs, "rule": "first five same-layer controls per roster",
                "groups_retained": len(kept), "groups_reused_from_e1": len(kept & reused),
                "groups_generated_in_e5": len(kept - reused), "panels": panels}
    atomic(dest / "SUMMARY.json", metadata)
    (dest / "REPORT_ZH.md").write_text("\n".join(doc) + "\n")
    return {key:value for key,value in metadata.items() if key.startswith("groups_")}


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--stage", choices=("E1", "E5"), default="E1")
    args = parser.parse_args()
    for entry in read(REGISTRY)["models"]:
        if entry["key"] in args.models:
            print(entry["key"], (report if args.stage == "E1" else report_e5)(entry))
