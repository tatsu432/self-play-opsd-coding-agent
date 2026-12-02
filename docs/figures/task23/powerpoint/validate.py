"""Load committed figure data and verify the native objects in the generated decks."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent
METHODS = ("Initial", "Control", "A", "B", "C", "D")
SEEDS = (2026, 2027)
CONTRASTS = ("A − Control", "B − A", "B − Control", "C − B", "D − C", "D − B")
EPISODES = (0, 64, 128, 256, 384, 512)
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
CT = "{http://schemas.openxmlformats.org/package/2006/content-types}"
EMU = 914400
WIDTH = 12192000
HEIGHT = 6858000
for prefix, uri in (("p", P), ("a", A)):
    ET.register_namespace(prefix, uri[1:-1])
ET.register_namespace("", CT[1:-1])

ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    require(
        math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9), f"{label}: {actual} != {expected}"
    )


def csv_rows(name):
    with (SOURCES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ratio(count, total):
    return 100 * count / total


def load_data():
    stats = json.loads((SOURCES / "statistics.json").read_text())
    illustration = json.loads((HERE / "illustrations.json").read_text())
    cells = stats["cells"]
    design = {r["method"]: r for r in csv_rows("table-1-design.csv")}
    primary = {}
    for row in csv_rows("table-2-main.csv"):
        method = row["method"]
        scores = {}
        for seed in SEEDS:
            count, total = map(int, row[f"{seed} primary_final"].split("/"))
            require(total == 64, f"{method}: primary denominator")
            score = cells[f"{seed}-{method}"]["scores"]["primary_final"]
            require((count, total) == (score["verified"], score["count"]), "primary count")
            scores[seed] = ratio(count, total)
        avg = mean(scores.values())
        equal(avg, float(row["mean_percent"]), f"{method} mean")
        primary[method] = {"seeds": scores, "mean": avg}
    require(tuple(primary) == METHODS, "primary methods or order")

    contrasts = {}
    for row in csv_rows("table-3-contrasts.csv"):
        if row["split"] != "primary_final":
            continue
        name = row["contrast"]
        hi, lo = name.split(" − ")
        delta, low, high = (
            float(row[k])
            for k in ("checkpoint_average_pp", "conditional_95_low", "conditional_95_high")
        )
        equal(delta, primary[hi]["mean"] - primary[lo]["mean"], name)
        for seed in SEEDS:
            equal(
                float(row[f"{seed}_pp"]),
                primary[hi]["seeds"][seed] - primary[lo]["seeds"][seed],
                name,
            )
        check = stats["contrasts"][name]["primary_final"]
        equal(delta, check["difference_pp"], name)
        equal(low, check["ci95_pp"][0], name)
        equal(high, check["ci95_pp"][1], name)
        contrasts[name] = {"mean": delta, "low": low, "high": high}
    require(set(contrasts) == set(CONTRASTS), "primary contrasts")

    paired = [
        cells[f"{seed}-{method}"]["alignment"]["by_outcome"]
        for seed in SEEDS
        for method in ("C", "D")
    ]
    outcomes = {}
    for label in ("all", "all_failed", "mixed", "all_successful"):
        records = [cell[label] for cell in paired]
        outcomes[label] = {
            "count": sum(r["count"] for r in records),
            **{arm: sum(r["arms"][arm]["near_zero"] for r in records) for arm in ("C", "D")},
            "positive_d": sum(r["arms"]["D"]["positive_cosines"] for r in records),
        }
    require(outcomes["all"]["count"] == 512, "paired diagnostic denominator")
    for key, total in outcomes["all"].items():
        require(
            total == sum(row[key] for label, row in outcomes.items() if label != "all"),
            f"paired diagnostic totals: {key}",
        )
    require(all(r["all"]["count"] == 128 for r in paired), "paired record counts")

    strength = {seed: {} for seed in SEEDS}
    steps = []
    for row in csv_rows("table-4-mechanisms.csv"):
        method, seed = row["method"], int(row["seed"])
        cell = cells[f"{seed}-{method}"]["training"]
        equal(int(row["steps"]), cell["optimizer_steps"], "optimizer steps")
        steps.append(int(row["steps"]))
        if method in ("A", "B"):
            value = float(row["weighted_opsd_to_rl"])
            equal(value, cell["median_weighted_ratio"], "weighted OPSD-to-RL norm")
            strength[seed][method] = value

    budget_rows = {row["configuration"]: row for row in csv_rows("sensitivity.csv")}
    budget = {}
    for mode in ("original", "relaxed"):
        means = {}
        for method in METHODS:
            scores = {}
            for seed in SEEDS:
                config = f"{seed}-{method}"
                row = budget_rows[config]
                count, total = int(row[f"{mode}_verified"]), int(row["total"])
                scores[seed] = ratio(count, total)
                if mode == "original":
                    equal(scores[seed], primary[method]["seeds"][seed], "original cap")
                    expected_time = cells[config]["scores"]["primary_final"]["mean_seconds"]
                else:
                    check = stats["followup"]["relaxed"]["cells"][config]
                    require(
                        (count, total) == (check["verified"], check["count"]), "relaxed cap count"
                    )
                    expected_time = check["mean_episode_seconds"]
                equal(float(row[f"{mode}_mean_seconds"]), expected_time, "inference runtime")
            means[method] = mean(scores.values())
        budget[mode] = {
            "cap": int(design["B"]["max_turn_generated_tokens"]) if mode == "original" else 6144,
            "means": means,
            "verified": sum(int(r[f"{mode}_verified"]) for r in budget_rows.values()),
            "count": sum(int(r["total"]) for r in budget_rows.values()),
            "seconds": mean(float(r[f"{mode}_mean_seconds"]) for r in budget_rows.values()),
            "contrast": means["B"] - means["Control"],
        }

    transfer = {cohort: {} for cohort in ("ood_source", "ood_complexity")}
    transfer_rows = {
        (r["cohort"], r["configuration"]): r for r in csv_rows("independent-transfer.csv")
    }
    for cohort, methods in transfer.items():
        for method in METHODS:
            counts, scores = {}, {}
            for seed in SEEDS:
                config = f"{seed}-{method}"
                row = transfer_rows[cohort, config]
                count, total = int(row["verified"]), int(row["total"])
                check = stats["followup"]["ood"][cohort]["cells"][config]
                require((count, total) == (check["verified"], check["count"]), "transfer count")
                require(total == (17 if cohort == "ood_source" else 32), "transfer denominator")
                counts[seed], scores[seed] = count, ratio(count, total)
            methods[method] = {
                "seeds": scores,
                "mean": mean(scores.values()),
                "counts": counts,
                "total": total,
            }

    curves = {}
    for method in METHODS[1:]:
        scores = {}
        for seed in SEEDS:
            records = cells[f"{seed}-{method}"]["curves"]
            require(tuple(r["episodes"] for r in records) == EPISODES, "development checkpoints")
            for row in records:
                require(row["count"] == 24, "development denominator")
                equal(row["rate"], row["verified"] / row["count"], "development accuracy")
            scores[seed] = [ratio(r["verified"], r["count"]) for r in records]
        curves[method] = {
            "seeds": scores,
            "mean": [mean(scores[seed][i] for seed in SEEDS) for i in range(len(EPISODES))],
        }
    return {
        "primary": primary,
        "contrasts": {k: contrasts[k] for k in CONTRASTS},
        "outcomes": outcomes,
        "strength": strength,
        "budget": budget,
        "transfer": transfer,
        "curves": curves,
        "episodes": EPISODES,
        "design": design,
        "steps": [min(steps), max(steps)],
        "illustration": illustration,
    }


def name(node):
    prop = node.find(f"./*/{P}cNvPr")
    return "" if prop is None else prop.get("name", "")


def transform(node):
    for key in (f"./{P}spPr/{A}xfrm", f"./{P}xfrm", f"./{P}grpSpPr/{A}xfrm"):
        found = node.find(key)
        if found is not None:
            return found
    raise ValueError(f"No transform for {name(node)}")


def bounds(node):
    xfm = transform(node)
    off, ext = xfm.find(f"{A}off"), xfm.find(f"{A}ext")
    return tuple(map(int, (off.get("x"), off.get("y"), ext.get("cx"), ext.get("cy"))))


def group_slides(source, output):
    """Place contiguous named objects within native, identity-transform PowerPoint groups."""
    with ZipFile(source) as original, ZipFile(output, "w", ZIP_DEFLATED) as built:
        for entry in original.namelist():
            data = original.read(entry)
            if entry == "[Content_Types].xml":
                types = ET.fromstring(data)
                for override in types.findall(f"{CT}Override"):
                    if override.get("PartName").lstrip("/") not in original.NameToInfo:
                        types.remove(override)
                ET.SubElement(
                    types,
                    f"{CT}Override",
                    PartName="/ppt/theme/theme2.xml",
                    ContentType="application/vnd.openxmlformats-officedocument.theme+xml",
                )
                data = ET.tostring(types, encoding="utf-8", xml_declaration=True)
            if entry == "ppt/notesMasters/_rels/notesMaster1.xml.rels":
                # PowerPoint loads notes and slides through separate theme parts.
                data = data.replace(b"theme1.xml", b"theme2.xml")
            if entry == "ppt/presentation.xml":
                presentation = ET.fromstring(data)
                masters = presentation.find(f"{P}notesMasterIdLst")
                slides = presentation.find(f"{P}sldIdLst")
                # PresentationML orders the notes master list before the slides.
                presentation.remove(masters)
                presentation.insert(list(presentation).index(slides), masters)
                data = ET.tostring(presentation, encoding="utf-8", xml_declaration=True)
            if re.fullmatch(r"ppt/slides/slide\d+\.xml", entry):
                slide = ET.fromstring(data)
                # PptxGenJS repeats paragraph properties between styled runs.
                # PowerPoint requires a single properties record before those runs.
                for paragraph in slide.iter(f"{A}p"):
                    properties = paragraph.findall(f"{A}pPr")
                    for duplicate in properties[1:]:
                        paragraph.remove(duplicate)
                tree = slide.find(f"./{P}cSld/{P}spTree")
                for index, prop in enumerate(tree.iter(f"{P}cNvPr"), 1):
                    prop.set("id", str(index))
                max_id = index
                for node in tree:
                    if name(node).split("::")[-1].startswith("Connector "):
                        node.tag = f"{P}cxnSp"
                        nv = node.find(f"{P}nvSpPr")
                        nv.tag = f"{P}nvCxnSpPr"
                        spec = nv.find(f"{P}cNvSpPr")
                        spec.tag = f"{P}cNvCxnSpPr"
                        spec.attrib.clear()
                        spec[:] = []
                groups = {}
                for node in tree:
                    if "::" in name(node):
                        group, _ = name(node).split("::", 1)
                        groups.setdefault(group, []).append(node)
                for label, nodes in groups.items():
                    if len(nodes) < 2:
                        continue
                    start = list(tree).index(nodes[0])
                    require(
                        list(tree)[start : start + len(nodes)] == nodes, f"disjoint group {label}"
                    )
                    rects = [bounds(n) for n in nodes]
                    x, y = min(r[0] for r in rects), min(r[1] for r in rects)
                    w = max(r[0] + r[2] for r in rects) - x
                    h = max(r[1] + r[3] for r in rects) - y
                    max_id += 1
                    group = ET.Element(f"{P}grpSp")
                    nv = ET.SubElement(group, f"{P}nvGrpSpPr")
                    ET.SubElement(nv, f"{P}cNvPr", id=str(max_id), name=label)
                    ET.SubElement(nv, f"{P}cNvGrpSpPr")
                    ET.SubElement(nv, f"{P}nvPr")
                    xfm = ET.SubElement(ET.SubElement(group, f"{P}grpSpPr"), f"{A}xfrm")
                    for tag, attrs in (
                        ("off", {"x": x, "y": y}),
                        ("ext", {"cx": w, "cy": h}),
                        ("chOff", {"x": x, "y": y}),
                        ("chExt", {"cx": w, "cy": h}),
                    ):
                        ET.SubElement(xfm, f"{A}{tag}", {k: str(v) for k, v in attrs.items()})
                    for node in nodes:
                        tree.remove(node)
                        group.append(node)
                    tree.insert(start, group)
                data = ET.tostring(slide, encoding="utf-8", xml_declaration=True)
            built.writestr(entry, data)
        built.writestr("ppt/theme/theme2.xml", original.read("ppt/theme/theme1.xml"))


def verify_table(node, data):
    table = node.find(f".//{A}tbl")
    if table is None:
        return
    values = [
        ["".join(t.text or "" for t in cell.iter(f"{A}t")) for cell in row.findall(f"{A}tc")]
        for row in table.findall(f"{A}tr")
    ]
    if name(node) == "Configuration table":
        design = data["design"]
        rewards = (
            "Difficulty",
            "Difficulty",
            "Difficulty",
            "RL gradient alignment",
            "RL + OPSD gradient alignment",
        )
        expected = [
            [m, design[m]["student_objective"], rewards[i]] for i, m in enumerate(METHODS[1:])
        ]
        require(values[1:] == expected, "configuration table definitions")
    elif name(node) == "Paired diagnostics by rollout outcome":
        outcomes = data["outcomes"]
        for index, label in enumerate(("all_failed", "mixed", "all_successful", "all"), 1):
            expected = [outcomes[label][k] for k in ("count", "C", "D", "positive_d")]
            require(
                list(map(int, values[index][1:])) == expected, f"paired diagnostic table {label}"
            )
    elif name(node) == "Mean accuracy by generation cap":
        require(len(values) == len(METHODS) + 1, "budget table number of rows")
        for index, method in enumerate(METHODS, 1):
            row = values[index]
            require(row[0] == method, "budget table method")
            for i, mode in enumerate(("original", "relaxed"), 1):
                expected = data["budget"][mode]["means"][method]
                require(row[i] == f"{expected:.2f}%", f"budget table {method}, {mode}")


def verify_deck(path, pages, audit, data):
    with ZipFile(path) as archive:
        require(archive.testzip() is None, f"{path.name}: ZIP integrity")
        require(
            not any(
                not n.endswith("/") and n.startswith(("ppt/media/", "ppt/charts/"))
                for n in archive.namelist()
            ),
            f"{path.name}: expected shape-based charts and no embedded media",
        )
        types = ET.fromstring(archive.read("[Content_Types].xml"))
        require(
            all(
                n.get("PartName").lstrip("/") in archive.NameToInfo
                for n in types.findall(f"{CT}Override")
            ),
            f"{path.name}: missing declared part",
        )
        root = ET.fromstring(archive.read("ppt/presentation.xml"))
        size = root.find(f"{P}sldSz")
        require((int(size.get("cx")), int(size.get("cy"))) == (WIDTH, HEIGHT), "16:9 canvas")
        slides = root.find(f"{P}sldIdLst")
        require(len(slides) == len(pages), f"{path.name}: slide count")
        total = {
            "groups": 0,
            "tables": 0,
            "connectors": 0,
            "text_runs": 0,
            "geometry_checks": 0,
            "label_checks": 0,
        }
        for page in pages:
            number = page["page"]
            key = f"{path.name}:{number}"
            root = ET.fromstring(archive.read(f"ppt/slides/slide{number}.xml"))
            require(not list(root.iter(f"{P}pic")), f"{key}: embedded picture")
            shapes = {
                name(n): n
                for n in root.iter()
                if n.tag in (f"{P}sp", f"{P}cxnSp", f"{P}grpSp", f"{P}graphicFrame")
            }
            require(
                len(shapes)
                == sum(
                    n.tag in (f"{P}sp", f"{P}cxnSp", f"{P}grpSp", f"{P}graphicFrame")
                    for n in root.iter()
                ),
                f"{key}: duplicate shape names",
            )
            ids = [n.get("id") for n in root.iter(f"{P}cNvPr")]
            require(len(ids) == len(set(ids)), f"{key}: duplicate OOXML object IDs")
            text = []
            for run in root.iter(f"{A}r"):
                value = run.findtext(f"{A}t")
                require(value is not None, f"{key}: text missing")
                font = run.find(f"./{A}rPr/{A}latin")
                require(
                    font is not None and font.get("typeface") == "Arial",
                    f"{key}: Arial for {value}",
                )
                text.append(value)
            require(page["title"] in text, f"{key}: figure title")
            for node in shapes.values():
                x, y, w, h = bounds(node)
                require(
                    x >= -2 and y >= -2 and x + w <= WIDTH + 2 and y + h <= HEIGHT + 2,
                    f"{key}: object outside slide: {name(node)}",
                )
            for node in shapes.values():
                if node.tag == f"{P}graphicFrame":
                    verify_table(node, data)
            tables = len(list(root.iter(f"{A}tbl")))
            require(tables == page["native_tables"], f"{key}: native table count")
            groups = len(list(root.iter(f"{P}grpSp")))
            require(groups >= 1, f"{key}: native subgroup missing")
            connectors = len(list(root.iter(f"{P}cxnSp")))
            if page.get("framework"):
                require(
                    connectors >= 8 and root.find(f".//{A}tailEnd") is not None,
                    f"{key}: editable framework connectors and arrowheads",
                )
            geometry_count = label_count = 0
            for mark in audit.get(key, []):
                node = shapes.get(mark["name"])
                require(node is not None, f"{key}: missing plotted object {mark['name']}")
                if "text" in mark:
                    value = "".join(run.text or "" for run in node.iter(f"{A}t"))
                    require(value == mark["text"], f"{key}: numeric label {mark['name']}")
                    label_count += 1
                    continue
                geometry_count += 1
                x, y, w, h = (v / EMU for v in bounds(node))
                actual = {
                    "top": y,
                    "bottom": y + h,
                    "left": x,
                    "right": x + w,
                    "center_x": x + w / 2,
                    "center_y": y + h / 2,
                }[mark["anchor"]]
                origin, length, low, high = mark["scale"]
                offset = length * (mark["value"] - low) / (high - low)
                expected = origin - offset if mark["vertical"] else origin + offset
                require(abs(actual - expected) < 0.000025, f"{key}: plot coordinate {mark['name']}")
            for key_name, n in (
                ("groups", groups),
                ("tables", tables),
                ("connectors", connectors),
                ("text_runs", len(text)),
                ("geometry_checks", geometry_count),
                ("label_checks", label_count),
            ):
                total[key_name] += n
        return {"pages": len(pages), **total}


def check(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for relative, sha in manifest["source_sha256"].items():
        source = folder / relative
        require(
            hashlib.sha256(source.read_bytes()).hexdigest() == sha, f"Changed source: {relative}"
        )
    data = load_data()
    audit = json.loads(
        subprocess.check_output(["node", str(HERE / "generate.mjs"), "--audit-only"], text=True)
    )
    verified = {
        name: verify_deck(folder / name, pages, audit, data)
        for name, pages in manifest["decks"].items()
    }
    print(json.dumps(verified, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("data", "group", "check"))
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.command == "data":
        json.dump(load_data(), sys.stdout, ensure_ascii=False)
    elif args.command == "group":
        group_slides(*args.paths)
    else:
        check(args.paths[0] if args.paths else HERE)


if __name__ == "__main__":
    main()
