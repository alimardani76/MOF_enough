"""Export the requested sealed evidence and verify the frozen comparison rules."""
import argparse
import ast
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "final"
OUTPUT = ROOT / "build" / "evidence"
DESIGN = ROOT / "benchmark" / "design"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, records):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def frozen_functions(*names, **namespace):
    """Load unchanged functions from the frozen source without runner imports."""
    original = ast.parse((ROOT / "benchmark/src/analysis.py").read_text(encoding="utf-8"))
    nodes = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "frozen_analysis.py", "exec"), namespace)
    return tuple(namespace[name] for name in names)


def decision_evidence(sealed):
    rules = json.loads((DESIGN / "analysis_rules.json").read_bytes())
    settings = json.loads((DESIGN / "protocol.json").read_bytes())["analysis"]
    eligible = set(rules["operational_order"])
    partitions = set(rules["primary_recommendation_partition"])
    ks = (100, 500, 1000)
    contrast_path = DATA / "eligible_descriptor_partition_contrasts.csv"
    if sealed is not None:
        fields = ("experiment", "collection", "target", "model", "fold", "partition",
                  "left", "right", "weighting", "rows", "topologies", "delta_r2",
                  "r2_conditional_lo", "r2_conditional_hi")
        keep = [{key: row[key] for key in fields} for row in rows(sealed / "contrasts.csv")
                if row["collection"] == "descriptor_partition" and row["experiment"] == "A"
                and {row["left"], row["right"]} <= eligible]
        save(contrast_path.name, keep)
        contrast_path = OUTPUT / contrast_path.name

    cache = defaultdict(lambda: ({}, {}))
    for row in rows(contrast_path):
        losses, _ = cache[row["target"], row["model"], row["partition"]]
        a, b, weight = row["left"], row["right"], row["weighting"]
        point = float(row["delta_r2"])
        lo = float(row["r2_conditional_lo"]) if row["r2_conditional_lo"] else None
        hi = float(row["r2_conditional_hi"]) if row["r2_conditional_hi"] else None
        assert (a, b, weight) not in losses
        losses[a, b, weight] = (point, hi)
        losses[b, a, weight] = (-point, None if lo is None else -lo)
    assert len(cache) == 27 * 3 * 2 and all(len(losses) == 40 for losses, _ in cache.values())
    for row in rows(DATA / "grouped_atlas.csv"):
        if row["fold"] not in partitions or row["family"] not in eligible:
            continue
        _, recall = cache[row["target"], row["model"], row["fold"]]
        for k in ks:
            recall[row["family"], k] = float(row[f"recall_{k}"])
    assert all(len(recall) == 15 for _, recall in cache.values())
    (recommend,) = frozen_functions("recommend", KS=ks)

    class Records(list):
        add = list.append

    decisions = Records()
    recommend(cache, rules, settings, {"recommendations": decisions, "partition_sensitivity": Records()})
    expected = {(r["target"], float(r["tolerance"])): r for r in rows(DATA / "tolerance_decisions.csv")}
    assert len(decisions) == len(expected) == 81
    for actual in decisions:
        reference = expected[actual["target"], actual["tolerance"]]
        for key in ("regression_family", "regression_eligible", "screening_family",
                    "screening_tied_leaders", "screening_deficit_flag", "primary"):
            assert str(actual[key]) == reference[key], (key, actual, reference)
        penalty = actual["max_screening_penalty"]
        old = reference["max_screening_penalty"]
        assert (penalty is None and not old) or math.isclose(penalty, float(old), abs_tol=1e-14)
    screening = {(r["target"], r["screening_family"]) for r in decisions}
    assert len(screening) == len({target for target, _ in screening}) == 27
    print("Reproduced 81 regression decisions and 27 screening decisions from 3,240 contrasts and stored recall.")


def reference_input(cohort):
    import numpy as np
    import pandas as pd

    columns = json.loads((ROOT / "benchmark/data/column_manifest.json").read_bytes())
    definitions = columns["posthoc_selectivity_definitions"]
    settings = json.loads((DESIGN / "protocol.json").read_bytes())["analysis"]
    rules = json.loads((DESIGN / "analysis_rules.json").read_bytes())
    floor = settings["log_uptake_floor"]
    ordered = ("postcomb", "precomb", "ngp", "landfill")
    expected = (0.72159, 0.99956, 0.99741, 0.99005)
    _, reconstruction = frozen_functions("aligned", "reconstruction", np=np)
    wanted = {d[key] for d in definitions.values() for key in
              ("direct_log_selectivity_target", "numerator_uptake_target", "denominator_uptake_target")}
    for capacity, endpoints in rules["working_capacity_components"].items():
        wanted.update((capacity, *endpoints))
    frame = pd.read_parquet(cohort, columns=sorted(wanted | {"filename", "Crystalnet"}))
    n = len(frame)
    assert n == 255939
    records = []
    for name, known in zip(ordered, expected, strict=True):
        d = definitions[name + "_posthoc_log_selectivity"]
        label = frame[d["direct_log_selectivity_target"]].to_numpy(float)
        num = frame[d["numerator_uptake_target"]].to_numpy(float)
        den = frame[d["denominator_uptake_target"]].to_numpy(float)
        ids = {"structure_id": frame["filename"], "topology": frame["Crystalnet"]}
        proxy, n_num, n_den = reconstruction(pd.DataFrame({**ids, "prediction": num}),
                                              pd.DataFrame({**ids, "prediction": den}),
                                              pd.DataFrame(ids), floor, d["composition_factor"])
        sse = float(np.sum((label - proxy) ** 2))
        tss = float(np.sum((label - label.mean()) ** 2))
        score = 1 - sse / tss
        assert round(score, 5) == known, (name, score)
        records.append(dict(target=d["direct_log_selectivity_target"], numerator=d["numerator_uptake_target"],
                            denominator=d["denominator_uptake_target"], factor=d["composition_factor"],
                            floor_mmol_g=floor, rows=n, numerator_floor_hits=n_num,
                            denominator_floor_hits=n_den, sse=sse, tss=tss, structure_r2=score))
    save("reference_input_selectivity.csv", records)
    capacity = [dict(target=target, high=high, low=low, rows=n,
                     maximum_absolute_difference_mmol_g=float(
                         (frame[target] - (frame[high] - frame[low])).abs().max()))
                for target, (high, low) in rules["working_capacity_components"].items()]
    assert max(r["maximum_absolute_difference_mmol_g"] for r in capacity) < 1e-13
    save("reference_input_capacity.csv", capacity)
    print("Reference-input R2:", [format(r["structure_r2"], ".5f") for r in records])


def selected_comparisons(sealed):
    pairs = [r for r in rows(DATA / "descriptor_contrasts.csv")
             if r["baseline"] == "enriched_interpretable" and r["challenger"] == "geo_plus_rac"
             and r["model"] in {"rf", "lgbm"}]
    part = {(r["target"], r["model"], r["fold"], r["family"]): float(r["recall_100"])
            for r in rows(DATA / "grouped_atlas.csv")}
    gases = {"precomb_CO2_16bar", "precomb_H2_24bar"}
    contrast = [dict(target=r["target"], model=r["model"], partition=r["partition"],
                     weighting=r["weighting"], delta_r2=r["delta_r2"],
                     delta_recall_at_100=part[r["target"], r["model"], r["partition"], "geo_plus_rac"]
                     - part[r["target"], r["model"], r["partition"], "enriched_interpretable"])
                for r in pairs if r["target"] in gases]
    assert len(contrast) == 16
    save("precomb_matched_chemistry.csv", contrast)
    pressure = []
    for gas, larger, smaller in (("CH4", "CH4_5.8bar", "CH4_65bar"), ("CO2", "ngp_CO2_1.0bar", "ngp_CO2_0.1bar")):
        index = {(r["target"], r["model"], r["partition"], r["weighting"]): float(r["delta_r2"]) for r in pairs}
        strata = sorted(key[1:] for key in index if key[0] == larger)
        assert len(strata) == 8
        for model, split, weight in strata:
            a, b = index[larger, model, split, weight], index[smaller, model, split, weight]
            assert a > b
            pressure.append(dict(gas=gas, model=model, partition=split, weighting=weight,
                                 higher_increment_target=larger, higher_increment=a,
                                 lower_increment_target=smaller, lower_increment=b, difference=a - b))
    save("matched_pressure_direction.csv", pressure)

    if sealed is not None:
        records = []
        for label, prefix in (("historical_grouped", "balanced_"), ("alternative_grouped", "alternative_")):
            selected = [r for r in rows(sealed / "reconstruction.csv") if r["target"] == "postcomb_log_selectivity"
                        and r["family"] == "geo_plus_rac" and r["model"] in {"rf", "lgbm"}
                        and r["fold"].startswith(prefix)]
            assert len(selected) == (8 if prefix == "balanced_" else 12)
            for r in selected:
                records.append(dict(partition=label, fold=r["fold"], model=r["model"],
                                    direct_r2=r["direct_structure_r2"], uptake_proxy_r2=r["reconstructed_structure_r2"],
                                    direct_recall_at_100=r["direct_recall_100"],
                                    uptake_proxy_recall_at_100=r["reconstructed_recall_100"]))
        save("postcomb_proxy_screening.csv", records)
    for split in ("historical_grouped", "alternative_grouped"):
        records = [r for r in rows((OUTPUT if sealed is not None else DATA) / "postcomb_proxy_screening.csv") if r["partition"] == split]
        print(split, "paired median R2 and recall gains:",
              median(float(r["direct_r2"]) - float(r["uptake_proxy_r2"]) for r in records),
              median(float(r["direct_recall_at_100"]) - float(r["uptake_proxy_recall_at_100"]) for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, help="Frozen cohort Parquet for the reference-input check")
    parser.add_argument("--sealed", type=Path, help="Sealed master tables for the published compact extracts")
    args = parser.parse_args()
    if args.cohort is not None:
        reference_input(args.cohort)
    decision_evidence(args.sealed)
    selected_comparisons(args.sealed)
