"""Prepare publication source data for the six V10 analyses.

Run with the master runtime Python (NumPy and PyArrow). The script reads the
sealed tables and the committed artifacts needed for the existing figures.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import pyarrow.parquet as pq


GEO, COMBINED = "geometry_only", "geo_plus_rac"
ENRICHED = "enriched_interpretable"
PARTITIONS = ("historical_grouped", "alternative_grouped")
WEIGHTS = ("structure", "topology")
NONLINEAR = {"rf", "lgbm"}
SHORTLISTS = (100, 500, 1000)
MARGIN = 0.02
PANELS = {
    "A": ("DB7-ddmof_20014", "CH4_65bar", 3, 34, 9),
    "B": ("DB10-dia_sym_4_mc_si__L_5", "precomb_CO2_16bar", 3, 37758, 10),
    "C": ("DB5-hypotheticalMOF_5040363_1_1_1_15_16_5", "postcomb_CO2_0.015bar", 22, 1606, 1169),
    "D": ("DB12-PAQJUM_freeONLY", "postcomb_log_selectivity", 15956, 1411, 1),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def export(output, filename, rows):
    rows = list(rows)
    with (output / f"{filename}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def score(value):
    return float(value) if value != "" else None


def compare(row, baseline, effect, low, high):
    values = [score(row[key]) for key in (effect, low, high)]
    if row["left"] == baseline:
        return tuple(values)
    return tuple(-v if v is not None else None for v in (values[0], values[2], values[1]))


def partition(fold):
    if fold in PARTITIONS:
        return fold
    if fold.startswith("balanced_"):
        return PARTITIONS[0]
    if fold.startswith("alternative_"):
        return PARTITIONS[1]
    return "random"


def distribution(rows, value, strata):
    groups = defaultdict(list)
    for row in rows:
        if row[value] is not None:
            groups[tuple(row[key] for key in strata)].append(row)
    for key, group in sorted(groups.items()):
        values = [row[value] for row in group]
        intervals = [row for row in group if row["ci_low"] is not None]
        yield dict(zip(strata, key), n=len(values), minimum=min(values),
                   median=median(values), maximum=max(values),
                   positive=sum(v > 0 for v in values),
                   above_0_02=sum(v > MARGIN for v in values),
                   below_minus_0_02=sum(v < -MARGIN for v in values),
                   intervals_available=len(intervals),
                   interval_above_zero=sum(r["ci_low"] > 0 for r in intervals),
                   interval_below_zero=sum(r["ci_high"] < 0 for r in intervals),
                   interval_above_0_02=sum(r["ci_low"] > MARGIN for r in intervals),
                   interval_below_minus_0_02=sum(r["ci_high"] < -MARGIN for r in intervals))


def descriptor_data(atlas, contrasts, families):
    plotted = {(GEO, COMBINED), (GEO, ENRICHED), (ENRICHED, COMBINED)}
    points = {(r["target"], r["model"], r["fold"], r["family"]): r for r in atlas}
    gains = []
    for row in contrasts:
        if row["collection"] != "descriptor_partition":
            continue
        pair = next((p for p in plotted if set(p) == {row["left"], row["right"]}), None)
        if pair is None:
            continue
        target, model, part, w = (row[k] for k in ("target", "model", "partition", "weighting"))
        left, right = pair
        d, lo, hi = compare(row, left, "delta_r2", "r2_conditional_lo", "r2_conditional_hi")
        gains.append(dict(target=target, model=model, partition=part, weighting=w,
                          baseline=left, challenger=right,
                          baseline_r2=points[target, model, part, left][f"{w}_r2"],
                          challenger_r2=points[target, model, part, right][f"{w}_r2"],
                          delta_r2=d, ci_low=lo, ci_high=hi))

    primary = defaultdict(list)
    for row in gains:
        if row["challenger"] == COMBINED and row["baseline"] == GEO:
            primary[row["target"]].append(row)
    regimes = []
    for target, rows in sorted(primary.items()):
        nonlinear = [r for r in rows if r["model"] in NONLINEAR]
        regimes.append(dict(target=target, all_strata=len(rows),
                            all_strata_positive=sum(r["delta_r2"] > 0 for r in rows),
                            nonlinear_strata=len(nonlinear),
                            nonlinear_delta_min=min(r["delta_r2"] for r in nonlinear),
                            nonlinear_delta_max=max(r["delta_r2"] for r in nonlinear),
                            nonlinear_ci_positive=sum(r["ci_low"] > 0 for r in nonlinear),
                            nonlinear_ci_above_0_02=sum(r["ci_low"] > MARGIN for r in nonlinear)))

    switches = []
    for target, model in sorted({(r["target"], r["model"]) for r in atlas}):
        for w in WEIGHTS:
            scores = [{f: float(points[target, model, p, f][f"{w}_r2"]) for f in families}
                      for p in PARTITIONS]
            historical, alternative = (max(d, key=d.get) for d in scores)
            gap_h = scores[0][historical] - scores[0][alternative]
            gap_a = scores[1][alternative] - scores[1][historical]
            delta_h, delta_a = (d[COMBINED] - d[GEO] for d in scores)
            switches.append(dict(target=target, model=model, weighting=w, historical_leader=historical,
                                 alternative_leader=alternative, historical_lead=gap_h,
                                 alternative_lead=gap_a, leader_changed=historical != alternative,
                                 material_leader_reversal=min(gap_h, gap_a) > MARGIN,
                                 historical_geo_rac_delta=delta_h, alternative_geo_rac_delta=delta_a,
                                 geo_rac_sign_reversal=delta_h * delta_a < 0,
                                 material_geo_rac_reversal=delta_h * delta_a < 0
                                 and min(abs(delta_h), abs(delta_a)) > MARGIN))
    return gains, regimes, switches


def transfer_data(metrics):
    groups = defaultdict(list)
    for r in metrics:
        if r["experiment"] == "A" and r["family"] in {GEO, COMBINED} and r["fold"] not in PARTITIONS:
            groups[r["target"], r["model"], r["family"], partition(r["fold"])].append(r)
    for (target, model, family, part), rows in sorted(groups.items()):
        for w in WEIGHTS:
            key = f"{w}_r2"
            raw = [float(r[key]) for r in rows if r[key] != ""]
            if not raw:
                continue
            random = mean(float(r[key]) for r in groups[target, model, family, "random"])
            yield dict(target=target, model=model, family=family, partition=part, weighting=w,
                       folds_scored=len(raw), mean_fold_r2=mean(raw), minimum_fold_r2=min(raw),
                       maximum_fold_r2=max(raw), random_mean_minus_this_mean=random - mean(raw))


def screening_data(screening):
    for row in screening:
        if row["collection"] != "descriptor_partition" or {row["left"], row["right"]} != {GEO, COMBINED}:
            continue
        delta, lo, hi = compare(row, GEO, "delta_recall", "conditional_lo", "conditional_hi")
        left, right = ("left", "right") if row["left"] == GEO else ("right", "left")
        k = int(row["k"])
        yield dict(target=row["target"], model=row["model"], partition=row["partition"], K=k,
                   fold_local_shortlists=int(row["fold_local_shortlists"]),
                   candidate_positions=k * int(row["fold_local_shortlists"]),
                   geo_recall=row[f"{left}_recall"], geo_rac_recall=row[f"{right}_recall"],
                   delta_recall=delta, ci_low=lo, ci_high=hi)


def hpo_data(metrics, contrasts, protocol, configs):
    scores = {(r["target"], r["model"], r["fold"], r["family"], r["search"],
               int(r["sampler_seed"]), int(r["prefix"])): r for r in metrics if r["experiment"] != "A"}
    contexts = [
        ("budget_B", "B", ("expanded", 42, 10), ("expanded", 42, 30), "budget", 42, "10"),
        ("budget_C", "C", ("expanded", 31415, 10), ("expanded", 31415, 30), "budget", 31415, "10"),
        ("seed_10", "BC", ("expanded", 42, 10), ("expanded", 31415, 10), "sampler", 10, "42"),
        ("seed_30", "BC", ("expanded", 42, 30), ("expanded", 31415, 30), "sampler", 30, "42"),
        ("search_space", "C", ("historical", 31415, 10), ("expanded", 31415, 10), "space", 31415, "historical"),
    ]
    lookup = {(r["target"], r["model"], r["fold"], r["experiment"], r["collection"], r["weighting"]): r
              for r in contrasts if r["collection"].startswith(("budget_", "sampler_", "space_"))}
    paired, ranks = [], []
    for label, exp, before, after, factor, suffix, baseline in contexts:
        groups = defaultdict(set)
        for key, current in scores.items():
            target, model, fold, family = key[:4]
            previous_key = (*key[:4], *before)
            if key[-3:] != after or previous_key not in scores:
                continue
            groups[target, model, fold].add(family)
            for w in WEIGHTS:
                row = lookup[target, model, fold, exp, f"{factor}_{family}_{suffix}", w]
                d, lo, hi = compare(row, baseline, "delta_r2", "r2_conditional_lo", "r2_conditional_hi")
                paired.append(dict(factor=label, target=target, model=model, fold=fold, family=family,
                                   weighting=w, baseline_r2=scores[previous_key][f"{w}_r2"],
                                   changed_r2=current[f"{w}_r2"], delta_r2=d, ci_low=lo, ci_high=hi,
                                   baseline_winner_trial_zero_based=configs[previous_key]["winner_trial"],
                                   changed_winner_trial_zero_based=configs[key]["winner_trial"]))
        for (target, model, fold), fs in sorted(groups.items()):
            for w in WEIGHTS:
                values = [{f: float(scores[target, model, fold, f, *ctx][f"{w}_r2"])
                           for f in sorted(fs)} for ctx in (before, after)]
                left, right = (max(d, key=d.get) for d in values)
                gap0, gap1 = values[0][left] - values[0][right], values[1][right] - values[1][left]
                ranks.append(dict(factor=label, target=target, model=model, fold=fold, weighting=w,
                                  n_families=len(fs), baseline_leader=left, changed_leader=right,
                                  baseline_lead=gap0, changed_lead=gap1, leader_changed=left != right,
                                  material_reversal=min(gap0, gap1) > MARGIN))

    capacity = {"rf": {"n_estimators": max, "max_depth": max, "min_samples_leaf": min},
                "lgbm": {"n_estimators": max, "num_leaves": max, "max_depth": max, "min_child_samples": min}}
    boundaries = []
    for (target, model, fold, family, search, seed, budget), job in configs.items():
        current = protocol[f"{search}_search"][model]
        historical = protocol["historical_search"][model]
        for parameter, choose in capacity[model].items():
            bound = choose(current[parameter])
            boundaries.append(dict(target=target, model=model, fold=fold, family=family, search=search,
                                   sampler_seed=seed, budget=budget, parameter=parameter,
                                   selected_value=job["params"][parameter], capacity_boundary=bound,
                                   boundary_selected=job["params"][parameter] == bound,
                                   any_value_outside_historical_grid=any(job["params"][p] not in v
                                                                          for p, v in historical.items())))
    return paired, ranks, boundaries, scores


def tuned_screening(nested):
    for key, row in nested.items():
        target, model, fold, family, search, seed, budget = key
        if target != "precomb_CO2_16bar" or family != GEO:
            continue
        challenger = nested[target, model, fold, COMBINED, search, seed, budget]
        for k in SHORTLISTS:
            a, b = float(row[f"recall_{k}"]), float(challenger[f"recall_{k}"])
            yield dict(experiment=row["experiment"], model=model, fold=fold, search=search, sampler_seed=seed,
                       budget=budget, K=k, geo_recall=a, geo_rac_recall=b, delta_recall=b-a)


def reconstruction_data(reconstruction, contrasts, fixed):
    metrics = {(r["target"], r["model"], r["family"], r["fold"]): r for r in fixed}
    intervals = {(r["target"], r["model"], r["collection"].removeprefix("direct_vs_reconstructed_"),
                  r["fold"], r["weighting"]): r for r in contrasts
                 if r["collection"].startswith("direct_vs_reconstructed_")}
    for r in reconstruction:
        target, model, family, fold = (r[k] for k in ("target", "model", "family", "fold"))
        part = partition(fold)
        if part not in PARTITIONS:
            continue
        num, den = r["high_or_numerator"], r["low_or_denominator"]
        for w in WEIGHTS:
            key = f"{w}_r2"
            comparison = intervals[target, model, family, fold, w]
            d, lo, hi = compare(comparison, "reconstructed", "delta_r2", "r2_conditional_lo", "r2_conditional_hi")
            yield dict(target=target, model=model, family=family, partition=part, fold=fold, weighting=w,
                       shared_pcu=fold in {"balanced_group_fold_0", "alternative_group_fold_2"},
                       n_structures=r["direct_rows"], numerator_or_high=num, denominator_or_low=den,
                       numerator_or_high_r2=metrics[num, model, family, fold][key],
                       denominator_or_low_r2=metrics[den, model, family, fold][key],
                       direct_r2=r[f"direct_{key}"], reconstructed_r2=r[f"reconstructed_{key}"],
                       delta_r2=d, ci_low=lo, ci_high=hi, floor_hits_num=r["floor_hits_num"],
                       floor_hits_den=r["floor_hits_den"], direct_recall_100=r["direct_recall_100"],
                       reconstructed_recall_100=r["reconstructed_recall_100"])


def structural_cases(root, analysis):
    columns = ["kind", "target", "descriptor_family", "model", "outer_fold", "predictions_path"]
    index = pq.read_table(analysis / "verified_fit_index.parquet", columns=columns).to_pylist()
    for panel, (identifier, target, old_true, old_geo, old_rac) in PANELS.items():
        for row in index:
            part = partition(row["outer_fold"])
            family = row["descriptor_family"]
            if (row["kind"] != "fixed_outer" or row["target"] != target or row["model"] != "lgbm"
                    or family not in {GEO, COMBINED} or part not in PARTITIONS
                    or not row["predictions_path"] or row["outer_fold"] in PARTITIONS):
                continue
            pred = pq.read_table(root / row["predictions_path"], columns=["structure_id", "y_true", "prediction"])
            ids = pred["structure_id"].to_numpy()
            match = np.flatnonzero(ids == identifier)
            if len(match) != 1:
                continue
            i = match[0]
            y, p = (pred[key].to_numpy() for key in ("y_true", "prediction"))
            # Count all rows ahead of this fixed V9 case using the frozen tie break.
            def rank(values):
                ahead = (values > values[i]) | ((values == values[i]) & (ids < identifier))
                return 1 + int(np.count_nonzero(ahead))

            yield dict(panel=panel, structure_id=identifier, target=target, partition=part,
                       fold=row["outer_fold"], family=family, n_candidates=len(ids),
                       true_value=y[i], prediction=p[i], true_rank=rank(y), predicted_rank=rank(p),
                       v9_true_rank=old_true, v9_predicted_rank=old_geo if family == GEO else old_rac)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--master", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "build" / "publication_data")
    args = cli.parse_args()
    root, out = args.master.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bench = root / "benchmark"
    analysis = bench / "campaigns/paper5/analysis"
    metrics, contrasts = (read_csv(analysis / f"{key}.csv") for key in ("metrics", "contrasts"))
    fixed = [r for r in metrics if r["experiment"] == "A"]
    atlas = [r for r in fixed if r["fold"] in PARTITIONS]
    rule = read_json(bench / "design/analysis_rules.json")
    gains, regimes, switches = descriptor_data(atlas, contrasts, rule["operational_order"])
    screen = list(screening_data(read_csv(analysis / "screening.csv")))
    recommendations = read_csv(analysis / "recommendations.csv")
    studies = read_json(bench / "design/EXPECTED_SCIENTIFIC_JOBS.json")["studies"]
    committed = read_json(root / "Master-Manifest.json")["jobs"]
    configs = {(r["target"], r["model"], r["outer"], r["family"], r["search"], r["sampler_seed"], n):
               read_json(root / committed[f"refit:{r['id']}:{n}"]["artifact"] / "config.json")
               for r in studies for n in r["prefixes"]}
    effects, hpo_ranks, boundaries, nested = hpo_data(
        metrics, contrasts, read_json(bench / "design/protocol.json"), configs)
    recon = list(reconstruction_data(read_csv(analysis / "reconstruction.csv"), contrasts, fixed))
    with (analysis / "fold3_new_error.csv").open(newline="", encoding="utf-8-sig") as stream:
        fold3_pts = [r for r in csv.DictReader(stream) if r["experiment"] == "A" and r["topology"] == "pts"
                     and r["family"] in {GEO, COMBINED}]

    table_targets = {"CH4_65bar", "methane_storage_working_capacity", "precomb_H2_24bar",
                     "precomb_CO2_16bar", "precomb_CO2_0.4bar", "postcomb_CO2_0.015bar",
                     "ngp_CO2_1.0bar", "ngp_log_selectivity", "landfill_log_selectivity"}
    decisions = {(r["target"], r["tolerance"]): r for r in recommendations}
    atlas_lookup = {(r["target"], r["model"], r["fold"], r["family"]): r for r in atlas}
    table1 = []
    for t in sorted(table_targets):
        row = dict(target=t, **{f"regression_at_{tol.replace('.', '_')}": decisions[t, tol]["regression_family"]
                               for tol in ("0.01", "0.02", "0.05")}, screening=decisions[t, "0.02"]["screening_family"])
        for part in PARTITIONS:
            for family in (GEO, COMBINED):
                row[f"{part}_lgbm_{family}_recall_100"] = atlas_lookup[t, "lgbm", part, family]["recall_100"]
        table1.append(row)
    tables = {
        "grouped_atlas": atlas,
        "descriptor_contrasts": gains,
        "geo_rac_regime_summary": regimes,
        "partition_leaders": switches,
        "transfer_fold_summaries": transfer_data(fixed),
        "grouped_fold_metrics": [r for r in fixed if r["fold"] not in PARTITIONS
                                 and partition(r["fold"]) in PARTITIONS],
        "fold3_pts_errors": fold3_pts,
        "screening_contrasts": screen,
        "precomb_tuned_screening": tuned_screening(nested),
        "existing_figure4_cases": structural_cases(root, analysis),
        "hpo_paired_effects": effects,
        "hpo_effect_summary": distribution(effects, "delta_r2", ("factor", "weighting")),
        "hpo_rank_changes": hpo_ranks,
        "hpo_capacity_boundaries": boundaries,
        "process_reconstruction": recon,
        "process_reconstruction_summary": distribution(
            [r for r in recon if r["family"] == COMBINED and r["model"] in NONLINEAR],
            "delta_r2", ("target", "partition", "weighting")),
        "tolerance_decisions": recommendations,
        "table_1": table1,
    }
    for name, rows in tables.items():
        print(f"{name}.csv: {export(out, name, rows)} rows")


if __name__ == "__main__":
    main()
