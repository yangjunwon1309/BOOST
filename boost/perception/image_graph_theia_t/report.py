from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from boost.perception.dataset_config import report_path as campaign_report_path
from .common import OUTPUT_ROOT, ROOT, CAMERAS, ImageGraphError, git_commit, load_json, load_inputs_manifest, sha256_file, sha256_json, stage_signature, write_json_once, write_once


def _fmt(value, digits=4):
    if value is None: return "—"
    if isinstance(value, (float, np.floating)): return f"{float(value):.{digits}f}"
    return str(value)


def _read_exec(stage: str) -> dict | None:
    candidates=[]
    for path in (OUTPUT_ROOT/"report").glob(f"{stage}*.execution.json"):
        if re.fullmatch(rf"{re.escape(stage)}(?:-attempt\d+)?\.execution\.json",path.name):
            try: candidates.append((path.stat().st_mtime_ns,load_json(path)))
            except (OSError,json.JSONDecodeError): pass
    if not candidates: return None
    candidates.sort(key=lambda item:item[0])
    latest=candidates[-1][1]
    return {**latest,
            "wall_time_s":sum(float(item.get("wall_time_s",0.0)) for _,item in candidates),
            "max_pss_bytes":max(int(item.get("max_pss_bytes",0)) for _,item in candidates),
            "memory_max_bytes_by_attempt":[int(item.get("memory_max_bytes",0)) for _,item in candidates],
            "worker_count":max(int(item.get("worker_count",1)) for _,item in candidates),
            "attempt_count":len(candidates)}


def _table(headers, rows):
    lines=["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]
    lines.extend("| "+" | ".join(str(x) for x in row)+" |" for row in rows)
    return lines


def _replace_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _graph_right_lines(old_result: dict, right: dict) -> list[str]:
    old_bridges, right_bridges = old_result["bridge_stats"], right["bridge_stats"]
    old_cost, right_cost = old_result["row_cost"], right["row_cost"]
    lines = ["## graph_right", ""]
    lines += _table(["항목", "값"], [
        ["nodes", right["node_count"]], ["included trials", right["trial_count"]],
        ["excluded trials", right["excluded_trial_count"]], ["ō dimensions", right["o_dimension"]],
        ["node set reused", right["node_set_reused"]], ["shared PCA refit", right["pca_refit"]],
        ["PCA explained variance sum", json.dumps(right["pca_explained_variance_ratio_sum"], sort_keys=True)],
        ["bridge worker count", right["worker_count"]],
        ["bridge block memory estimate bytes", right["bridge_block_memory_estimate_bytes"]],
        ["500-node exact check", right_bridges["sample_validation"]["exact_match"]],
        ["all bridge ρ ≤ 1", right_bridges["rho_p50_p90_max"][2] <= 1.0 if right_bridges["rho_p50_p90_max"] else True],
        ["row costs finite", right_cost["all_costs_finite"]], ["C ≤ C_own", right_cost["all_costs_le_own"]],
        ["bridge ρ p50/p90/max", right_bridges["rho_p50_p90_max"]],
        ["τ", right["tau_kappa"]["tau_cross_trial_16th_neighbor_p90"]],
        ["κ", right["tau_kappa"]["kappa_median_5_over_o_delta_5"]],
    ])
    lines += ["", "### 이전 graph와 graph_right", ""]
    lines += _table(["항목", "graph (양손)", "graph_right"], [
        ["same-trial bridges", old_bridges["same_trial_bridge_count"], right_bridges["same_trial_bridge_count"]],
        ["cross-trial bridges", old_bridges["cross_trial_bridge_count"], right_bridges["cross_trial_bridge_count"]],
        ["nodes with cross-trial bridge fraction", old_bridges["cross_trial_bridge_node_fraction"], right_bridges["cross_trial_bridge_node_fraction"]],
        ["connected trial pairs", old_bridges["trial_pair_count"], right_bridges["trial_pair_count"]],
        ["C < C_own fraction", old_cost["C_lt_C_own_fraction"], right_cost["C_lt_C_own_fraction"]],
        ["shortening p50/p90 rows", old_cost["shortening_p50_p90"], right_cost["shortening_p50_p90"]],
        ["C_start / trial length median", old_cost["C_start_over_trial_length_median"], right_cost["C_start_over_trial_length_median"]],
    ])
    lines += ["", "### component별 첫 기각과 ρ 결정", ""]
    component_rows = []
    for graph_name, stats in (("graph", old_bridges), ("graph_right", right_bridges)):
        for index, name in enumerate(stats["component_names"]):
            component_rows.append([graph_name, name, stats["first_rejection_component_counts"][index],
                                   stats["limiting_component_counts"][index]])
    lines += _table(["graph", "component", "first rejection count", "ρ limiting count"], component_rows)
    lines += ["", "### graph_right component 반경", ""]
    radius = right["component_delta_and_radii"]
    lines += _table(["component", "δ p10/p50/p90", "ε", "r ε-floor fraction"], [
        [name, radius[name]["delta_p10_p50_p90"], radius[name]["epsilon"], radius[name]["epsilon_floor_fraction"]]
        for name in right["component_names"]
    ])
    quality = right["quality"]
    lines += ["", "### 다른 trial bridge와 같은 수의 random pairs", ""]
    quality_rows = []
    for label, key in (("bridges", "cross_trial_bridges"), ("random", "random_other_trial_pairs")):
        value = quality[key]
        quality_rows.append([
            label, value["count"], value["phase_match_fraction"], value["progress_difference_p50_p90"],
            value["grip_q_difference_rad_p50_p90"], value["right_hand_position_difference_mm_p50_p90"],
        ])
    lines += _table(["pairs", "count", "phase match fraction", "progress abs diff p50/p90",
                     "right gripper q abs diff rad p50/p90", "right hand distance mm p50/p90"], quality_rows)
    lines += ["", "### phase별 다른 trial bridges", ""]
    phase_labels = {"before": "잡기 전", "grip": "잡는 중", "after": "놓은 뒤"}
    lines += _table(["phase A", "phase B", "cross-trial bridge count"], [
        [phase_labels[item["phase_a"]], phase_labels[item["phase_b"]], item["cross_trial_bridge_count"]]
        for item in quality["phase_pair_cross_trial_bridge_counts"]
    ])
    lines += ["", "### 기존 6개 질의의 graph_right 최근접 노드", ""]
    neighbors = []
    for index, item in enumerate(quality["same_query_neighbors"]):
        montage_ref = next((entry for entry in old_result["montages"] if entry["query"] == item["query"]), None)
        montage_link = f"[{montage_ref['file']}]({OUTPUT_ROOT / 'report' / montage_ref['file']})" if montage_ref else "—"
        detail = "; ".join(
            f"{entry['trial']}:{entry['row']} d={entry['o_distance']:.6f} ΔpR={entry['right_hand_position_difference_mm']:.1f} mm"
            for entry in item["neighbors"]
        )
        neighbors.append([item["phase"], item["query"]["trial"], item["query"]["row"], montage_link, detail])
    lines += _table(["phase", "query trial", "row", "existing montage", "5 nearest other-trial nodes: trial:row, d, ΔpR"], neighbors)
    return lines


def _graph_gsr_lines(i3_result: dict, results: list[dict]) -> list[str]:
    root = OUTPUT_ROOT / "graph_gsr"
    feature_path = root / "features.npy"
    if not feature_path.is_file():
        raise ImageGraphError("graph_gsr/features.npy is missing")
    features = np.load(feature_path, allow_pickle=False)
    tolerance = np.load(root / "gsr_a1.0/D.npy", allow_pickle=False)
    with np.load(OUTPUT_ROOT / "graph_right/nodes.npz") as saved:
        nodes = {key: saved[key].copy() for key in saved.files}
    phase_names = ("잡기 전", "잡는 중", "놓은 뒤")
    lines = ["## graph_gsr", ""]
    common = np.load(root / "knn_M16.npz")
    lines += _table(["공통 항목", "값"], [
        ["features shape", list(features.shape)], ["features dtype", str(features.dtype)],
        ["kNN shape", list(common["indices"].shape)], ["M", 16],
        ["τ", float(common["tau_cross_trial_16th_neighbor_p90"])],
        ["κ", float(common["kappa_median_5_over_f_delta_5"])],
        ["τ sample rows", int(common["tau_sample_count"])],
        ["candidate count", int(common["candidate_count"])],
    ])
    common.close()
    table1, table2, hard_rows, phase_sections = [], [], [], []
    by_rule = {rule: [] for rule in ("gsr", "max")}
    random_metrics = None
    for result in results:
        rule, alpha = result["rule"], result["alpha"]
        bridge, cost = result["bridge_stats"], result["row_cost"]
        independent = result["independent_validation"]
        by_rule[rule].append(result)
        if random_metrics is None:
            random_metrics = independent["random_other_trial_pairs"]
        table1.append([
            rule, alpha, bridge["cross_trial_bridge_count"], bridge["same_trial_bridge_count"],
            bridge["cross_trial_bridge_node_fraction"], bridge["trial_pair_count"],
            bridge["connected_component_count"], bridge["largest_component_size"],
            cost["C_lt_C_own_fraction"], cost["shortening_p50_p90"][0],
            cost["shortening_p50_p90"][1], cost["C_start_over_trial_length_median"],
        ])
        validation = independent["cross_trial_bridges"]
        table2.append([
            rule, alpha, validation["count"], validation["phase_match_fraction"],
            validation["right_hand_position_difference_mm_p50_p90"],
            validation["right_hand_rotation_difference_deg_p50_p90"],
            validation["right_gripper_q_difference_rad_p50_p90"],
            validation["progress_difference_p50_p90"], validation["error_fraction"],
        ])
        hard_rows.append([
            rule, alpha, result["status"], result["hard_checks"]["block_matches_double_loop_500"],
            result["hard_checks"]["all_bridges_satisfy_rule"],
            result["hard_checks"]["all_row_costs_finite"], result["hard_checks"]["all_row_costs_le_own"],
        ])
        phase_sections.append((rule, alpha, result["phase_cross_trial_matrix"]))
    if random_metrics is None or random_metrics["count"] != 10000:
        raise ImageGraphError("graph_gsr random baseline must contain exactly 10,000 pairs")
    table2.append([
        "random baseline", 10000, random_metrics["count"], random_metrics["phase_match_fraction"],
        random_metrics["right_hand_position_difference_mm_p50_p90"],
        random_metrics["right_hand_rotation_difference_deg_p50_p90"],
        random_metrics["right_gripper_q_difference_rad_p50_p90"],
        random_metrics["progress_difference_p50_p90"], random_metrics["error_fraction"],
    ])
    lines += ["", "### 표 1 — 그래프 통계", ""]
    lines += _table(["rule", "α", "cross-trial bridges", "same-trial bridges", "cross bridge node fraction",
                     "connected trial pairs", "components", "largest component", "C < C_own fraction",
                     "shortening p50 rows", "shortening p90 rows", "C_start / trial length median"], table1)
    lines += ["", "### 그래프별 hard 검사", ""]
    lines += _table(["rule", "α", "status", "500-node block == loop", "all bridges satisfy rule",
                     "row costs finite", "C ≤ C_own"], hard_rows)
    lines += ["", "### 표 2 — 독립 검증", ""]
    lines += _table(["rule", "α / random pair count", "pairs", "phase match fraction",
                     "right position p50/p90 mm", "right rotation p50/p90 °", "right gripper q p50/p90 rad",
                     "progress p50/p90", "error fraction"], table2)
    lines += ["", "### 표 3 — phase별 다른 trial bridge 수", ""]
    for rule, alpha, matrix in phase_sections:
        lines += [f"#### {rule}, α={alpha}", ""]
        lines += _table(["phase", *phase_names], [
            [phase_names[row], *matrix[row]] for row in range(3)
        ])
        lines.append("")
    reference_rows = []
    for rule in ("gsr", "max"):
        acceptable = [result["alpha"] for result in by_rule[rule]
                      if result["status"] == "passed" and
                      result["independent_validation"]["cross_trial_bridges"]["error_fraction"] is not None and
                      result["independent_validation"]["cross_trial_bridges"]["error_fraction"] <= 0.05]
        reference_rows.append([rule, max(acceptable) if acceptable else "없음"])
    lines += ["", "### 오류율 ≤ 0.05 기준 α", ""]
    lines += _table(["rule", "largest α"], reference_rows)
    lines += ["", "### 기존 질의 6개의 최근접 노드", ""]
    query_rows = []
    trial_names = [str(name) for name in nodes["trial_names"]]
    for montage in i3_result["montages"]:
        query_trial = montage["query"]["trial"]
        query_row = int(montage["query"]["row"])
        tid = trial_names.index(query_trial)
        query_ids = np.flatnonzero((nodes["trial"] == tid) & (nodes["row"] == query_row))
        if len(query_ids) != 1:
            raise ImageGraphError(f"graph_gsr montage query node missing: {query_trial}/{query_row}")
        query = int(query_ids[0])
        others = np.flatnonzero(nodes["trial"] != tid)
        distances = np.linalg.norm(features[others] - features[query], axis=1)
        nearest = others[np.argsort(distances, kind="stable")[:5]]
        for neighbor in nearest:
            distance = float(np.linalg.norm(features[query] - features[neighbor]))
            divisor = float(min(tolerance[query], tolerance[neighbor]))
            ratio = distance / divisor if divisor > 0 else "∞"
            position_delta = float(np.linalg.norm(nodes["right_hand_p"][query] - nodes["right_hand_p"][neighbor]) * 1000.0)
            query_rows.append([
                montage["phase"], query_trial, query_row,
                str(nodes["trial_names"][int(nodes["trial"][neighbor])]), int(nodes["row"][neighbor]),
                _fmt(distance, 6), _fmt(ratio, 6) if isinstance(ratio, (float, np.floating)) else ratio,
                _fmt(position_delta, 3),
            ])
    lines += _table(["phase", "query trial", "query row", "neighbor trial", "neighbor row", "d", "d / min(Dq,Dj)", "ΔpR mm"], query_rows)
    lines += ["", "### 단계별 자원", ""]
    resource_rows = []
    stages = ["GSR-common"] + [f"GSR-{rule}-a{alpha:.2f}".rstrip("0") for rule in ("gsr", "max") for alpha in (1.0, 1.25, 1.5, 2.0)]
    for stage in stages:
        if stage.endswith("."):
            stage += "0"
        record = _read_exec(stage)
        if record:
            resource_rows.append([stage, _fmt(record.get("wall_time_s"), 2), record.get("max_pss_bytes"),
                                  record.get("memory_max_bytes"), record.get("worker_count"), record.get("exit_code")])
    lines += _table(["stage", "wall time s", "max PSS bytes", "MemoryMax bytes", "workers", "exit"], resource_rows)
    return lines


def run_report() -> dict:
    started=time.monotonic()
    manifest,manifest_sha=load_inputs_manifest()
    i1=OUTPUT_ROOT/"I1.done.json"; i2=OUTPUT_ROOT/"I2.done.json"; i3=OUTPUT_ROOT/"I3.done.json"
    for p in (i1,i2,i3):
        if not p.is_file(): raise ImageGraphError(f"report input stage missing: {p.name}")
    right_path=OUTPUT_ROOT/"graph_right/tau_kappa.json"
    if not right_path.is_file(): raise ImageGraphError("graph_right result is missing")
    signatures={p.name:sha256_file(p) for p in (i1,i2,i3)}
    signatures["graph_right/tau_kappa.json"]=sha256_file(right_path)
    gsr_root=OUTPUT_ROOT/"graph_gsr"
    common_files=[gsr_root/"features.npy",gsr_root/"knn_M16.npz"]
    for path in common_files:
        if not path.is_file(): raise ImageGraphError(f"graph_gsr common artifact missing: {path.name}")
        signatures[f"graph_gsr/{path.name}"]=sha256_file(path)
    gsr_jobs=[]
    for rule in ("gsr","max"):
        for alpha in (1.0,1.25,1.5,2.0):
            label=f"{rule}_a{alpha:.2f}".rstrip("0")
            if label.endswith("."): label += "0"
            directory=gsr_root/label
            required=[directory/name for name in ("D_raw.npy","D.npy","edges_csr.npz","cost_rows.npy","candidates.npz","tau_kappa.json")]
            missing=[str(path) for path in required if not path.is_file()]
            if missing: raise ImageGraphError(f"graph_gsr output missing for {label}: {missing}")
            sidecar=load_json(directory/"tau_kappa.json")
            gsr_jobs.append(sidecar["result"])
            for path in required:
                signatures[f"graph_gsr/{label}/{path.name}"]=sha256_file(path)
    report_sig=stage_signature(manifest_sha,sha256_json({"configuration_sha256":manifest["configuration_sha256"]}),{"source_done_sha256":signatures})
    report_out=OUTPUT_ROOT/"report.md"
    repo_out=campaign_report_path("boost_image_graph_theia_t_v1.md")
    done=OUTPUT_ROOT/"report.done.json"
    if done.is_file():
        saved=load_json(done)
        if saved.get("signature")==report_sig and report_out.is_file() and repo_out.is_file():
            return {**saved["result"],"skipped":True}

    i1r=load_json(i1)["result"]; i2r=load_json(i2)["result"]; i3r=load_json(i3)["result"]
    right_result=load_json(right_path)["stage_result"]
    lines=["# BOOST 이미지 임베딩 그래프 — Theia-T", ""]
    lines+=_graph_gsr_lines(i3r,gsr_jobs)
    lines += [""]
    lines+=_graph_right_lines(i3r,right_result)
    lines += ["", "## 실행 조건", ""]
    lines += _table(["항목","값"],[["브랜치","graph-prep"],["P0 manifest SHA-256",manifest_sha],
                     ["trial 수",manifest["trial_count"]],["데이터 원본 읽기 전용",str(manifest["data_root"])],
                     ["산출물","/home/yjw/data/boost/derived/prep_v1/img_graph_theia_t/"],
                     ["입력 pose", "objects_pose.csv 미사용"],["GPU process",i1r.get("inference_process_count")],
                     ["GPU",i1r.get("gpu_name")],["CUDA capability","12.0"],
                     ["CUDA runtime",i1r.get("cuda_runtime_version")],
                     ["Python",__import__("sys").version.split()[0]],["torch",i1r.get("torch_version")],
                     ["transformers",i1r.get("transformers_version")],["Theia model revision",i1r.get("model_revision")],
                     ["Theia output shape",i1r.get("output_shape")],
                     ["package versions",json.dumps(i1r.get("package_versions",{}),sort_keys=True)]])

    lines += ["", "## I1 임베딩", ""]
    i1_exec=_read_exec("I1")
    i1rows=[]
    for camera in CAMERAS:
        stat=i1r["camera"][camera]
        i1rows.append([camera,stat["frame_count"],stat["decode_failed_count"],stat["image_bytes"],
                       _fmt(stat["wall_time_s"],2),
                       _fmt(stat["frame_count"]/max(1e-12,stat["wall_time_s"]),2)])
    lines += _table(["camera","frames","decode failed","bytes","camera processing seconds summed","img/s"],i1rows)
    lines += ["",f"GPU allocated peak bytes: {i1r['gpu_memory_max_bytes']}",
              f"I1 total frames: {i1r['frame_count']}; monitor wall time: {_fmt(i1_exec.get('wall_time_s') if i1_exec else None,2)} s; aggregate img/s: {_fmt(i1r['frame_count']/max(1e-12,i1_exec['wall_time_s']) if i1_exec else None,2)}.",""]

    # I1/I2 remain unchanged; corrected causal camera links are measured and saved by I3.
    row_count=row_valid_count=0
    first_checks=[]
    for rel in sorted(manifest["trials"]):
        state_path=OUTPUT_ROOT/"hand_pose"/Path(rel).with_suffix(".npz")
        done_path=OUTPUT_ROOT/"hand_pose"/Path(rel).with_suffix(".done.json")
        if not state_path.is_file() or not done_path.is_file(): raise ImageGraphError(f"I2 artifact missing: {rel}")
        with np.load(state_path) as state:
            row_count+=len(state["row"])
            row_valid_count+=int(state["row_valid"].sum())
        per=load_json(done_path)["result"]["first_valid_row_P2_check"]
        for side in ("left","right"):
            val=per.get("by_side",{}).get(side,{"available":False,"reason":per.get("reason","unavailable")})
            within_max=(bool(val["position_error_mm"]<=val["P2_position_p50_p90_max_mm"][2] and
                             val["rotation_error_deg"]<=val["P2_rotation_p50_p90_max_deg"][2])
                        if "position_error_mm" in val and val.get("available",True) else False)
            first_checks.append([rel,per.get("row","—"),side,
                                 _fmt(val.get("position_error_mm")),_fmt(val.get("rotation_error_deg")),
                                 val.get("P2_position_p50_p90_max_mm","—"),val.get("P2_rotation_p50_p90_max_deg","—"),
                                 within_max])
    lines += ["## I2 행과 FK", ""]
    lines += [f"data.csv rows: {row_count}; row_valid rows: {row_valid_count}.",
              "", "### 첫 유효 행 FK와 P2(c)", ""]
    lines += _table(["trial","row","side","position error mm","rotation error °","P2(c) position p50/p90/max mm","P2(c) rotation p50/p90/max °","within P2(c) maxima"],first_checks)
    lines += ["", "손 pose: G1Dex1Kinematics.sample_row, measured q29 with waist; pelvis frame. P2 단계 결과 재사용.", ""]

    alignment=i3r["time_alignment"]
    lines += ["## I3 카메라 시간 정렬", ""]
    lines += [f"rows: {alignment['row_count']}; all three cameras linked: {alignment['all_three_cameras_linked_rows']}; row_valid and all three linked: {alignment['row_valid_and_all_three_cameras_linked_rows']}.",
              "Head uses capture_monotonic_time_ns. Each wrist trial uses capture_monotonic_time_ns + min(receive_monotonic_ns − capture_monotonic_time_ns).", ""]
    lines += _table(["camera","trial offset ns min/p10/p50/p90/max","jitter ns p50/p90/max","slope ppm p50/max","linked rows","missing rows","age ms p50/p90/max"],[
        [camera,alignment["camera_summary"][camera]["offset_ns_min_p10_p50_p90_max"],
         alignment["camera_summary"][camera]["jitter_ns_p50_p90_max"],
         alignment["camera_summary"][camera]["slope_ppm_p50_max"],
         alignment["camera_summary"][camera]["linked_rows"],alignment["camera_summary"][camera]["missing_rows"],
         alignment["camera_summary"][camera]["age_ms_p50_p90_max"]] for camera in CAMERAS])

    lines += ["## I3 그래프", ""]
    lines += _table(["항목","값"],[["nodes",i3r["node_count"]],["included trials",i3r["trial_count"]],
                     ["excluded trials",i3r["excluded_trial_count"]],["feature vector dimension",212],
                     ["kNN block size",i3r["knn_block_size"]],["bridge block size",i3r["bridge_block_size"]],
                     ["bridge workers",i3r["bridge_worker_count"]],["500-node exact check",i3r["bridge_stats"]["sample_validation"]["exact_match"]],
                     ["bridge rho p50/p90/max",i3r["bridge_stats"]["rho_p50_p90_max"]],
                     ["bridges same trial",i3r["bridge_stats"]["same_trial_bridge_count"]],
                     ["bridges other trial",i3r["bridge_stats"]["cross_trial_bridge_count"]],
                     ["nodes with other-trial bridge fraction",_fmt(i3r["bridge_stats"]["cross_trial_bridge_node_fraction"])],
                     ["other-trial trial pairs",i3r["bridge_stats"]["trial_pair_count"]],
                     ["phase-different bridges",i3r["bridge_stats"]["phase_different_bridge_count"]],
                     ["row costs finite",i3r["row_cost"]["all_costs_finite"]],
                     ["C ≤ C_own",i3r["row_cost"]["all_costs_le_own"]],
                     ["C < C_own fraction",_fmt(i3r["row_cost"]["C_lt_C_own_fraction"])],
                     ["shortening rows p50/p90",i3r["row_cost"]["shortening_p50_p90"]],
                     ["C_start / trial length median",_fmt(i3r["row_cost"]["C_start_over_trial_length_median"])],
                     ["τ",_fmt(i3r["tau_kappa"]["tau_cross_trial_16th_neighbor_p90"])],
                     ["κ",_fmt(i3r["tau_kappa"]["kappa_median_5_over_o_delta_5"])],
                     ["τ sample rows",i3r["tau_kappa"]["tau_sample_count"]],["κ candidates",i3r["tau_kappa"]["candidate_count"]]])
    lines += ["", "### 카메라별 PCA 설명 분산", ""]
    lines += _table(["camera","PCA 64 explained variance ratio sum"],[[c,_fmt(i3r["pca_explained_variance_ratio_sum"][c],6)] for c in CAMERAS])
    lines += ["", "### 그래프 component 및 radii", ""]
    bridge=i3r["bridge_stats"]
    lines += _table(["component","δ p10/p50/p90","ε","r ε-floor fraction","first reject count","limiting count"],[
        [name, i3r["component_delta_and_radii"][name]["p10_p50_p90"],_fmt(i3r["component_delta_and_radii"][name]["epsilon"]),
         _fmt(i3r["component_delta_and_radii"][name]["epsilon_floor_fraction"]),bridge["first_rejection_component_counts"][idx],bridge["limiting_component_counts"][idx]]
        for idx,name in enumerate(bridge["component_names"])])
    quality=i3r["quality"]
    lines += ["", "### 다른 trial bridge와 같은 수의 random pairs", ""]
    qrows=[]
    for label,key in (("bridges","cross_trial_bridges"),("random","random_other_trial_pairs")):
        m=quality[key]
        qrows.append([label,m["count"],_fmt(m["phase_match_fraction"]),m["progress_difference_p50_p90"],
                      m["grip_q_difference_rad_p50_p90"],m["right_hand_position_difference_mm_p50_p90"]])
    lines+=_table(["pairs","count","phase match","progress abs diff p50/p90","grip q abs diff rad p50/p90","right hand distance mm p50/p90"],qrows)

    lines += ["", "### 검색 montage", ""]
    montage_rows=[]
    for item in i3r["montages"]:
        path=OUTPUT_ROOT/"report"/item["file"]
        montage_rows.append([item["phase"],item["query"]["trial"],item["query"]["row"],f"[image]({path})",
                             "; ".join(f"{x['trial']}:{x['row']} d={_fmt(x['o_distance'],3)} ΔpR={_fmt(x['right_hand_position_difference_mm'],1)} mm" for x in item["neighbors"])])
    lines+=_table(["phase (0 before,1 grip,2 after)","query trial","row","montage","5 nearest other-trial nodes and right-hand Δp"],montage_rows)

    lines += ["", "## 단계별 자원", ""]
    resource_rows=[]
    for stage in ("tests","I1","I2","I3","I3-right"):
        rec=_read_exec(stage)
        if rec:
            resource_rows.append([stage,_fmt(rec.get("wall_time_s"),2),rec.get("max_pss_bytes"),rec.get("memory_max_bytes"),rec.get("worker_count"),rec.get("exit_code")])
    lines+=_table(["stage","wall time s","max PSS bytes","MemoryMax bytes","workers","exit"],resource_rows)
    lines += ["", f"I1 GPU peak allocated bytes: {i1r['gpu_memory_max_bytes']}.",
              "", "## 산출물", "", "`emb/<trial>.npz`, `hand_pose/<trial>.npz`, `graph/nodes.npz`, `graph/time_align.json`, `graph/pca_<camera>.npz`, `graph/radii.npy`, `graph/edges_csr.npz`, `graph/cost_rows.npy`, `graph/candidates.npz`, `graph/tau_kappa.json`, `graph/features_mu_sigma.npz`, `graph_right/nodes.npz`, `graph_right/time_align.json`, `graph_right/pca_<camera>.npz`, `graph_right/radii.npy`, `graph_right/edges_csr.npz`, `graph_right/cost_rows.npy`, `graph_right/candidates.npz`, `graph_right/tau_kappa.json`, `graph_right/features_mu_sigma.npz`, `graph_gsr/features.npy`, `graph_gsr/knn_M16.npz`, `graph_gsr/<rule>_a<alpha>/D_raw.npy`, `graph_gsr/<rule>_a<alpha>/D.npy`, `graph_gsr/<rule>_a<alpha>/edges_csr.npz`, `graph_gsr/<rule>_a<alpha>/cost_rows.npy`, `graph_gsr/<rule>_a<alpha>/candidates.npz`, `graph_gsr/<rule>_a<alpha>/tau_kappa.json`.",
              "", "## Commit", ""]
    import subprocess
    commits=subprocess.run(["git","-C",str(ROOT),"log","--oneline","origin/graph-prep..HEAD"],check=True,capture_output=True,text=True).stdout.strip().splitlines()
    lines += [f"- {line}" for line in commits] or ["- none"]
    content="\n".join(lines)+"\n"
    payload=content.encode("utf-8")
    for path in (report_out,repo_out):
        _replace_bytes(path,payload)
    result={"stage":"report","output_report":str(report_out),"repo_report":str(repo_out),"wall_time_s":time.monotonic()-started,"source_done_sha256":signatures}
    done_payload=(json.dumps({"signature":report_sig,"code_commit":git_commit(),"result":result},ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
    _replace_bytes(done,done_payload)
    return result


def _map_fmt(values):
    return [_fmt(x,4) for x in values]
