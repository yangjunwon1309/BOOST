from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from .common import OUTPUT_ROOT, ROOT, CAMERAS, ImageGraphError, git_commit, load_json, load_inputs_manifest, sha256_file, sha256_json, stage_signature, write_json_once, write_once


def _fmt(value, digits=4):
    if value is None: return "—"
    if isinstance(value, (float, np.floating)): return f"{float(value):.{digits}f}"
    return str(value)


def _read_exec(stage: str) -> dict | None:
    candidates=[]
    for path in (OUTPUT_ROOT/"report").glob(f"{stage}*.execution.json"):
        if re.fullmatch(rf"{stage}(?:-attempt\d+)?\.execution\.json",path.name):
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
    report_sig=stage_signature(manifest_sha,sha256_json({"configuration_sha256":manifest["configuration_sha256"]}),{"source_done_sha256":signatures})
    report_out=OUTPUT_ROOT/"report.md"
    repo_out=ROOT/"docs/reports/boost_image_graph_theia_t_v1.md"
    done=OUTPUT_ROOT/"report.done.json"
    if done.is_file():
        saved=load_json(done)
        if saved.get("signature")==report_sig and report_out.is_file() and repo_out.is_file():
            return {**saved["result"],"skipped":True}

    i1r=load_json(i1)["result"]; i2r=load_json(i2)["result"]; i3r=load_json(i3)["result"]
    right_result=load_json(right_path)["stage_result"]
    lines=["# BOOST 이미지 임베딩 그래프 — Theia-T", ""]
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
              "", "## 산출물", "", "`emb/<trial>.npz`, `hand_pose/<trial>.npz`, `graph/nodes.npz`, `graph/time_align.json`, `graph/pca_<camera>.npz`, `graph/radii.npy`, `graph/edges_csr.npz`, `graph/cost_rows.npy`, `graph/candidates.npz`, `graph/tau_kappa.json`, `graph/features_mu_sigma.npz`, `graph_right/nodes.npz`, `graph_right/time_align.json`, `graph_right/pca_<camera>.npz`, `graph_right/radii.npy`, `graph_right/edges_csr.npz`, `graph_right/cost_rows.npy`, `graph_right/candidates.npz`, `graph_right/tau_kappa.json`, `graph_right/features_mu_sigma.npz`.",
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
