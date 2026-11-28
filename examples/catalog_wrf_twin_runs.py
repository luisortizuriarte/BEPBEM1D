#!/usr/bin/env python3
"""
Catalog wall-clock, per-domain step timings, and Slurm accounting for the
3D WRF v4.7.1 NYC twin experiment (nyc_twin_baseline vs. nyc_twin_ml).

Can be run both during execution (for live progress & per-domain step speedups)
and after completion (auto-called at the end of both Slurm jobs).

Outputs written to experiments/wrf_full_runs/:
  - twin_timing_catalog.json
  - twin_timing_catalog.csv
  - twin_timing_summary.md
"""

import csv
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TWIN_ROOT = ROOT / "experiments" / "wrf_full_runs"
RUNS = [
    ("nyc_twin_baseline", 0),
    ("nyc_twin_ml", 1),
]

STEP_RE = re.compile(
    r"Timing for main:\s+time\s+(\S+)\s+on domain\s+(\d+):\s+([0-9.]+)\s+elapsed seconds"
)
WRITING_RE = re.compile(
    r"Timing for Writing\s+(\S+)\s+for domain\s+(\d+):\s+([0-9.]+)\s+elapsed seconds"
)


def parse_rsl(rsl_path: Path):
    dom_times = {1: [], 2: [], 3: []}
    io_times = {1: [], 2: [], 3: []}
    last_sim_time = None
    first_sim_time = None
    success = False
    fatal_line = None

    if not rsl_path.exists():
        return {
            "rsl_exists": False,
            "success_complete_wrf": False,
            "fatal_error": None,
            "first_sim_time": None,
            "last_sim_time": None,
            "domain_stats": {},
            "io_total_s": 0.0,
            "compute_total_s": 0.0,
        }

    with open(rsl_path, "r", errors="replace") as f:
        for line in f:
            if "SUCCESS COMPLETE WRF" in line:
                success = True
            if fatal_line is None and ("FATAL CALLED" in line or "wrf_error_fatal" in line):
                fatal_line = line.strip()
            m = STEP_RE.search(line)
            if m:
                t_str, dom_s, sec_s = m.group(1), int(m.group(2)), float(m.group(3))
                if first_sim_time is None:
                    first_sim_time = t_str
                last_sim_time = t_str
                if dom_s in dom_times:
                    dom_times[dom_s].append(sec_s)
                continue
            mw = WRITING_RE.search(line)
            if mw:
                dom_s, sec_s = int(mw.group(2)), float(mw.group(3))
                if dom_s in io_times:
                    io_times[dom_s].append(sec_s)

    dom_stats = {}
    io_total = 0.0
    for d in (1, 2, 3):
        arr = dom_times[d]
        io_arr = io_times[d]
        s_comp = sum(arr)
        s_io = sum(io_arr)
        io_total += s_io
        # Drop step 0 (cold init) for steady-state stats if > 5 steps
        steady = sorted(arr[1:] if len(arr) > 5 else arr)
        n_s = len(steady)
        med = steady[n_s // 2] if n_s else None
        p90 = steady[int(0.9 * (n_s - 1))] if n_s else None
        dom_stats[f"d0{d}"] = {
            "n_steps": len(arr),
            "sum_s": round(s_comp, 4),
            "mean_step_s": round(sum(steady) / n_s, 6) if n_s else None,
            "median_step_s": round(med, 6) if med is not None else None,
            "p90_step_s": round(p90, 6) if p90 is not None else None,
            "io_writes": len(io_arr),
            "io_sum_s": round(s_io, 4),
        }

    # In nested WRF, d01 step timing includes nested d02 and d03 steps.
    nested_compute_total = dom_stats["d01"]["sum_s"]

    return {
        "rsl_exists": True,
        "success_complete_wrf": success,
        "fatal_error": fatal_line,
        "first_sim_time": first_sim_time,
        "last_sim_time": last_sim_time,
        "domain_stats": dom_stats,
        "compute_total_s": round(nested_compute_total, 3),
        "io_total_s": round(io_total, 3),
    }


def query_sacct(job_id: str):
    if not job_id:
        return {}
    try:
        out = subprocess.check_output(
            [
                "sacct", "-j", str(job_id), "--noheader", "--parsable2",
                "--format=JobID,State,ElapsedRaw,AllocCPUS,NNodes,NodeList,MaxRSS",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = line.split("|")
            if parts and parts[0] == str(job_id):
                return {
                    "slurm_state": parts[1],
                    "sacct_elapsed_s": float(parts[2]) if parts[2].isdigit() else None,
                    "alloc_cpus": int(parts[3]) if parts[3].isdigit() else None,
                    "nnodes": int(parts[4]) if parts[4].isdigit() else None,
                    "nodelist": parts[5],
                    "max_rss": parts[6],
                }
    except Exception:
        pass
    return {}


def main():
    catalog = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "NYC_500m_16day_twin_20180522_20180607",
        "spinup_hours": 48,
        "eval_days": 14,
        "runs": {},
        "comparison": {},
    }

    csv_rows = []
    for label, ml_flag in RUNS:
        run_dir = TWIN_ROOT / label
        timing_file = run_dir / "run_timing.json"
        meta_file = run_dir / "slurm_submission.json"
        rec = {"run_label": label, "use_bep_bem_ml_d03": ml_flag}

        if meta_file.exists():
            rec.update(json.loads(meta_file.read_text()))
        if timing_file.exists():
            rec.update(json.loads(timing_file.read_text()))

        rsl = parse_rsl(run_dir / "rsl.error.0000")
        rec["rsl"] = rsl
        if rec.get("slurm_job_id"):
            rec["sacct"] = query_sacct(rec["slurm_job_id"])

        catalog["runs"][label] = rec

        d1 = rsl["domain_stats"].get("d01", {})
        d2 = rsl["domain_stats"].get("d02", {})
        d3 = rsl["domain_stats"].get("d03", {})
        csv_rows.append({
            "run_label": label,
            "use_bep_bem_ml_d03": ml_flag,
            "slurm_job_id": rec.get("slurm_job_id", ""),
            "ntasks": rec.get("ntasks", 60),
            "alloc_cpus": rec.get("alloc_cpus", rec.get("sacct", {}).get("alloc_cpus", "")),
            "nodes": rec.get("nodes", rec.get("sacct", {}).get("nodelist", "")),
            "state": rec.get("sacct", {}).get("slurm_state", "COMPLETE" if rsl["success_complete_wrf"] else "UNKNOWN"),
            "success_complete_wrf": rsl["success_complete_wrf"],
            "last_sim_time": rsl["last_sim_time"] or "",
            "wall_elapsed_s": rec.get("wall_elapsed_s", rec.get("sacct", {}).get("sacct_elapsed_s", "")),
            "rsl_nested_compute_s": rsl["compute_total_s"],
            "rsl_io_s": rsl["io_total_s"],
            "d01_steps": d1.get("n_steps", 0),
            "d01_mean_step_s": d1.get("mean_step_s", ""),
            "d01_median_step_s": d1.get("median_step_s", ""),
            "d02_steps": d2.get("n_steps", 0),
            "d02_mean_step_s": d2.get("mean_step_s", ""),
            "d03_steps": d3.get("n_steps", 0),
            "d03_mean_step_s": d3.get("mean_step_s", ""),
            "d03_median_step_s": d3.get("median_step_s", ""),
            "d03_p90_step_s": d3.get("p90_step_s", ""),
        })

    base = catalog["runs"].get("nyc_twin_baseline", {})
    ml = catalog["runs"].get("nyc_twin_ml", {})
    comp = {}
    b_wall = base.get("wall_elapsed_s")
    m_wall = ml.get("wall_elapsed_s")
    if b_wall and m_wall and m_wall > 0:
        comp["total_wall_speedup"] = round(b_wall / m_wall, 4)
        comp["wall_time_saved_s"] = round(b_wall - m_wall, 2)
        comp["wall_time_saved_pct"] = round(100.0 * (b_wall - m_wall) / b_wall, 2)

    for dom, stat in [
        ("d01", "mean_step_s"),
        ("d01", "median_step_s"),
        ("d03", "mean_step_s"),
        ("d03", "median_step_s"),
    ]:
        bv = base.get("rsl", {}).get("domain_stats", {}).get(dom, {}).get(stat)
        mv = ml.get("rsl", {}).get("domain_stats", {}).get(dom, {}).get(stat)
        if bv and mv and mv > 0:
            key = f"{dom}_{stat.removesuffix('_s')}_speedup"
            comp[key] = round(bv / mv, 4)
    b_comp = base.get("rsl", {}).get("compute_total_s")
    m_comp = ml.get("rsl", {}).get("compute_total_s")
    if b_comp and m_comp and m_comp > 0 and base.get("rsl", {}).get("success_complete_wrf") and ml.get("rsl", {}).get("success_complete_wrf"):
        comp["rsl_nested_compute_speedup"] = round(b_comp / m_comp, 4)
    catalog["comparison"] = comp

    json_path = TWIN_ROOT / "twin_timing_catalog.json"
    csv_path = TWIN_ROOT / "twin_timing_catalog.csv"
    md_path = TWIN_ROOT / "twin_timing_summary.md"

    json_path.write_text(json.dumps(catalog, indent=2))
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    ntasks_disp = base.get("ntasks", 60)
    nnodes_disp = base.get("num_nodes", 1)
    alloc_disp = base.get("alloc_cpus", 64)
    excl_str = " exclusive" if base.get("exclusive", True) else ""
    bind_str = f" (`{base['mpi_binding']}`)" if base.get("mpi_binding") else ""

    lines = [
        "# NYC 3D WRF v4.7.1 Twin Experiment Timing Catalog",
        "",
        f"- **Updated (UTC):** `{catalog['updated_utc']}`",
        "- **Simulation Window:** `2018-05-22_00:00:00` → `2018-06-07_00:00:00` (16 days = 48 h spin-up + 14-day evaluation)",
        "- **Domains:** `d01` 12.5 km (`dt=40 s`), `d02` 2.5 km (`dt=8 s`), `d03` 500 m NYC (`dt=1.6 s`, `sf_urban_physics=3`, `use_wudapt_lcz=1`, hourly history)",
        f"- **Resources:** `{ntasks_disp}` MPI ranks on `{nnodes_disp}`{excl_str} AMD node (`{alloc_disp}` alloc CPUs, `partition=normal`){bind_str}, identical for both runs",
        "",
        "| Run | `use_bep_bem_ml` (d03) | Slurm Job | Node | State | Last Sim Time | Wall [s] | `d03` Steps | `d03` Mean [s] | `d03` Med [s] | `d01` Mean [s] | Complete |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in csv_rows:
        lines.append(
            f"| `{r['run_label']}` | `{r['use_bep_bem_ml_d03']}` | `{r['slurm_job_id']}` | `{r['nodes']}` | `{r['state']}` | "
            f"`{r['last_sim_time']}` | `{r['wall_elapsed_s']}` | `{r['d03_steps']}` | `{r['d03_mean_step_s']}` | `{r['d03_median_step_s']}` | `{r['d01_mean_step_s']}` | `{r['success_complete_wrf']}` |"
        )
    if comp:
        lines.append("")
        lines.append("## Side-by-Side Speedup Summary")
        for k, v in comp.items():
            lines.append(f"- **{k}:** `{v}`")
    md_path.write_text("\n".join(lines) + "\n")
    print(md_path.read_text())


if __name__ == "__main__":
    main()
