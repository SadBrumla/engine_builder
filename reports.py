from __future__ import annotations

import io
import os
import re
from typing import Optional

import matplotlib.pyplot as plt


# -------------------------
# --- TEXT REPORTING
# -------------------------
def _point_sort_key(pt):
    match = re.match(r"(\d+)", str(pt.id))
    return (int(match.group(1)), str(pt.id)[len(match.group(1)):]) if match else (0, str(pt.id))


def format_report(engine) -> str:
    """Formats the simulation report as a string without touching disk."""
    buf = io.StringIO()
    cylinders = engine.geometry.cylinders if hasattr(engine, "geometry") else 1
    components = getattr(engine, "components", [engine])

    # --- HEADER ---
    buf.write(f"{'=' * 95}\n")
    buf.write(f"       SIMULATION REPORT: {engine.name}\n")
    buf.write(f"{'=' * 95}\n\n")

    # --- 1. CYCLE PERFORMANCE ---
    buf.write("--- CYCLE PERFORMANCE ---\n")
    if hasattr(engine, "power"):
        rpm_str = f" @ {engine.rpm:.0f} RPM" if getattr(engine, "rpm", 0) > 0 else ""
        buf.write(f"Indicated Net Power:        {engine.power:10.2f} kW{rpm_str}\n")
    buf.write(f"Total Heat Added (Qin):     {engine.Q_in:10.2f} J\n")
    buf.write(f"Total Heat Rejected (Qout): {engine.Q_out:10.2f} J\n")
    buf.write(f"Net Work Output (Wnet):     {engine.W:10.2f} J\n")

    if engine.Q_in > 0:
        eff = (engine.W / engine.Q_in) * 100.0
        buf.write(f"Thermal Efficiency:         {eff:10.2f} %\n")
    else:
        buf.write("Thermal Efficiency:                N/A\n")
    buf.write("\n")

    # --- 2. STATE POINTS TABLE ---
    buf.write("--- STATE POINTS ---\n")
    header_pts = (
        f"{'ID':<4} | {'P [bar]':>9} | {'T [K]':>8} | "
        f"{'v [m3/kg]':>10} | {'V [l/cyl]':>10} | {'m [kg/cyl]':>10} | "
        f"{'V_total [l]':>11} | {'m_total [kg]':>12}"
    )
    buf.write(header_pts + "\n")
    buf.write("-" * len(header_pts) + "\n")

    # Deduplicate points across components while preserving whether each point is
    # per-cylinder (Cylinder) or engine-total (Compressor / Intercooler / Turbine).
    # For shared junction points (intake/exhaust), prefer Cylinder so BDC volumes match.
    point_entries: dict = {}
    for comp in components:
        is_per_cyl = getattr(comp, "is_per_cylinder", False)
        for pt_id, pt in comp.points.items():
            if pt_id not in point_entries or is_per_cyl:
                point_entries[pt_id] = (pt, is_per_cyl)

    sorted_entries = sorted(point_entries.values(), key=lambda item: _point_sort_key(item[0]))

    for pt, is_per_cyl in sorted_entries:
        p_bar = pt.props.get("p", 0.0) / 1e5
        t_val = pt.props.get("T", 0.0)
        v_spec = pt.props.get("v", 0.0)
        m_raw = pt.props.get("m", 0.0)
        V_raw_l = pt.props.get("V", 0.0) * 1000.0

        if is_per_cyl:
            m_cyl = m_raw
            V_cyl_l = V_raw_l
            m_tot = m_cyl * cylinders
            V_tot_l = V_cyl_l * cylinders
        else:
            m_tot = m_raw
            V_tot_l = V_raw_l
            m_cyl = m_tot / cylinders
            V_cyl_l = V_tot_l / cylinders

        line = (
            f"{str(pt.id):<4} | {p_bar:9.3f} | {t_val:8.1f} | "
            f"{v_spec:10.4f} | {V_cyl_l:10.4f} | {m_cyl:10.5f} | "
            f"{V_tot_l:11.4f} | {m_tot:12.5f}"
        )
        buf.write(line + "\n")
    buf.write("\n")

    # --- 3. PROCESS TABLE ---
    buf.write("--- PROCESS ENERGY BREAKDOWN ---\n")
    header_proc = (
        f"{'Process Name':<30} | {'w [kJ/kg]':>10} | {'W_tot [J]':>10} | "
        f"{'q [kJ/kg]':>10} | {'Q_tot [J]':>10}"
    )
    buf.write(header_proc + "\n")
    buf.write("-" * len(header_proc) + "\n")

    total_w_spec_sum = 0.0
    total_q_spec_sum = 0.0

    for comp in components:
        is_open = getattr(comp, "is_open_system", False)
        mult = cylinders if getattr(comp, "is_per_cylinder", False) else 1

        for p in comp.processes:
            w_spec = p.w_t if is_open else p.w
            W_tot = (p.W_t if is_open else p.W) * mult
            q_spec = p.q
            Q_tot = p.Q * mult

            total_w_spec_sum += w_spec
            total_q_spec_sum += q_spec

            line = (
                f"{p.name:<30} | {w_spec / 1000.0:10.2f} | {W_tot:10.1f} | "
                f"{q_spec / 1000.0:10.2f} | {Q_tot:10.1f}"
            )
            buf.write(line + "\n")

        vp = getattr(comp, "virtual_pump", None)
        if vp is not None:
            W_tot = vp.W * mult
            Q_tot = vp.Q * mult
            total_w_spec_sum += vp.w
            total_q_spec_sum += vp.q
            line = (
                f"{vp.name:<30} | {vp.w / 1000.0:10.2f} | {W_tot:10.1f} | "
                f"{vp.q / 1000.0:10.2f} | {Q_tot:10.1f}"
            )
            buf.write(line + "\n")

    buf.write("-" * len(header_proc) + "\n")

    # Totals row: report specific net work/heat relative to trapped cylinder mass when available
    cyl_comp = next((c for c in components if getattr(c, "is_per_cylinder", False)), None)
    net_Q_total = engine.Q_in - engine.Q_out
    if cyl_comp is not None and cyl_comp.processes:
        total_trapped_mass = cyl_comp.processes[0].mass * cylinders
        w_net_spec = engine.W / total_trapped_mass if total_trapped_mass > 0 else 0.0
        q_net_spec = net_Q_total / total_trapped_mass if total_trapped_mass > 0 else 0.0
    else:
        w_net_spec = total_w_spec_sum
        q_net_spec = total_q_spec_sum

    line_total = (
        f"{'TOTALS':<30} | "
        f"{w_net_spec / 1000.0:10.2f} | {engine.W:10.1f} | "
        f"{q_net_spec / 1000.0:10.2f} | {net_Q_total:10.1f}"
    )
    buf.write(line_total + "\n")

    return buf.getvalue()


def write_report(engine, filename_suffix: str = "_report.txt", file_dir_path: str = "reports") -> str:
    """Exports simulation results to a formatted text file and returns the path."""
    os.makedirs(file_dir_path, exist_ok=True)
    safe_name = engine.name.replace(" ", "_")
    file_path = os.path.join(file_dir_path, f"{safe_name}{filename_suffix}")

    content = format_report(engine)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Report saved: {file_path}")
    return file_path


def print_report(engine):
    """Prints the formatted report directly to the console without creating temp files."""
    print(format_report(engine))


# -------------------------
# --- PLOTTING FUNCTIONS
# -------------------------
def _plot_on_axis(ax, cycles, mode: str, log_x: bool = False, log_y: bool = False, cylinders: int = 1):
    """Internal helper to draw a specific diagram type on a given matplotlib axis."""
    colors = ["b", "r", "g", "m", "c"]

    config = {
        "pv": ("p-v Diagram (Specific)", "Specific Volume [m³/kg]", "Pressure [Pa]", "v", "p", "path_v", "path_p"),
        "pV": ("p-V Diagram (Total)", "Total Volume [m³]", "Pressure [Pa]", "V", "p", "path_V", "path_p"),
        "ts": ("T-s Diagram", "Entropy [J/kg*K]", "Temperature [K]", "s", "T", "path_s", "path_t"),
    }

    if mode not in config:
        return

    title, xlab, ylab, pt_x, pt_y, path_x, path_y = config[mode]

    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")

    cycle_list = cycles if isinstance(cycles, list) else [cycles]
    has_closed_system = any(not getattr(c, "is_open_system", False) for c in cycle_list)
    plotted_count = 0

    for idx, cyc in enumerate(cycle_list):
        if mode == "pV" and (
            getattr(cyc, "hide_in_pV", False)
            or (has_closed_system and getattr(cyc, "is_open_system", False))
        ):
            continue

        col = colors[idx % len(colors)]
        plotted_count += 1
        label_added = False
        hidden_points = set()
        x_scale = cylinders if (mode == "pV" and getattr(cyc, "is_per_cylinder", False)) else 1.0

        # Prefer attaching legend label to a solid line if the component has one
        visible_procs = [
            p for p in cyc.processes
            if not (mode in ("pv", "ts") and getattr(p, "is_pumping", False))
        ]
        has_solid = any(
            not (getattr(p, "is_dashed", False) or getattr(p, "skip_energy", False))
            for p in visible_procs
        )

        # 1. Draw Processes (Lines)
        for p in cyc.processes:
            if mode in ("pv", "ts") and getattr(p, "is_pumping", False):
                if p.end.id not in (cyc.processes[0].start.id,):
                    hidden_points.add(p.end.id)
                continue

            px = getattr(p, path_x, [])
            py = getattr(p, path_y, [])
            is_dashed = getattr(p, "is_dashed", False) or getattr(p, "skip_energy", False)
            linestyle = "--" if is_dashed else "-"

            if len(px) > 0 and len(py) > 0:
                should_label = (not label_added) and (not is_dashed or not has_solid)
                lbl = cyc.name if should_label else None
                ax.plot(px * x_scale, py, color=col, lw=2, alpha=0.8, label=lbl, linestyle=linestyle)
                if should_label:
                    label_added = True

        # 2. Draw State Points (Dots)
        for pt in cyc.points.values():
            if pt.id in hidden_points:
                continue

            val_x = pt.props.get(pt_x)
            val_y = pt.props.get(pt_y)

            if val_x is not None and val_y is not None:
                ax.plot(val_x * x_scale, val_y, "ko", markersize=4)
                ax.text(val_x * x_scale, val_y, f" {pt.id}", fontsize=10, weight="bold", va="bottom")

    ax.grid(True, linestyle="--", alpha=0.6)

    if plotted_count > 1:
        ax.legend()


def draw_diagrams(
    cycles,
    mode: Optional[list[str] | str] = None,
    log_x: bool = False,
    log_y: bool = False,
    cylinders: int = 1,
):
    """Plots the requested diagrams in a single window with subplots."""
    if mode is None:
        mode = ["pv", "ts"]
    if isinstance(mode, str):
        mode = [mode]
    valid_modes = [m for m in mode if m in ("pv", "pV", "ts")]
    num = len(valid_modes)
    if num == 0:
        return

    fig, axes = plt.subplots(1, num, figsize=(6 * num, 5))
    if num == 1:
        axes = [axes]

    for ax, m in zip(axes, valid_modes):
        _plot_on_axis(ax, cycles, m, log_x, log_y, cylinders=cylinders)

    plt.tight_layout()
    plt.show()


def save_diagrams(
    cycles,
    mode: Optional[list[str] | str] = None,
    log_x: bool = False,
    log_y: bool = False,
    prefix: str = "cycle",
    save_dir_path: str = "reports",
    cylinders: int = 1,
):
    """Saves the requested diagrams as separate .png files."""
    if mode is None:
        mode = ["pv", "ts"]
    if isinstance(mode, str):
        mode = [mode]
    valid_modes = [m for m in mode if m in ("pv", "pV", "ts")]

    os.makedirs(save_dir_path, exist_ok=True)
    cycle_list = cycles if isinstance(cycles, list) else [cycles]
    safe_prefix = prefix.replace(" ", "_")

    for m in valid_modes:
        fig, ax = plt.subplots(figsize=(6, 5))
        _plot_on_axis(ax, cycle_list, m, log_x, log_y, cylinders=cylinders)

        suffix = "pV_total" if m == "pV" else m
        if log_x or log_y:
            suffix += "_log"
        file_path = os.path.join(save_dir_path, f"{safe_prefix}_{suffix}.png")

        plt.tight_layout()
        plt.savefig(file_path, dpi=300)
        plt.close(fig)
        print(f"Diagram saved: {file_path}")
