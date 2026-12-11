







































"""
main.py - Walkthrough of the engine_builder project.

Part 1: Standalone thermodynamic cycle (Ideal Brayton cycle) using thermodynamics.py + reports.py
Part 2: Step-by-step creation of a turbocharged engine using engine.py
Part 3: Applying Python loops, data structures, and plotting to sweep engine parameters


from types import SimpleNamespace

import matplotlib.pyplot as plt

# 1. Core thermodynamics classes
from thermodynamics import (
    Fluid,
    IsentropicProcess,
    IsobaricProcess,
    StatePoint,
)

# 2. Engine architecture classes
from engine import (
    Compressor,
    Cylinder,
    Engine,
    Geometry,
    Intercooler,
    Turbine,
)

# 3. Reporting and visualization helpers
from reports import draw_diagrams, print_report, save_diagrams


# Set to True if you want interactive matplotlib windows to pop up when running main.py
SHOW_PLOTS = False
OUTPUT_DIR = "reports"


# =============================================================================
# PART 1: PURE THERMODYNAMICS (Ideal Brayton Cycle)
# =============================================================================
# Note: A true Rankine cycle involves liquid-vapor phase change (water/steam),
# which requires real-fluid property tables. Because thermodynamics.py is a pure
# ideal-gas model, we build its gas-turbine counterpart — the Ideal Brayton cycle —
# which uses the exact same 4-process topology:
#   1 -> 2 : Isentropic compression
#   2 -> 3 : Isobaric heat addition
#   3 -> 4 : Isentropic expansion
#   4 -> 1 : Isobaric heat rejection
def run_part1_brayton_cycle():
    print("\n" + "=" * 65)
    print("PART 1: IDEAL BRAYTON CYCLE (thermodynamics.py only)")
    print("=" * 65)

    air = Fluid("Air")
    pressure_ratio = 8.0
    T_max = 1400.0  # Peak turbine inlet temperature [K]

    # Define initial ambient state (1 kg specific basis)
    pt1 = StatePoint(fluid=air, id=1, p=101325.0, T=300.0)

    # Chain the 4 ideal-gas processes
    p12 = IsentropicProcess("Compressor", pt1, target_type="p", target_val=pt1.props["p"] * pressure_ratio, id_end=2)
    p23 = IsobaricProcess("Combustor", p12.end, target_type="T", target_val=T_max, id_end=3)
    p34 = IsentropicProcess("Turbine", p23.end, target_type="p", target_val=pt1.props["p"], id_end=4)
    p41 = IsobaricProcess("Heat Rejection", p34.end, end_point=pt1, is_dashed=True)

    processes = [p12, p23, p34, p41]
    points = {pt1.id: pt1, p12.end.id: p12.end, p23.end.id: p23.end, p34.end.id: p34.end}

    # Open-system steady-flow energy balance (using w_t for shaft work and q for heat)
    w_comp = p12.w_t
    w_turb = p34.w_t
    w_net = w_comp + w_turb
    q_in = p23.q
    q_out = abs(p41.q)
    eta = w_net / q_in
    eta_theory = 1.0 - (pressure_ratio ** -((air.kappa - 1.0) / air.kappa))

    for pt in points.values():
        print(f"  {pt}")
    print("-" * 65)
    print(f"  Compressor Work : {w_comp / 1000:8.2f} kJ/kg")
    print(f"  Turbine Work    : {w_turb / 1000:8.2f} kJ/kg")
    print(f"  Net Work        : {w_net / 1000:8.2f} kJ/kg")
    print(f"  Heat Added      : {q_in / 1000:8.2f} kJ/kg")
    print(f"  Heat Rejected   : {q_out / 1000:8.2f} kJ/kg")
    print(f"  Efficiency      : {eta * 100:8.2f} % (theoretical: {eta_theory * 100:.2f} %)")

    # Package as a lightweight cycle object compatible with reports.py plotters
    brayton_cycle = SimpleNamespace(
        name="Ideal Brayton Cycle",
        points=points,
        processes=processes,
        is_open_system=True,
    )

    save_diagrams(
        brayton_cycle,
        mode=["pv", "ts"],
        log_y=True,
        prefix="Part1_Brayton",
        save_dir_path=OUTPUT_DIR,
    )
    if SHOW_PLOTS:
        draw_diagrams(brayton_cycle, mode=["pv", "ts"], log_y=True)


# =============================================================================
# PART 2: STEP-BY-STEP ENGINE CREATION (engine.py)
# =============================================================================
def run_part2_simple_engine():
    print("\n" + "=" * 65)
    print("PART 2: STEP-BY-STEP TURBOCHARGED ENGINE CREATION")
    print("=" * 65)

    # Step 1: Working fluid and ambient intake air
    air = Fluid("Air")
    ambient = StatePoint(fluid=air, id=1, p=101325.0, T=298.15)

    # Step 2: Engine geometry (2.0 L Inline-4, CR = 10.0)
    geo = Geometry(
        bore=0.086,
        stroke=0.086,
        con_rod=0.145,
        compression_ratio=10.0,
        cylinders=4,
    )

    # Step 3: Build individual engine components in airflow order
    compressor = Compressor("Turbo Compressor", pressure_ratio=1.8)
    intercooler = Intercooler("Intercooler", delta_T=40.0)
    cylinder = Cylinder(
        "Main Cycle",
        compression_ratio=geo.compression_ratio,
        pressure_ratio=2.4,
        cutoff_ratio=1.3,
        blowout=True,
    )
    turbine = Turbine(
        "Exhaust Turbine",
        p_out=ambient.props["p"],
        p_manifold_initial=ambient.props["p"] * 1.4,
    )

    # Step 4: Assemble the Engine and simulate at 4000 RPM
    engine = Engine(
        name="Part2_Simple_Turbo_I4",
        geometry=geo,
        components=[compressor, intercooler, cylinder, turbine],
    )
    engine.simulate(rpm=4000.0, start_point=ambient)

    # Step 5: Inspect console report and export diagrams
    print_report(engine)
    save_diagrams(
        engine.components,
        mode=["pV", "pv", "ts"],
        log_y=True,
        prefix=engine.name,
        save_dir_path=OUTPUT_DIR,
        cylinders=geo.cylinders,
    )
    if SHOW_PLOTS:
        draw_diagrams(engine.components, mode=["pV", "pv", "ts"], log_y=True, cylinders=geo.cylinders)


# =============================================================================
# PART 3: PYTHON LOOPS, PARAMETER SWEEPS & MULTI-CYCLE VISUALIZATION
# =============================================================================
def run_part3_parameter_sweeps():
    print("\n" + "=" * 65)
    print("PART 3: PARAMETER SWEEPS WITH LOOPS & VISUALIZATION")
    print("=" * 65)

    air = Fluid("Air")
    ambient = StatePoint(fluid=air, id=1, p=101325.0, T=298.15)

    # --- Sweep A: Compression ratio sweep on a naturally aspirated 2.0 L I4 ---
    compression_ratios = [8.0, 9.5, 11.0, 12.5, 14.0]
    cr_results = []

    print("\n[Sweep A] Naturally Aspirated 2.0L I4 @ 5000 RPM vs. Compression Ratio")
    print(f"  {'CR':>5} | {'Power [kW]':>10} | {'Efficiency [%]':>14} | {'Peak P [bar]':>12}")
    print("  " + "-" * 50)

    for cr in compression_ratios:
        geo = Geometry(bore=0.086, stroke=0.086, con_rod=0.145, compression_ratio=cr, cylinders=4)
        cyl = Cylinder("NA Cylinder", compression_ratio=cr, pressure_ratio=3.0, cutoff_ratio=1.1, blowout=False)
        eng = Engine(f"NA_CR_{cr}", geometry=geo, components=[cyl])
        eng.simulate(rpm=5000.0, start_point=ambient)

        peak_p_bar = max(pt.props["p"] for pt in eng.points.values()) / 1e5
        cr_results.append({
            "cr": cr,
            "power_kw": eng.power,
            "efficiency_pct": eng.thermal_efficiency * 100.0,
            "peak_p_bar": peak_p_bar,
        })
        print(f"  {cr:5.1f} | {eng.power:10.2f} | {eng.thermal_efficiency * 100:14.2f} | {peak_p_bar:12.1f}")

    # Plot Sweep A results with matplotlib
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    crs = [r["cr"] for r in cr_results]
    effs = [r["efficiency_pct"] for r in cr_results]
    peaks = [r["peak_p_bar"] for r in cr_results]

    ax1.plot(crs, effs, "b-o", lw=2, label="Thermal Efficiency [%]")
    ax1.set_xlabel("Compression Ratio [-]")
    ax1.set_ylabel("Thermal Efficiency [%]", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(crs, peaks, "r--s", lw=2, label="Peak Cylinder Pressure [bar]")
    ax2.set_ylabel("Peak Cylinder Pressure [bar]", color="r")
    ax2.tick_params(axis="y", labelcolor="r")

    plt.title("Effect of Compression Ratio (NA 2.0L I4 @ 5000 RPM)")
    fig.tight_layout()
    sweep_plot_path = f"{OUTPUT_DIR}/Part3_CR_Sweep.png"
    plt.savefig(sweep_plot_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)
    print(f"  Sweep chart saved: {sweep_plot_path}")

    # --- Sweep B: Boost pressure sweep overlaying Cylinder cycles via reports.py ---
    boost_ratios = [1.2, 1.6, 2.0]
    compared_cylinders = []

    print("\n[Sweep B] Turbocharged 2.0L I4 @ 4000 RPM vs. Compressor Pressure Ratio")
    print(f"  {'PR':>5} | {'Power [kW]':>10} | {'Efficiency [%]':>14} | {'P_man [bar]':>11}")
    print("  " + "-" * 49)

    for pr in boost_ratios:
        geo = Geometry(bore=0.086, stroke=0.086, con_rod=0.145, compression_ratio=9.5, cylinders=4)
        comp = Compressor("Compressor", pressure_ratio=pr)
        # Scale cooling conservatively so charge air stays above ambient
        ic_drop = 15.0 * (pr - 1.0)
        ic = Intercooler("Intercooler", delta_T=ic_drop)
        cyl = Cylinder(
            f"Boost PR={pr:.1f}",
            compression_ratio=geo.compression_ratio,
            pressure_ratio=2.3,
            cutoff_ratio=1.25,
            blowout=True,
        )
        turb = Turbine("Turbine", p_out=ambient.props["p"], p_manifold_initial=ambient.props["p"] * 1.3)

        eng = Engine(f"Turbo_PR_{pr:.1f}", geometry=geo, components=[comp, ic, cyl, turb])
        eng.simulate(rpm=4000.0, start_point=ambient)

        compared_cylinders.append(cyl)
        print(f"  {pr:5.1f} | {eng.power:10.2f} | {eng.thermal_efficiency * 100:14.2f} | {turb.p_manifold / 1e5:11.3f}")

    # Reuse reports.save_diagrams to compare all 3 boost levels on the same p-V & T-s plots
    save_diagrams(
        compared_cylinders,
        mode=["pV", "ts"],
        log_y=True,
        prefix="Part3_Boost_Comparison",
        save_dir_path=OUTPUT_DIR,
        cylinders=4,
    )
    if SHOW_PLOTS:
        draw_diagrams(compared_cylinders, mode=["pV", "ts"], log_y=True, cylinders=4)


if __name__ == "__main__":
    run_part1_brayton_cycle()
    run_part2_simple_engine()
    run_part3_parameter_sweeps()
"""