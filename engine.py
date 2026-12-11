from __future__ import annotations

import json
import math
import matplotlib.pyplot as plt # used for demonstration of engine performance across RPMs, can be deleted if not needed
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from reports import save_diagrams, write_report
from thermodynamics import (
    Fluid,
    GasExchangeProcess,
    IsentropicProcess,
    IsobaricProcess,
    IsochoricProcess,
    IsothermalProcess,
    StatePoint,
)


@dataclass
class Geometry:
    bore: float
    stroke: float
    con_rod: float
    compression_ratio: float
    cylinders: int = 1

    def __post_init__(self):
        if self.bore <= 0:
            raise ValueError(f"bore must be positive (got {self.bore}).")
        if self.stroke <= 0:
            raise ValueError(f"stroke must be positive (got {self.stroke}).")
        if self.con_rod <= 0:
            raise ValueError(f"con_rod must be positive (got {self.con_rod}).")
        if self.compression_ratio <= 1.0:
            raise ValueError(f"compression_ratio must be > 1.0 (got {self.compression_ratio}).")
        if self.cylinders < 1 or not isinstance(self.cylinders, int):
            raise ValueError(f"cylinders must be a positive integer (got {self.cylinders}).")

    def disp_per_cyl(self) -> float:
        return (math.pi / 4.0) * (self.bore ** 2) * self.stroke

    def disp_total(self) -> float:
        return self.disp_per_cyl() * self.cylinders

    def clearance_per_cyl(self) -> float:
        return self.disp_per_cyl() / (self.compression_ratio - 1.0)

    def clearance_total(self) -> float:
        return self.clearance_per_cyl() * self.cylinders

    def volume_per_cyl(self) -> float:
        return self.disp_per_cyl() + self.clearance_per_cyl()

    def volume_total(self) -> float:
        return self.volume_per_cyl() * self.cylinders


# -------------------------
# --- COMPONENT (Abstract Base)
# -------------------------
class Component(ABC):
    def __init__(self, name: str):
        self.name = name
        self.points: dict[int, StatePoint] = {}
        self.processes: list = []

        self.W = 0.0
        self.Q_in = 0.0
        self.Q_out = 0.0

        # System classification defaults
        self.is_open_system = False
        self.is_per_cylinder = False
        self.hide_in_pV = False

    @abstractmethod
    def simulate_specific(self, start_point: StatePoint, next_id: Optional[int] = None) -> StatePoint:
        pass

    def scale_to_mass(self, mass: float):
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0

        for p in self.processes:
            p.update_mass(mass)

            if self.is_open_system:
                self.W += p.W_t  # Steady-flow shaft work (-integral v dp)
            else:
                self.W += p.W    # Closed-system boundary work (integral p dv)

            if p.Q > 0:
                self.Q_in += p.Q
            else:
                self.Q_out += abs(p.Q)

    def reset(self):
        self.points.clear()
        self.processes.clear()
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0


# -------------------------
# --- COMPRESSOR
# -------------------------
class Compressor(Component):
    def __init__(self, name: str, pressure_ratio: float):
        super().__init__(name)
        if pressure_ratio < 1.0:
            raise ValueError(f"Compressor '{name}': pressure_ratio must be >= 1.0 (got {pressure_ratio}).")
        self.pressure_ratio = float(pressure_ratio)
        self.is_open_system = True

    def simulate_specific(self, start_point: StatePoint, next_id: Optional[int] = None) -> StatePoint:
        entry = start_point.clone()
        id_end = next_id if next_id is not None else entry.id + 1
        p2_target = entry.props["p"] * self.pressure_ratio

        self.proc12 = IsentropicProcess(
            "Isentropic compression",
            start_point=entry,
            target_type="p",
            target_val=p2_target,
            id_end=id_end,
        )

        self.processes = [self.proc12]
        self.points[entry.id] = entry
        self.points[self.proc12.end.id] = self.proc12.end

        return self.proc12.end


# -------------------------
# --- INTERCOOLER
# -------------------------
class Intercooler(Component):
    def __init__(self, name: str, delta_T: float):
        super().__init__(name)
        if delta_T < 0.0:
            raise ValueError(f"Intercooler '{name}': delta_T must be non-negative (got {delta_T}).")
        self.delta_T = float(delta_T)
        self.is_open_system = True  # Steady-flow heat exchanger: zero shaft work (w_t = 0)

    def simulate_specific(self, start_point: StatePoint, next_id: Optional[int] = None) -> StatePoint:
        entry = start_point.clone()
        id_end = next_id if next_id is not None else entry.id + 1
        T2 = entry.props["T"] - self.delta_T
        if T2 <= 0.0:
            raise ValueError(
                f"Intercooler '{self.name}': delta_T={self.delta_T} K exceeds inlet temperature "
                f"T_in={entry.props['T']:.2f} K."
            )

        self.proc12 = IsobaricProcess(
            "Isobaric cooling",
            start_point=entry,
            target_type="T",
            target_val=T2,
            id_end=id_end,
        )

        self.processes = [self.proc12]
        self.points[entry.id] = entry
        self.points[self.proc12.end.id] = self.proc12.end

        return self.proc12.end


# -------------------------
# --- CYLINDER
# -------------------------
class VirtualPump:
    def __init__(self, w: float, W: float):
        self.name = "Virtual Pumping Work"
        self.w = w
        self.w_t = 0.0
        self.W = W
        self.W_t = 0.0
        self.q = 0.0
        self.Q = 0.0


class Cylinder(Component):
    def __init__(
        self,
        name: str,
        compression_ratio: float,
        pressure_ratio: float,
        cutoff_ratio: float,
        blowout: bool = False,
    ):
        super().__init__(name)
        if compression_ratio <= 1.0:
            raise ValueError(f"Cylinder '{name}': compression_ratio must be > 1.0 (got {compression_ratio}).")
        if pressure_ratio < 1.0:
            raise ValueError(f"Cylinder '{name}': pressure_ratio must be >= 1.0 (got {pressure_ratio}).")
        if cutoff_ratio < 1.0:
            raise ValueError(f"Cylinder '{name}': cutoff_ratio must be >= 1.0 (got {cutoff_ratio}).")
        if cutoff_ratio > compression_ratio:
            raise ValueError(
                f"Cylinder '{name}': cutoff_ratio ({cutoff_ratio}) cannot exceed "
                f"compression_ratio ({compression_ratio})."
            )

        self.cr = float(compression_ratio)
        self.pr = float(pressure_ratio)
        self.cutoff = float(cutoff_ratio)
        self.blowout = bool(blowout)
        self.p_exhaust = 101325.0
        self.is_per_cylinder = True
        self.virtual_pump: Optional[VirtualPump] = None

    def reset(self):
        super().reset()
        self.virtual_pump = None

    def simulate_specific(self, start_point: StatePoint, next_id: Optional[int] = None) -> StatePoint:
        entry = start_point.clone()
        nid = next_id if next_id is not None else entry.id + 1

        v_bdc = entry.props["v"]
        v_tdc = v_bdc / self.cr

        # Save variables for pumping work calculation
        self.p_intake = entry.props["p"]
        self.v_disp = v_bdc - v_tdc

        # 1. Closed power loop (Compression -> Dual Combustion -> Expansion)
        self.proc12 = IsentropicProcess("Compression", entry, "v", v_tdc, id_end=nid)
        p3_target = self.proc12.end.props["p"] * self.pr
        self.proc23 = IsochoricProcess("Combustion(V)", self.proc12.end, "p", p3_target, id_end=nid + 1)
        v4_target = self.proc23.end.props["v"] * self.cutoff
        self.proc34 = IsobaricProcess("Combustion(P)", self.proc23.end, "v", v4_target, id_end=nid + 2)
        self.proc45 = IsentropicProcess("Expansion", self.proc34.end, "v", v_bdc, id_end=nid + 3)

        # Idealized exhaust heat rejection closing the power loop (negative)
        q_exhaust_rej = entry.fluid.cv * (entry.props["T"] - self.proc45.end.props["T"])

        if self.blowout:
            # Physical open-system gas-exchange pumping loop (variable cylinder mass)
            p5 = self.proc45.end.props["p"]
            T5 = self.proc45.end.props["T"]
            kappa = entry.fluid.kappa

            # Remaining in-cylinder gas expands isentropically during exhaust blowdown
            T_exh = T5 * ((self.p_exhaust / p5) ** ((kappa - 1.0) / kappa))

            pt_blowdown = StatePoint(entry.fluid, nid + 4, p=self.p_exhaust, T=T_exh)
            pt_exh_tdc = StatePoint(entry.fluid, nid + 5, p=self.p_exhaust, T=T_exh)
            pt_in_tdc = StatePoint(entry.fluid, nid + 6, p=self.p_intake, T=entry.props["T"])

            self.proc56 = GasExchangeProcess(
                "Exhaust Blowdown",
                start_point=self.proc45.end,
                end_point=pt_blowdown,
                v_start_ref=v_bdc,
                v_end_ref=v_bdc,
                p_const=None,
                q_spec=q_exhaust_rej,
            )
            self.proc67 = GasExchangeProcess(
                "Exhaust Stroke",
                start_point=pt_blowdown,
                end_point=pt_exh_tdc,
                v_start_ref=v_bdc,
                v_end_ref=v_tdc,
                p_const=self.p_exhaust,
                q_spec=0.0,
            )
            self.proc78 = GasExchangeProcess(
                "Valve Transition",
                start_point=pt_exh_tdc,
                end_point=pt_in_tdc,
                v_start_ref=v_tdc,
                v_end_ref=v_tdc,
                p_const=None,
                q_spec=0.0,
            )
            self.proc81 = GasExchangeProcess(
                "Intake Stroke",
                start_point=pt_in_tdc,
                end_point=entry,
                v_start_ref=v_tdc,
                v_end_ref=v_bdc,
                p_const=self.p_intake,
                q_spec=0.0,
            )

            self.processes = [
                self.proc12,
                self.proc23,
                self.proc34,
                self.proc45,
                self.proc56,
                self.proc67,
                self.proc78,
                self.proc81,
            ]
        else:
            # Idealized closed cycle (dashed constant-volume heat rejection + virtual pumping work)
            self.proc51 = IsochoricProcess(
                "Exhaust (Idealized)",
                self.proc45.end,
                end_point=entry,
                is_dashed=True,
            )
            self.processes = [self.proc12, self.proc23, self.proc34, self.proc45, self.proc51]

        self.points[entry.id] = entry
        for p in self.processes:
            self.points[p.end.id] = p.end

        return self.proc45.end

    def scale_to_mass(self, mass: float):
        super().scale_to_mass(mass)

        if not self.blowout:
            w_pump = (self.p_intake - self.p_exhaust) * self.v_disp
            W_pump = w_pump * mass
            self.W += W_pump
            self.virtual_pump = VirtualPump(w_pump, W_pump)
        else:
            self.virtual_pump = None


# -------------------------
# --- TURBINE
# -------------------------
class Turbine(Component):
    def __init__(self, name: str, p_out: float, p_manifold_initial: float):
        """
        p_out: Final ambient/tailpipe pressure [Pa].
        p_manifold_initial: Initial guess of exhaust manifold pressure before balancing [Pa].
        """
        super().__init__(name)
        if p_out <= 0:
            raise ValueError(f"Turbine '{name}': p_out must be positive (got {p_out}).")
        if p_manifold_initial <= 0:
            raise ValueError(f"Turbine '{name}': p_manifold_initial must be positive (got {p_manifold_initial}).")

        self.p_manifold_initial = float(p_manifold_initial)
        self.p_manifold = float(p_manifold_initial)
        self.p_out = float(p_out)
        self.is_open_system = True
        self.hide_in_pV = True

    def simulate_specific(self, start_point: StatePoint, next_id: Optional[int] = None) -> StatePoint:
        entry = start_point.clone()
        nid = next_id if next_id is not None else entry.id + 1

        # 1. Exhaust blowdown into manifold (kept as isothermal process per design)
        self.exp_blowdown = IsothermalProcess(
            "Exhaust Blowdown (Manifold)",
            start_point=entry,
            target_type="p",
            target_val=self.p_manifold,
            id_end=nid,
            skip_energy=True,
        )

        # 2. Isentropic turbine expansion to tailpipe pressure
        self.exp_turbine = IsentropicProcess(
            "Turbine Expansion",
            start_point=self.exp_blowdown.end,
            target_type="p",
            target_val=self.p_out,
            id_end=nid + 1,
        )

        self.processes = [self.exp_blowdown, self.exp_turbine]

        self.points[entry.id] = entry
        self.points[self.exp_blowdown.end.id] = self.exp_blowdown.end
        self.points[self.exp_turbine.end.id] = self.exp_turbine.end

        return self.exp_turbine.end


# -------------------------
# --- ENGINE (The Container)
# -------------------------
class Engine:
    def __init__(self, name: str, geometry: Geometry, components: list[Component]):
        self.name = name
        self.geometry = geometry
        self.components = components

        for comp in self.components:
            if isinstance(comp, Cylinder) and not math.isclose(
                comp.cr, self.geometry.compression_ratio, rel_tol=1e-9
            ):
                raise ValueError(
                    f"Compression ratio mismatch: Geometry has {self.geometry.compression_ratio}, "
                    f"but Cylinder '{comp.name}' has {comp.cr}."
                )

        self.W = 0.0
        self.Q_in = 0.0
        self.Q_out = 0.0
        self.power = 0.0
        self.rpm = 0.0
        self.is_turbocharged = False

    def simulate(self, rpm: float, start_point: StatePoint, tolerance: float = 1e-3):
        if rpm <= 0:
            raise ValueError(f"rpm must be positive (got {rpm}).")
        if tolerance <= 0:
            raise ValueError(f"tolerance must be positive (got {tolerance}).")

        self.rpm = float(rpm)
        compressor = next((c for c in self.components if isinstance(c, Compressor)), None)
        turbine = next((c for c in self.components if isinstance(c, Turbine)), None)
        cylinder = next((c for c in self.components if isinstance(c, Cylinder)), None)
        self.is_turbocharged = compressor is not None and turbine is not None

        # Non-turbocharged (NA or Supercharged): single pass
        if not self.is_turbocharged:
            self._run_pass(rpm, start_point)
            return

        # --- TURBOCHARGER BALANCING (Bracketed Secant with Bisection Fallback) ---
        # Signed energy balance: turbine.W (+) + compressor.W (-) == 0
        def eval_balance(p_man: float) -> float:
            turbine.p_manifold = p_man
            self._run_pass(rpm, start_point)
            return turbine.W + compressor.W

        # Lower bound: tailpipe pressure (turbine produces 0 W, error = compressor.W <= 0)
        p_low = turbine.p_out
        err_low = eval_balance(p_low)
        if abs(err_low) < tolerance:
            print(f"[DEBUG] Turbo balanced at tailpipe pressure: {p_low / 1e5:.3f} bar")
            return

        # Upper bound: cylinder end-of-expansion pressure (cannot exceed blowdown source)
        p_max = cylinder.proc45.end.props["p"] if cylinder is not None else p_low * 20.0
        p_high = max(p_max, p_low * 1.001)
        err_high = eval_balance(p_high)

        if err_high < 0.0:
            print(
                f"[WARNING] Exhaust energy insufficient to balance compressor even at "
                f"p_manifold={p_high / 1e5:.3f} bar (residual={err_high:.2f} J)."
            )
            return

        # Start from clamped initial guess inside (p_low, p_high)
        p_curr = min(max(turbine.p_manifold_initial, p_low * 1.01), p_high * 0.99)
        err_curr = eval_balance(p_curr)
        if abs(err_curr) < tolerance:
            print(f"[DEBUG] Turbo balanced after 1 iteration! Manifold Pressure: {p_curr / 1e5:.3f} bar")
            return

        if err_curr < 0.0:
            p_prev, err_prev = p_low, err_low
            p_low, err_low = p_curr, err_curr
        else:
            p_prev, err_prev = p_high, err_high
            p_high, err_high = p_curr, err_curr

        for i in range(2, 51):
            # Try secant step; fall back to bisection if outside safe interior of bracket
            denom = err_curr - err_prev
            margin = 0.01 * (p_high - p_low)
            if denom != 0.0:
                p_next = p_curr - err_curr * (p_curr - p_prev) / denom
            else:
                p_next = 0.5 * (p_low + p_high)

            if not (p_low + margin < p_next < p_high - margin):
                p_next = 0.5 * (p_low + p_high)

            err_next = eval_balance(p_next)

            if abs(err_next) < tolerance or (p_high - p_low) < 1e-3:
                print(f"[DEBUG] Turbo balanced after {i} iterations! Manifold Pressure: {p_next / 1e5:.3f} bar")
                break

            if err_next < 0.0:
                p_low, err_low = p_next, err_next
            else:
                p_high, err_high = p_next, err_next

            p_prev, err_prev = p_curr, err_curr
            p_curr, err_curr = p_next, err_next
        else:
            print("[WARNING] Turbocharger balance loop reached max iterations without converging.")

    def _run_pass(self, rpm: float, start_point: StatePoint):
        """Executes a single thermodynamic pass through all components."""
        for comp in self.components:
            comp.reset()

        turbine = next((c for c in self.components if isinstance(c, Turbine)), None)
        p_exhaust = turbine.p_manifold if turbine is not None else start_point.props["p"]

        for comp in self.components:
            if isinstance(comp, Cylinder):
                comp.p_exhaust = p_exhaust

        current_state = start_point
        cylinder_intake_state = start_point
        next_id = start_point.id + 1

        for comp in self.components:
            if isinstance(comp, Cylinder):
                cylinder_intake_state = current_state

            current_state = comp.simulate_specific(current_state, next_id=next_id)
            if comp.points:
                next_id = max(next_id, max(comp.points.keys()) + 1)

            if isinstance(comp, Intercooler) and current_state.props["T"] < start_point.props["T"]:
                print(
                    f"[WARNING] Intercooler '{comp.name}' cooled charge air to "
                    f"{current_state.props['T']:.1f} K, below ambient {start_point.props['T']:.1f} K."
                )

        # Mass balance:
        # - Trapped mass per cylinder fills V_total = V_disp + V_clearance at BDC.
        # - Open-system components (Compressor, Intercooler, Turbine) process the
        #   inducted swept charge (V_disp_total) per 4-stroke cycle.
        intake_density = cylinder_intake_state.props["D"]
        if intake_density <= 0:
            raise ValueError(f"Invalid intake density: {intake_density}")

        mass_per_cyl = self.geometry.volume_per_cyl() * intake_density
        mass_inducted_total = self.geometry.disp_total() * intake_density

        # Scale component energies
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        for comp in self.components:
            if comp.is_per_cylinder:
                comp.scale_to_mass(mass_per_cyl)
                self.W += comp.W * self.geometry.cylinders
                self.Q_in += comp.Q_in * self.geometry.cylinders
                self.Q_out += comp.Q_out * self.geometry.cylinders
            else:
                comp.scale_to_mass(mass_inducted_total)
                # For a free-spooling turbocharger, compressor & turbine share a separate shaft
                # rather than adding directly to crankshaft work.
                if not (self.is_turbocharged and isinstance(comp, (Compressor, Turbine))):
                    self.W += comp.W
                self.Q_in += comp.Q_in
                self.Q_out += comp.Q_out

        # Indicated 4-stroke net power [kW]: 1 power cycle per 2 revolutions (rpm / 120)
        self.power = (self.W * rpm) / (120.0 * 1000.0)

    def report(self, save_files: bool = True):
        print("=" * 50)
        print(f"ENGINE REPORT: {self.name}")
        print("=" * 50)
        print(f"Net Power:       {self.power:.2f} kW")
        print(f"Total Work:      {self.W:.2f} J")
        print(f"Total Heat In:   {self.Q_in:.2f} J")
        print(f"Total Heat Out:  {self.Q_out:.2f} J")
        print(f"Efficiency:      {self.thermal_efficiency * 100:.2f} %")
        print("=" * 50)

        if save_files:
            write_report(self)
            save_diagrams(
                self.components,
                prefix=self.name,
                mode=["pV", "pv", "ts"],
                log_x=False,
                log_y=True,
                cylinders=self.geometry.cylinders,
            )

    @property
    def points(self) -> dict[int, StatePoint]:
        all_points: dict[int, StatePoint] = {}
        for c in self.components:
            for pt_id, pt in c.points.items():
                if pt_id not in all_points:
                    all_points[pt_id] = pt
        return all_points

    @property
    def processes(self) -> list:
        all_procs = []
        for c in self.components:
            all_procs.extend(c.processes)
        return all_procs

    @property
    def thermal_efficiency(self) -> float:
        return self.W / self.Q_in if self.Q_in > 0 else 0.0


# -------------------------
# --- JSON TEST RUNNER
# -------------------------
COMPONENT_REGISTRY = {
    "Compressor": Compressor,
    "Intercooler": Intercooler,
    "Cylinder": Cylinder,
    "Turbine": Turbine,
}


def build_engine_from_config(cfg: dict) -> tuple[Engine, StatePoint, dict]:
    fluid = Fluid(**cfg["fluid"])
    start_point = StatePoint(fluid=fluid, **cfg["ambient_state"])
    geometry = Geometry(**cfg["geometry"])

    components = []
    for comp_cfg in cfg["components"]:
        comp_type = comp_cfg["type"]
        if comp_type not in COMPONENT_REGISTRY:
            raise ValueError(f"Unknown component type: '{comp_type}'")
        params = {k: v for k, v in comp_cfg.items() if k != "type"}
        components.append(COMPONENT_REGISTRY[comp_type](**params))

    engine = Engine(cfg["name"], geometry=geometry, components=components)
    return engine, start_point, cfg["simulation"]


def run_test_runs(json_path: str = "test_runs.json", save_files: bool = True) -> list[Engine]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    engines = []
    for run_cfg in data["test_runs"]:
        engine, start_point, sim_cfg = build_engine_from_config(run_cfg)
        engine.simulate(start_point=start_point, **sim_cfg)

        comp = next((c for c in engine.components if isinstance(c, Compressor)), None)
        turb = next((c for c in engine.components if isinstance(c, Turbine)), None)
        if comp is not None:
            print(f"Compressor Work: {comp.W:.2f} J")
        if turb is not None:
            print(f"Turbine Work:    {turb.W:.2f} J")

        engine.report(save_files=save_files)
        print(f"Total Unique Points Count: {len(engine.points)}\n")
        engines.append(engine)

    return engines

# test run without runnging a json file to show the chronology of the engine simulation
def run_single_test_run() -> Engine:
    # Example configuration for a single test run
    fluid = Fluid(name="Air", R=287.0, cp=1005.0)
    geometry = Geometry(bore=0.1, stroke=0.1, con_rod=0.15, compression_ratio=10.0, cylinders=4)
    components = [
        Compressor(name="Compressor", pressure_ratio=2.0),
        Intercooler(name="Intercooler", delta_T=20.0),
        Cylinder(name="Cylinder", compression_ratio=10.0, pressure_ratio=2.0, cutoff_ratio=1.5, blowout=True),
        Turbine(name="Turbine", p_out=101325.0, p_manifold_initial=200000.0),
    ]
    engine = Engine(
        name="Test Engine",
        geometry= geometry,
        components=components
    )

    start_point = StatePoint(fluid=fluid, id=0, p=101325.0, T=300.0)

    sim_cfg = {"rpm": 3000.0, "tolerance": 1e-3}
    engine.simulate(start_point=start_point, **sim_cfg)
    engine.report(save_files=True)
    return engine

# function cycle_through_inlet_temperatures that loops through inlet temperatures and shows the effect on engine performance (efficiency and power) at a fixed RPM
def cycle_through_inlet_temperatures(engine: Engine, start_point: StatePoint, temp_values: list[float], rpm: float, tolerance: float = 1e-3):
    efficiency = []
    power = []
    for temp in temp_values:
        print(f"Simulating at {temp} K inlet temperature:")
        start_point.props["T"] = temp
        engine.simulate(start_point=start_point, rpm=rpm, tolerance=tolerance)
        efficiency.append(engine.thermal_efficiency * 100)
        power.append(engine.power)
        engine.report(save_files=False)
    return efficiency, power


if __name__ == "__main__":
    #run_test_runs(json_path="test_runs.json", save_files=True)


    # loop through tepmeratures and show the effect on engine performance (efficiency and power) at a fixed RPM
    muj_motor1 = run_single_test_run()
    zajimave_teploty = [280, 290, 300, 310, 320]
    efficiency, power = cycle_through_inlet_temperatures(muj_motor1, muj_motor1.points[0], zajimave_teploty, rpm=3000.0, tolerance=1e-3)

    #plt.plot(zajimave_teploty, efficiency, marker='o', label='Thermal Efficiency (%)')
    plt.plot(zajimave_teploty, power, marker='s', label='Power (kW)')
    plt.xlabel('Inlet Temperature (K)')
    plt.ylabel('Performance')
    plt.legend()
    plt.show()















"""



        
def cycle_through_RPMs(engine: Engine, start_point: StatePoint, rpm_values: list[float], tolerance: float = 1e-3):
    efficiency = []
    power = []
    for rpm in rpm_values:
        print(f"Simulating at {rpm} RPM:")
        engine.simulate(start_point=start_point, rpm=rpm, tolerance=tolerance)
        efficiency.append(engine.thermal_efficiency * 100)
        power.append(engine.power)
        engine.report(save_files=False)
    return efficiency, power

    
    # call the cycle_through_inlet_temperatures function to show the effect of inlet temperature on engine performance at a fixed RPM
    muj_motor1 = run_single_test_run()
    zajimave_teploty = [280, 290, 300, 310, 320]
    efficiency, power = cycle_through_inlet_temperatures(muj_motor1, muj_motor1.points[0], zajimave_teploty, rpm=3000.0, tolerance=1e-3)

    plt.plot(zajimave_teploty, efficiency, marker='o', label='Thermal Efficiency (%)')
    plt.plot(zajimave_teploty, power, marker='s', label='Power (kW)')
    plt.xlabel('Inlet Temperature (K)')
    plt.ylabel('Performance')
    plt.legend()
    plt.show()


muj_motor1 = run_single_test_run()
zajimave_otacky = [1000, 2000, 3000, 4000, 5000]
efficiency, power = cycle_through_RPMs(muj_motor1, muj_motor1.points[0], zajimave_otacky, tolerance=1e-3)

plt.plot(zajimave_otacky, efficiency, marker='o', label='Thermal Efficiency (%)')
plt.plot(zajimave_otacky, power, marker='s', label='Power (kW)')
plt.xlabel('Engine Speed (RPM)')
plt.ylabel('Performance')
plt.legend()
plt.show()
"""