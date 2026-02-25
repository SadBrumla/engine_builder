import numpy as np
from dataclasses import dataclass
import math
import logging
from abc import ABC, abstractmethod

# ... (Logging and CoolProp imports remain the same) ...
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import CoolProp.CoolProp as CP
except ImportError:
    CP = None

# -------------------------
# --- FLUID
# -------------------------
@dataclass
class Fluid:
    name: str
    R: float = 287.058   # J/kg*K (Air default)
    cp: float = 1005.0   # J/kg*K (Air default)

    def __post_init__(self):
        if CP:
            try:
                M = CP.PropsSI("M", self.name, "T", 300, "p", 101325, self.name)
                self.R = 8.314462618 / M
                self.cp = CP.PropsSI("Cpmass", "T", 300, "p", 101325, self.name)
            except Exception:
                pass
        
        self.cv = self.cp - self.R
        self.kappa = self.cp / self.cv 

# -------------------------
# --- STATEPOINT
# -------------------------
class StatePoint:
    def __init__(self, fluid: Fluid, id: int, **props):
        self.fluid = fluid
        self.id = id
        self.props = {"m": 1.0} 
        self.update_state(**props)

    def update_state(self, **props):
        R = self.fluid.R

        # 1. Merge inputs
        p = float(props["p"]) if "p" in props else self.props.get("p")
        T = float(props["T"]) if "T" in props else self.props.get("T")
        # Mass: Prefer input, else existing, else default 1.0
        m = float(props["m"]) if "m" in props else self.props.get("m", 1.0)
        
        # v: Check specific volume inputs
        v = float(props["v"]) if "v" in props else self.props.get("v")
        if v is None and "D" in props: 
            v = 1.0 / float(props["D"])
        
        # 2. SOLVE TRIANGLE (p, v, T)
        if p is not None and v is not None:
            T = (p * v) / R
        elif p is not None and T is not None:
            v = (R * T) / p
        elif v is not None and T is not None:
            p = (R * T) / v

        # 3. Handle Total Volume (V) to Mass (m) reconciliation
        # If V is provided, and we know v, we recalculate m
        if "V" in props and v is not None:
            V_input = float(props["V"])
            if v > 0: m = V_input / v

        # 4. Save
        self.props["p"] = p
        self.props["T"] = T
        self.props["v"] = v
        self.props["m"] = m
        self.props["D"] = 1.0 / v if (v and v > 0) else 0.0
        self.props["V"] = v * m if (v and m) else 0.0

        # 5. Energy
        if T is not None:
            self.props["u"] = self.fluid.cv * T
            self.props["h"] = self.fluid.cp * T
            self.props["s"] = (self.fluid.cp * math.log(T) - self.fluid.R * math.log(p)) if (p and p > 0) else 0.0

    def __repr__(self):
        p_val = self.props.get('p')
        T_val = self.props.get('T')
        return (f"Pt {self.id}: "
                f"P={p_val/1e5:.3f} bar | " if p_val else "P=None | "
                f"T={T_val:.1f} K | " if T_val else "T=None | "
                f"m={self.props['m']:.4f} kg")

# -------------------------
# --- PROCESS (Base)
# -------------------------
class Process(ABC):
    def __init__(self, name, start_point: StatePoint, target_type=None, target_val=None, 
                 end_point=None, id_end=None):
        self.name = name
        self.start = start_point
        self.fluid = start_point.fluid
        self.target_type = target_type
        self.target_val = float(target_val) if target_val is not None else None

        if self.start.props.get("T") is None:
            raise ValueError(f"Process '{name}' start point has undefined Temperature.")

        if end_point:
            self.end = end_point
        elif id_end is not None and self.target_type is not None:
            self.end = self.resolve_end_state(id_end)
            self.end.update_state(m=self.start.props["m"])
        else:
            raise ValueError(f"{name}: Requires either end_point OR (id_end + targets)")

        # Init arrays
        self.path_p, self.path_v = np.array([]), np.array([])
        
        # Build path and energy
        self.generate_path()
        self.w, self.w_t, self.q = self.calc_specific_energy()
        self.W, self.W_t, self.Q = self.calc_total_energy()

    # --- NEW METHOD TO FIX ARRAYS ---
    def update_mass(self, new_mass: float):
        """
        Updates the mass of the start/end points and REGENERATES 
        the extensive path arrays (path_V) and Total Energy (W, Q).
        """
        # 1. Update Points
        self.start.update_state(m=new_mass)
        self.end.update_state(m=new_mass)
        
        # 2. Regenerate Path (This updates path_V using the new mass)
        self.generate_path()
        
        # 3. Recalculate Total Energy (This updates W, Q using new mass)
        self.W, self.W_t, self.Q = self.calc_total_energy()

    @abstractmethod
    def resolve_end_state(self, new_id: int) -> StatePoint: pass
        
    @abstractmethod
    def _generate_pv_path(self, steps): pass

    def generate_path(self, steps=50):
        self._generate_pv_path(steps)
        
        if len(self.path_p) > 0:
            self.path_t = (self.path_p * self.path_v) / self.fluid.R
            safe_t = np.maximum(self.path_t, 1e-9)
            safe_p = np.maximum(self.path_p, 1e-9)
            self.path_s = (self.fluid.cp * np.log(safe_t)) - (self.fluid.R * np.log(safe_p))
            
            # This line now uses the CURRENT mass of the start point
            self.path_V = self.path_v * self.start.props["m"]
        else:
            self.path_t, self.path_s, self.path_V = [], [], []

    def calc_specific_energy(self):
        if self.name[-4:] == "skip":  # Skip energy calc if process name ends with "skip"
            return 0.0, 0.0, 0.0        
        w_spec = np.trapezoid(self.path_p, self.path_v)
        wt_spec = -np.trapezoid(self.path_v, self.path_p)
        q_spec = np.trapezoid(self.path_t, self.path_s)
        return w_spec, wt_spec, q_spec
        
    def calc_total_energy(self):
        m = self.start.props["m"]
        return self.w * m, self.w_t * m, self.q * m

    def __repr__(self):
        return f"[{self.name}] {self.start.id}->{self.end.id}: W={self.W:.1f} J, Q={self.Q:.1f} J"

# ... (IsentropicProcess, IsochoricProcess, IsobaricProcess remain exactly the same) ...
class IsentropicProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        kappa = self.fluid.kappa
        T1 = self.start.props["T"]
        if self.target_type == "v":
            v1, v2 = self.start.props["v"], self.target_val
            T2 = T1 * ((v1 / v2) ** (kappa - 1))
            return StatePoint(self.fluid, new_id, v=v2, T=T2)
        elif self.target_type == "p":
            p1, p2 = self.start.props["p"], self.target_val
            T2 = T1 * ((p2 / p1) ** ((kappa - 1) / kappa))
            return StatePoint(self.fluid, new_id, p=p2, T=T2)
        raise ValueError("Isentropic target must be 'v' or 'p'")

    def _generate_pv_path(self, steps):
        k = self.fluid.kappa
        v_start, v_end = self.start.props["v"], self.end.props["v"]
        self.path_v = np.geomspace(v_start, v_end, steps)
        const = self.start.props["p"] * (v_start ** k)
        self.path_p = const / (self.path_v ** k)

class IsochoricProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        v1 = self.start.props["v"]
        if self.target_type == "T": return StatePoint(self.fluid, new_id, v=v1, T=self.target_val)
        elif self.target_type == "p":
            T2 = self.start.props["T"] * (self.target_val / self.start.props["p"])
            return StatePoint(self.fluid, new_id, v=v1, T=T2)
        raise ValueError("Isochoric target must be T or p")

    def _generate_pv_path(self, steps):
        self.path_v = np.full(steps, self.start.props["v"])
        self.path_p = np.linspace(self.start.props["p"], self.end.props["p"], steps)

class IsobaricProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        p1 = self.start.props["p"]
        if self.target_type == "T": return StatePoint(self.fluid, new_id, p=p1, T=self.target_val)
        elif self.target_type == "v": return StatePoint(self.fluid, new_id, p=p1, v=self.target_val)
        raise ValueError("Isobaric target must be T or v")

    def _generate_pv_path(self, steps):
        self.path_p = np.full(steps, self.start.props["p"])
        self.path_v = np.linspace(self.start.props["v"], self.end.props["v"], steps)


class IsothermalProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        T1 = self.start.props["T"]
        p1 = self.start.props["p"]
        v1 = self.start.props["v"]
        
        if self.target_type == "v":
            v2 = self.target_val
            p2 = p1 * (v1 / v2)
            return StatePoint(self.fluid, new_id, v=v2, T=T1)
        elif self.target_type == "p":
            p2 = self.target_val
            v2 = v1 * (p1 / p2)
            return StatePoint(self.fluid, new_id, p=p2, T=T1)
        raise ValueError("Isothermal target must be 'v' or 'p'")

    def _generate_pv_path(self, steps):
        v_start, v_end = self.start.props["v"], self.end.props["v"]
        self.path_v = np.geomspace(v_start, v_end, steps)
        const = self.start.props["p"] * v_start
        self.path_p = const / self.path_v

# ... (Fluid, StatePoint, Process, IsentropicProcess, IsochoricProcess, IsobaricProcess classes remain the same) ...
'''
# -------------------------
# --- SIMULATION COMPONENTS
# -------------------------

@dataclass
class Geometry:
    bore: float
    stroke: float
    con_rod: float
    compression_ratio: float
    cylinders: int = 1

    def volume_disp(self): return (math.pi / 4.0) * (self.bore ** 2) * self.stroke
    def volume_clearance(self): return self.volume_disp() / (self.compression_ratio - 1)
    def volume_total(self): return self.volume_disp() + self.volume_clearance()

class Cylinder:
    def __init__(self, name: str, compression_ratio, pressure_ratio, cutoff_ratio):
        self.name = name
        self.cr = compression_ratio
        self.pr = pressure_ratio
        self.cutoff = cutoff_ratio
        self.points = {}
        self.processes = []
        
        # Energy Totals (Upper Case = Total Energy in Joules)
        self.W = 0.0       # Net Work Output
        self.Q_in = 0.0    # Total Heat Added
        self.Q_out = 0.0   # Total Heat Rejected

    def simulate(self, geometry: Geometry, start_point: StatePoint):
        # Reset totals
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0

        # 1. INITIALIZE
        V_bdc = geometry.volume_total()
        start_point.update_state(V=V_bdc)
        
        self.points[start_point.id] = start_point
        id_s = start_point.id

        # 2. RUN PROCESSES (Ideal Dual Cycle)
        # 1->2 Compression
        v2 = start_point.props["v"] / self.cr
        p1 = IsentropicProcess("Compression", start_point, "v", v2, id_end=id_s+1)

        # 2->3 Combustion (Isochoric)
        p3_target = p1.end.props["p"] * self.pr
        p2 = IsochoricProcess("Combustion(V)", p1.end, "p", p3_target, id_end=id_s+2)

        # 3->4 Combustion (Isobaric)
        v4_target = p2.end.props["v"] * self.cutoff
        p3 = IsobaricProcess("Combustion(P)", p2.end, "v", v4_target, id_end=id_s+3)

        # 4->5 Expansion
        p4 = IsentropicProcess("Expansion", p3.end, "v", start_point.props["v"], id_end=id_s+4)

        # 5->1 Exhaust
        p5 = IsochoricProcess("Exhaust", p4.end, end_point=start_point)

        self.processes = [p1, p2, p3, p4, p5]
        
        # 3. SUMMARIZE (Using Upper Case Variables for Totals)
        for p in self.processes:
            self.points[p.end.id] = p.end
            
            # Net Work (Total J)
            self.W += p.W
            
            # Heat Balance (Total J)
            if p.Q > 0:
                self.Q_in += p.Q
            else:
                self.Q_out += abs(p.Q)

    @property
    def thermal_efficiency(self):
        if self.Q_in == 0: return 0.0
        return self.W / self.Q_in

    @property
    def points_list(self): return list(self.points.values())

def write_report(cylinder, filename="engine_report.txt"):
    """
    Exports simulation results to a formatted text file.
    """
    with open(filename, "w", encoding="utf-8") as f:
        # --- HEADER ---
        f.write(f"{'='*70}\n")
        f.write(f"       SIMULATION REPORT: {cylinder.name}\n")
        f.write(f"{'='*70}\n\n")

        # --- 1. CYCLE PERFORMANCE ---
        f.write(f"--- CYCLE PERFORMANCE ---\n")
        f.write(f"Total Heat Added (Qin):     {cylinder.Q_in:10.2f} J\n")
        f.write(f"Total Heat Rejected (Qout): {cylinder.Q_out:10.2f} J\n")
        f.write(f"Net Work Output (Wnet):     {cylinder.W:10.2f} J\n")
        f.write(f"Thermal Efficiency:         {cylinder.thermal_efficiency * 100:10.2f} %\n")
        f.write(f"\n")

        # --- 2. STATE POINTS TABLE ---
        f.write(f"--- STATE POINTS ---\n")
        # Define column widths: ID | P[bar] | T[K] | v[m3/kg] | V[L] | m[kg]
        header_pts = (f"{'ID':<3} | {'P [bar]':>10} | {'T [K]':>8} | "
                      f"{'v [m3/kg]':>10} | {'V [L]':>10} | {'m [kg]':>10}")
        f.write(header_pts + "\n")
        f.write("-" * len(header_pts) + "\n")

        # Sort points by ID to ensure order 1->2->3...
        sorted_points = sorted(cylinder.points_list, key=lambda x: x.id)
        
        for pt in sorted_points:
            p_bar = pt.props['p'] / 1e5
            v_liters = pt.props['V'] * 1000
            
            line = (f"{pt.id:<3} | {p_bar:10.3f} | {pt.props['T']:8.1f} | "
                    f"{pt.props['v']:10.4f} | {v_liters:10.4f} | {pt.props['m']:10.5f}")
            f.write(line + "\n")
        f.write("\n")

        # --- 3. PROCESS TABLE ---
        f.write(f"--- PROCESS ENERGY BREAKDOWN ---\n")
        # Columns: Process | w(spec) | W(total) | q(spec) | Q(total)
        header_proc = (f"{'Process Name':<20} | {'w [kJ/kg]':>10} | {'W [J]':>10} | "
                       f"{'q [kJ/kg]':>10} | {'Q [J]':>10}")
        f.write(header_proc + "\n")
        f.write("-" * len(header_proc) + "\n")

        for p in cylinder.processes:
            line = (f"{p.name:<20} | "
                    f"{p.w/1000:10.2f} | {p.W:10.1f} | "
                    f"{p.q/1000:10.2f} | {p.Q:10.1f}")
            f.write(line + "\n")
            
        f.write("-" * len(header_proc) + "\n")
        
        # Totals Row
        w_net_spec = sum(p.w for p in cylinder.processes)
        q_net_spec = sum(p.q for p in cylinder.processes)
        net_Q_total = cylinder.Q_in - cylinder.Q_out
        
        line_total = (f"{'TOTALS':<20} | "
                      f"{w_net_spec/1000:10.2f} | {cylinder.W:10.1f} | "
                      f"{q_net_spec/1000:10.2f} | {net_Q_total:10.1f}")
        f.write(line_total + "\n")
        
    print(f"Successfully wrote report to: {filename}")

if __name__ == "__main__":
    # --- 1. SETUP ---
    air = Fluid('Air')    
    # Engine Geometry
    geo = Geometry(bore=0.1, stroke=0.1, con_rod=0.2, compression_ratio=18.0)
    
    # Initial State (Atmospheric)
    atm = StatePoint(fluid=air, id=1, p=101325, T=300)
    
    # --- 2. SIMULATION ---
    cyl = Cylinder("Diesel Cycle", compression_ratio=18.0, pressure_ratio=1.5, cutoff_ratio=2.0)
    cyl.simulate(geometry=geo, start_point=atm)

    # --- 3. EXPORT TO FILE ---
    # This will create 'diesel_cycle_results.txt' in the same folder
    write_report(cyl, "diesel_cycle_results.txt")
    draw_diagrams(cyl, mode= ['pV', 'pv', 'ts'])
    save_diagrams(cyl, prefix=cyl.name.replace(" ", "_") + "_diagram.png")

'''