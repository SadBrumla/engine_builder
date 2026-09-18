import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from abc import ABC, abstractmethod
import math
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

try:
    import CoolProp.CoolProp as CP
except ImportError:
    CP = None
    logger.info("CoolProp not found. Falling back to Ideal Gas standard properties.")

# ==============================================================================
# 1. CORE PHYSICS & STATE
# ==============================================================================

@dataclass
class Fluid:
    name: str = "Air"
    R: float = 287.058   # Specific gas constant [J/kg*K]
    cp: float = 1005.0   # Specific heat constant pressure [J/kg*K]

    def __post_init__(self):
        if CP:
            try:
                self.R = 8.314462618 / CP.PropsSI('M', self.name, 'T', 300, 'P', 101325, self.name)
                self.cp = CP.PropsSI('Cpmass', 'T', 300, 'P', 101325, self.name)
            except Exception:
                pass
        self.cv = self.cp - self.R
        self.kappa = self.cp / self.cv 

class StatePoint:
    def __init__(self, fluid: Fluid, id_str: str, mass: float = 1.0, **props):
        self.fluid = fluid
        self.id = str(id_str)
        self.mass = mass
        self.props = {}
        self.update_state(**props)

    def update_state(self, **props):
        # Clean out any explicit None values passed by components
        props = {k: v for k, v in props.items() if v is not None}

        # Allow passing Specific Volume (v) or Density (D)
        if 'v' in props:
            props['D'] = 1.0 / props['v'] if props['v'] > 0 else 0.0
            del props['v']
            
        R = self.fluid.R
        try:
            if 'P' in props and 'T' in props:
                P, T = float(props['P']), float(props['T'])
                D = P / (R * T)
            elif 'D' in props and 'T' in props:
                D, T = float(props['D']), float(props['T'])
                P = D * R * T
            elif 'P' in props and 'D' in props:
                P, D = float(props['P']), float(props['D'])
                T = P / (R * D)
            else:
                raise ValueError(f"StatePoint {self.id} requires 2 independent properties.")
        except ZeroDivisionError:
            P, T, D = 0.0, 0.0, 0.0

        self.props['P'] = P
        self.props['T'] = T
        self.props['D'] = D
        self.props['v'] = 1.0 / D if D > 0 else 0.0
        
        # Extensive properties based on mass
        self.props['V_ext'] = self.props['v'] * self.mass
        self.props['H'] = self.fluid.cp * T
        self.props['U'] = self.fluid.cv * T
        
        if P > 0 and T > 0:
            self.props['S'] = self.fluid.cp * math.log(T) - self.fluid.R * math.log(P)
        else:
            self.props['S'] = 0.0

    def __repr__(self):
        return f"Pt {self.id}: P={self.props['P']/1e5:.3f} bar, T={self.props['T']:.1f} K, m={self.mass:.4f} kg"

# ==============================================================================
# 2. THERMODYNAMIC PROCESSES
# ==============================================================================

class Process(ABC):
    def __init__(self, name: str, start_point: StatePoint, end_point: StatePoint = None, 
                 end_id: str = None, target_type: str = None, target_val: float = None,
                 closed_system: bool = True):
        self.name = name
        self.start = start_point
        self.fluid = start_point.fluid
        self.closed_system = closed_system
        self.target_type = target_type
        self.target_val = target_val
        self.is_virtual = False # Use this instead of the "skip" string check for plotting

        if end_point:
            self.end = end_point
        elif end_id:
            self.end = self.resolve_end_state(end_id)
        else:
            raise ValueError(f"Process {name} needs an end_point or targets.")
            
        self.end.mass = self.start.mass

        # Initialize path arrays
        self.path_p, self.path_v, self.path_V_ext, self.path_t, self.path_s = (np.array([]) for _ in range(5))
        
        self.generate_path()
        self.w_spec, self.q_spec = self.calc_specific_energy()
        self.W, self.Q = self.calc_total_energy()

    def update_mass(self, new_mass: float):
        """Re-scales extensive properties and totals based on a new mass."""
        self.start.mass = new_mass
        self.end.mass = new_mass
        self.start.update_state(P=self.start.props['P'], T=self.start.props['T'])
        self.end.update_state(P=self.end.props['P'], T=self.end.props['T'])
        
        self.generate_path()
        self.W, self.Q = self.calc_total_energy()

    def generate_path(self, steps=50):
        self.path_p, self.path_v = self._generate_pv_path(steps)
        if len(self.path_p) > 0:
            self.path_V_ext = self.path_v * self.start.mass
            self.path_t = (self.path_p * self.path_v) / self.fluid.R
            
            safe_t = np.maximum(self.path_t, 1e-9)
            safe_p = np.maximum(self.path_p, 1e-9)
            self.path_s = (self.fluid.cp * np.log(safe_t)) - (self.fluid.R * np.log(safe_p))

    def calc_specific_energy(self):
        if self.is_virtual or len(self.path_p) < 2:
            return 0.0, 0.0
            
        if self.closed_system:
            # Boundary Work: W = Integral(P dV)
            w = np.trapezoid(self.path_p, self.path_v)
            # First Law Closed: Q = dU + W
            q = (self.end.props['U'] - self.start.props['U']) + w
        else:
            # Flow Work: W_flow = -Integral(V dP)
            w = -np.trapezoid(self.path_v, self.path_p)
            # First Law Open: Q = dH + W_flow
            q = (self.end.props['H'] - self.start.props['H']) + w
            
        return float(w), float(q)
        
    def calc_total_energy(self):
        return self.w_spec * self.start.mass, self.q_spec * self.start.mass

    @abstractmethod
    def resolve_end_state(self, new_id: str) -> StatePoint: pass
    @abstractmethod
    def _generate_pv_path(self, steps: int): pass


class IsentropicProcess(Process):
    def resolve_end_state(self, new_id: str) -> StatePoint:
        k, T1 = self.fluid.kappa, self.start.props['T']
        if self.target_type == 'v':
            v1, v2 = self.start.props['v'], self.target_val
            T2 = T1 * ((v1 / v2) ** (k - 1))
            return StatePoint(self.fluid, new_id, P=None, T=T2, v=v2)
        elif self.target_type == 'P':
            p1, p2 = self.start.props['P'], self.target_val
            T2 = T1 * ((p2 / p1) ** ((k - 1) / k))
            return StatePoint(self.fluid, new_id, P=p2, T=T2)
        raise ValueError("Isentropic target must be 'v' or 'P'")

    def _generate_pv_path(self, steps):
        v_start, v_end = self.start.props['v'], self.end.props['v']
        v_arr = np.geomspace(v_start, v_end, steps)
        const = self.start.props['P'] * (v_start ** self.fluid.kappa)
        p_arr = const / (v_arr ** self.fluid.kappa)
        return p_arr, v_arr

class IsochoricProcess(Process):
    def resolve_end_state(self, new_id: str) -> StatePoint:
        v1 = self.start.props['v']
        if self.target_type == 'T': return StatePoint(self.fluid, new_id, P=None, T=self.target_val, v=v1)
        elif self.target_type == 'P':
            T2 = self.start.props['T'] * (self.target_val / self.start.props['P'])
            return StatePoint(self.fluid, new_id, P=self.target_val, T=T2, v=v1)
        raise ValueError("Isochoric target must be 'T' or 'P'")

    def _generate_pv_path(self, steps):
        v_arr = np.full(steps, self.start.props['v'])
        p_arr = np.linspace(self.start.props['P'], self.end.props['P'], steps)
        return p_arr, v_arr

class IsobaricProcess(Process):
    def resolve_end_state(self, new_id: str) -> StatePoint:
        p1 = self.start.props['P']
        if self.target_type == 'T': return StatePoint(self.fluid, new_id, P=p1, T=self.target_val)
        elif self.target_type == 'v': return StatePoint(self.fluid, new_id, P=p1, T=None, v=self.target_val)
        raise ValueError("Isobaric target must be 'T' or 'v'")

    def _generate_pv_path(self, steps):
        p_arr = np.full(steps, self.start.props['P'])
        v_arr = np.linspace(self.start.props['v'], self.end.props['v'], steps)
        return p_arr, v_arr

# ==============================================================================
# 3. COMPONENT & ENGINE ARCHITECTURE
# ==============================================================================

@dataclass
class Geometry:
    bore: float
    stroke: float
    con_rod: float
    compression_ratio: float
    cylinders: int = 1

    def disp_per_cyl(self): return (math.pi / 4.0) * (self.bore ** 2) * self.stroke
    def disp_total(self): return self.disp_per_cyl() * self.cylinders 
    def clearence_per_cyl(self): return self.disp_per_cyl() / (self.compression_ratio - 1)
    def volume_per_cyl(self): return self.disp_per_cyl() + self.clearence_per_cyl()
    def volume_total(self): return self.volume_per_cyl() * self.cylinders

class Component(ABC):
    def __init__(self, name: str):
        self.name = name
        self.points = {}
        self.processes = []
        self.W = 0.0       
        self.Q_in = 0.0    
        self.Q_out = 0.0   

    @abstractmethod
    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        pass

    def scale_to_mass(self, mass: float):
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        for p in self.processes:
            p.update_mass(mass)
            self.W += p.W
            if p.Q > 0: self.Q_in += p.Q
            else: self.Q_out += abs(p.Q)


class Compressor(Component):
    def __init__(self, name: str, pressure_ratio: float):
        super().__init__(name)
        self.pressure_ratio = pressure_ratio

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        p2_target = start_point.props["P"] * self.pressure_ratio
        
        self.compression = IsentropicProcess("Isentropic Compression", start_point=start_point, 
                                             target_type="P", target_val=p2_target, 
                                             end_id=start_point.id + "_comp", closed_system=False)
        self.processes = [self.compression]
        self.points[start_point.id] = start_point
        self.points[self.compression.end.id] = self.compression.end
        return self.compression.end

class Intercooler(Component):
    def __init__(self, name: str, target_T: float):
        super().__init__(name)
        self.target_T = target_T

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        self.cooling = IsobaricProcess("Isobaric Cooling", start_point=start_point,
                                       target_type="T", target_val=self.target_T,
                                       end_id=start_point.id + "_ic", closed_system=False)
        self.processes = [self.cooling]
        self.points[start_point.id] = start_point
        self.points[self.cooling.end.id] = self.cooling.end
        return self.cooling.end


class Cylinder(Component):
    def __init__(self, name: str, geometry: Geometry, pressure_ratio: float, cutoff_ratio: float):
        super().__init__(name)
        self.geo = geometry
        self.pr = pressure_ratio
        self.cutoff = cutoff_ratio

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # 1. Compression
        v2 = start_point.props["v"] / self.geo.compression_ratio
        p1 = IsentropicProcess("Compression", start_point, target_type="v", target_val=v2, 
                               end_id="cyl_2", closed_system=True)
        # 2. Combustion (V)
        p3_target = p1.end.props["P"] * self.pr
        p2 = IsochoricProcess("Combustion(V)", p1.end, target_type="P", target_val=p3_target, 
                              end_id="cyl_3", closed_system=True)
        # 3. Combustion (P)
        v4_target = p2.end.props["v"] * self.cutoff
        p3 = IsobaricProcess("Combustion(P)", p2.end, target_type="v", target_val=v4_target, 
                             end_id="cyl_4", closed_system=True)
        # 4. Expansion (Expand back to BDC volume, which is specific volume of start_point)
        p4 = IsentropicProcess("Expansion", p3.end, target_type="v", target_val=start_point.props["v"], 
                               end_id="cyl_5", closed_system=True)

        self.processes = [p1, p2, p3, p4]
        self.points[start_point.id] = start_point
        for p in self.processes: self.points[p.end.id] = p.end
        return p4.end

class Turbine(Component):
    def __init__(self, name: str, p_manifold: float, p_out: float):
        super().__init__(name)
        self.p_manifold = p_manifold
        self.p_out = p_out
    
    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # Blowdown models the gas venting to manifold pressure
        self.blowdown = IsochoricProcess("Exhaust Blowdown", start_point=start_point,
                                         target_type="P", target_val=self.p_manifold,
                                         end_id="turb_in", closed_system=True)
        self.blowdown.is_virtual = True # Hide from standard PV diagram
        
        # Turbine expands the manifold gas to ambient
        self.expansion = IsentropicProcess("Turbine Expansion", start_point=self.blowdown.end,
                                           target_type="P", target_val=self.p_out,
                                           end_id="turb_out", closed_system=False)
        
        self.processes = [self.blowdown, self.expansion]
        self.points[start_point.id] = start_point
        self.points[self.blowdown.end.id] = self.blowdown.end
        self.points[self.expansion.end.id] = self.expansion.end
        return self.expansion.end


class Engine:
    def __init__(self, name: str, geometry: Geometry, components: list):
        self.name = name
        self.geometry = geometry
        self.components = components
        self.W = 0.0
        self.Q_in = 0.0
        self.Q_out = 0.0

    def simulate(self, rpm: float, start_point: StatePoint):
        self.rpm = rpm
        
        # --- PHASE 1: Specific Path (1 kg) ---
        current_state = start_point
        cylinder_intake_state = start_point 

        for comp in self.components:
            if isinstance(comp, Cylinder):
                cylinder_intake_state = current_state
            current_state = comp.simulate_specific(current_state)

        # --- PHASE 2: True Mass Calculation ---
        # The cylinder fills at BDC. V_total = V_disp + V_clearance.
        intake_density = cylinder_intake_state.props["D"]
        if intake_density <= 0: intake_density = 1.225
            
        # Mass per single cylinder
        mass_per_cyl = self.geometry.volume_per_cyl() * intake_density
        # Mass for the whole engine passing through open systems
        total_engine_mass = mass_per_cyl * self.geometry.cylinders

        # --- PHASE 3: Scale Everything ---
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        
        for comp in self.components:
            # Cylinder processes its own mass. Turbos process all mass.
            if isinstance(comp, Cylinder):
                comp.scale_to_mass(mass_per_cyl)
                self.W += (comp.W * self.geometry.cylinders)
                self.Q_in += (comp.Q_in * self.geometry.cylinders)
                self.Q_out += (comp.Q_out * self.geometry.cylinders)
            else:
                comp.scale_to_mass(total_engine_mass)
                self.W += comp.W
                self.Q_in += comp.Q_in
                self.Q_out += comp.Q_out

        # Calculate Engineering Metrics
        cycles_per_sec = self.rpm / 120.0 # 4-stroke
        self.power_kw = (self.W * cycles_per_sec) / 1000.0
        self.mep_bar = (self.W / self.geometry.disp_total()) / 1e5

    @property
    def points(self):
        all_points = {}
        for c in self.components: all_points.update(c.points)
        return all_points

    @property
    def processes(self):
        all_procs = []
        for c in self.components: all_procs.extend(c.processes)
        return all_procs
    
    @property
    def thermal_efficiency(self):
        return self.W / self.Q_in if self.Q_in > 0 else 0


class CyclePlotter:
    def __init__(self, engine: Engine):
        self.eng = engine
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    def plot(self, mode=['pv', 'pV', 'ts'], show=True):
        if isinstance(mode, str): mode = [mode]
        fig, axes = plt.subplots(1, len(mode), figsize=(6 * len(mode), 5))
        if len(mode) == 1: axes = [axes]
        
        for ax, m in zip(axes, mode):
            xk, yk = ('v', 'P') if m=='pv' else ('V_ext', 'P') if m=='pV' else ('S', 'T')
            x_attr = 'path_v' if m=='pv' else 'path_V_ext' if m=='pV' else 'path_s'
            y_attr = 'path_p' if m in ['pv', 'pV'] else 'path_t'
            
            unit = "m3/kg" if xk == 'v' else "m3" if xk == 'V_ext' else "J/kg*K"
            ax.set_title(f"{yk}-{xk} Diagram")
            ax.set_xlabel(f"{xk} [{unit}]")
            ax.set_ylabel(f"{yk} [Pa]" if yk == 'P' else f"{yk} [K]")
            
            for idx, p in enumerate(self.eng.processes):
                if p.is_virtual: continue
                col = self.colors[idx % len(self.colors)]
                # Add Legend Label only once per process name
                label = p.name if not any(l.get_label() == p.name for l in ax.lines) else None
                ax.plot(getattr(p, x_attr), getattr(p, y_attr), color=col, lw=2, label=label)
                
            for pt in self.eng.points.values():
                ax.plot(pt.props[xk], pt.props[yk], 'ko', markersize=4)
                ax.text(pt.props[xk], pt.props[yk], f" {pt.id}", color='black', fontsize=9, va='bottom')
            
            ax.legend(fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.6)
                
        plt.tight_layout()
        if show: plt.show()

def print_engine_report(eng: Engine):
    print("="*60)
    print(f"ENGINE REPORT: {eng.name}")
    print("="*60)
    print(f"Total Displacement:  {eng.geometry.disp_total()*1000:.2f} L")
    print(f"Trapped Mass:        {list(eng.points.values())[0].mass*1000:.2f} g/cyl")
    print(f"Power Output:        {eng.power_kw:.1f} kW @ {eng.rpm} RPM")
    print(f"Mean Eff. Pressure:  {eng.mep_bar:.2f} Bar")
    print(f"Thermal Efficiency:  {eng.thermal_efficiency*100:.1f} %")
    print("="*60)


if __name__ == "__main__":
    air = Fluid('Air')    
    # 1. Start State
    atm = StatePoint(fluid=air, id_str="1", P=101325, T=300)
    
    # 2. Hardware (2.0L 4-Cylinder, CR 10:1)
    geo = Geometry(bore=0.086, stroke=0.086, con_rod=0.15, compression_ratio=10.0, cylinders=4)
    
    # 3. Setup Components
    comp = Compressor("Supercharger", pressure_ratio=1.5)
    ic = Intercooler("Intercooler", target_T=320)
    cyl = Cylinder("Main Cycle", geometry=geo, pressure_ratio=1.5, cutoff_ratio=1.5)
    turb = Turbine("Turbine", p_manifold=130000, p_out=101325)
    
    # 4. Engine Manager
    engine = Engine("Supercharged Inline-4", geometry=geo, components=[comp, ic, cyl, turb])
    
    # 5. Run & Display
    engine.simulate(rpm=4000, start_point=atm)
    print_engine_report(engine)
    
    plotter = CyclePlotter(engine)
    plotter.plot()