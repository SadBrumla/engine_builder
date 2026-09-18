import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from abc import ABC, abstractmethod
import math
import os
import logging
from thermodynamics import *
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