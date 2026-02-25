from tracemalloc import start
import math
from dataclasses import dataclass
from thermodynamics_test import *
from reports import *
# from abc import ABC, abstractmethod


@dataclass
class Geometry:
    bore: float
    stroke: float
    con_rod: float
    compression_ratio: float
    cylinders: int = 1

    def disp_per_cyl(self):
        return (math.pi / 4.0) * (self.bore ** 2) * self.stroke
    
    def disp_total(self):
        return self.disp_per_cyl() * self.cylinders 
    
    def clearence_per_cyl(self):
        return self.disp_per_cyl() / (self.compression_ratio - 1)
    
    def clearence_total(self):
        return self.clearence_per_cyl() * self.cylinders

    def volume_per_cyl(self):
        return self.disp_per_cyl() + self.clearence_per_cyl()

    def volume_total(self):
        return self.volume_per_cyl() * self.cylinders

                
class Component(ABC):
    def __init__(self, name: str):
        self.name = name
        self.points = {}
        self.processes = []
        # Use Upper Case for Total Energy (J) to match your reporting standard
        self.W = 0.0       # Net Work
        self.Q_in = 0.0    # Total Heat Added
        self.Q_out = 0.0   # Total Heat Rejected

    def thermodynamic_balance(self, processes: list):   
        # Reset totals
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        
        for p in processes:
            # Sum Total Work (J)
            self.W += p.W
            
            # Sum Total Heat (J)
            if p.Q > 0:
                self.Q_in += p.Q
            else:
                self.Q_out += abs(p.Q)

    @property
    def points_list(self): return list(self.points.values())
    
    @property
    def thermal_efficiency(self):
        if self.Q_in == 0: return 0.0
        return self.W / self.Q_in

# -------------------------
# --- CYLINDER CLASS
# -------------------------
class Cylinder(Component):
    def __init__(self, name: str, compression_ratio: float, pressure_ratio: float, cutoff_ratio: float):
        super().__init__(name)
        self.compression_ratio = compression_ratio
        self.pressure_ratio = pressure_ratio
        self.cutoff_ratio = cutoff_ratio

    def simulate(self, geometry: Geometry, rpm: float, start_point: StatePoint):
        # 1. ROBUST INITIALIZATION (Fixes the T=None bug)
        # Use geometry to set total volume, letting StatePoint handle m, v, T calc
        V_bdc = geometry.volume_total()
        start_point.update_state(V=V_bdc)
        id_start = int(start_point.id)

        # 2. RUN PROCESSES (Ideal Dual Cycle)
        
        # 1-2 Compression
        v2_target = start_point.props["v"] / self.compression_ratio
        self.compression = IsentropicProcess("Isentropic Compression",
                                             start_point=start_point,
                                             target_type="v",
                                             target_val=v2_target,
                                             id_end=id_start+1)
                                             
        # 2-3 Combustion (Isochoric Heat Addition)
        p3_target = self.compression.end.props["p"] * self.pressure_ratio
        self.combustion1 = IsochoricProcess("Isochoric Combustion",
                                            start_point=self.compression.end,
                                            target_type="p",
                                            target_val=p3_target,
                                            id_end=self.compression.end.id+1)
                                            
        # 3-4 Combustion (Isobaric Heat Addition)
        v4_target = self.combustion1.end.props["v"] * self.cutoff_ratio
        self.combustion2 = IsobaricProcess("Isobaric Combustion",
                                           start_point=self.combustion1.end,
                                           target_type="v",
                                           target_val=v4_target,
                                           id_end=self.combustion1.end.id+1)
                                           
        # 4-5 Expansion
        self.expansion = IsentropicProcess("Isentropic Expansion",
                                           start_point=self.combustion2.end,
                                           target_type="v",
                                           target_val=start_point.props["v"],
                                           id_end=self.combustion2.end.id+1)
                                           
        # 5-1 Exhaust (Isochoric Heat Rejection)
        self.exhaust = IsochoricProcess("Isochoric Exhaust",
                                        start_point=self.expansion.end,
                                        end_point=start_point)
        
        self.processes = [self.compression, self.combustion1, self.combustion2, self.expansion, self.exhaust]
        
        # 3. COLLECT POINTS
        self.points[start_point.id] = start_point
        for p in self.processes:
            self.points[p.end.id] = p.end

        # 4. CALCULATE ENERGY BALANCE
        # This calls the method in Component base class
        super().thermodynamic_balance(self.processes)
        
class Compressor(Component):
    def __init__(self, name: str, pressure_ratio: float, type = "Supercharger"):
        super().__init__(name)
        self.pressure_ratio = pressure_ratio
        self.type = type

    def simulate(self, start_point: StatePoint, mass_flow_rate: float):
         
        # 1. Isentropic Compression
        v2_target = start_point.props["v"] / self.pressure_ratio
        self.compression = IsentropicProcess("Isentropic Compression",
                                             start_point=start_point,
                                             target_type="v",
                                             target_val=v2_target,
                                             id_end=int(start_point.id)+1) 
        
        self.processes = [self.compression]

        # 2. COLLECT POINTS
        self.points[start_point.id] = start_point
        for p in self.processes: # there is only one process
            self.points[p.end.id] = p.end

        
        # 3. CALCULATE ENERGY BALANCE
        super().thermodynamic_balance(self.processes)


# -------------------------
#  ENGINE
# -------------------------

class Engine:
    def __init__(self, name: str, geometry: Geometry, components: list):
        self.name = name
        self.geometry = geometry
        self.components = components
        self.points = {}
        self.processes = []
        self.W = 0.0                    # Total Work Output [J]
        self.Q_in = 0.0                 # Total Heat Added [J]
        self.Q_out = 0.0                # Total Heat Rejected [J]

    def simulate(self, rpm: float, start_point: StatePoint):
        mass_flow_rate = (self.geometry.disp_total() * rpm / 60)  # m3/s
        for comp in self.components:
            if isinstance(comp, Compressor):
                comp.simulate(self.geometry, rpm, start_point)
                

        for comp in self.components:
            comp = self.components[type(Compressor)]
            # Collect points and processes
            self.points.update(comp.points)
            self.processes.extend(comp.processes)
            # Update totals
            self.W += comp.W
            self.Q_in += comp.Q_in
            self.Q_out += comp.Q_out

    def report(self):
        print(f"Engine Simulation Report")
        print("="*50)
        print(f"Engine Name: {self.name}")
        print("="*50)
        print(f"Displacement per Cylinder: {self.geometry.disp_per_cyl():.4f} m3")
        print(f"Total Displacement: {self.geometry.disp_total():.4f} m3")
        print(f"Compression Ratio: {self.geometry.compression_ratio:.2f}")
        print(f"Total Cylinders: {self.geometry.cylinders}")
        print("="*50)
        print(f"Total Work Output: {self.W:.2f} J")
        print(f"Total Heat Added: {self.Q_in:.2f} J")
        print(f"Total Heat Rejected: {self.Q_out:.2f} J")
        print(f"Thermal Efficiency: {self.W / self.Q_in * 100:.2f} %")
        print("="*50)

        for comp in self.components:
            write_report(comp, comp.name +"_engine_report.txt")
            save_diagrams(comp, mode= ['pV', 'pv', 'ts'], prefix=comp.name +"_cycle")

        save_diagrams(self.components, mode= ['pv', 'ts'], prefix="whole_cycle")
        
        

#test
cr=7.0
rpm = 3000
air = Fluid('Air')    
atmosphere = StatePoint(id=1, fluid=air, p=101325, T=300)
geo = Geometry(bore=0.1, stroke=0.1, con_rod=0.2, compression_ratio=cr, cylinders=4)
compressor = Compressor("Supercharger", pressure_ratio=2)
cylinder = Cylinder("Cylinder", compression_ratio=cr,pressure_ratio=2, cutoff_ratio=2)
engine = Engine("Supercharged Engine", geometry=geo, components=[compressor, cylinder])
engine.simulate(rpm=rpm, start_point=atmosphere)
engine.report()





