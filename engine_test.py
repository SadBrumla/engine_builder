from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from thermodynamics_test import * # Assuming your basic classes are here
from reports import * # Assuming your reporting functions are here

@dataclass
class Geometry:
    bore: float
    stroke: float
    con_rod: float
    compression_ratio: float
    cylinders: int = 1

    def disp_total(self):
        return (math.pi / 4.0) * (self.bore ** 2) * self.stroke * self.cylinders 
    
    def clearence_total(self):
        return  self.disp_total() / (self.compression_ratio - 1)

    def volume_total(self):
        return self.disp_total() + self.clearence_total()

# -------------------------
# --- COMPONENT (Abstract Base)
# -------------------------
class Component(ABC):
    def __init__(self, name: str):
        self.name = name
        self.points = {}      # Dictionary mapping point ID -> StatePoint
        self.processes = []   # List of Process objects
        
        # Energy Totals (Joules per cycle) - Populated after mass is known
        self.W = 0.0       
        self.Q_in = 0.0    
        self.Q_out = 0.0   

    @abstractmethod
    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        """
        Calculates the thermodynamic path per kg (specific energy).
        Returns the output StatePoint for the next component.
        """
        pass

    def scale_to_mass(self, mass: float):
        """
        Converts specific energy (J/kg) to Total Energy (J) based on system mass.
        """
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        
        for p in self.processes:
            # 1. Update the process end state mass (for plotting P-V correctly)
            p.start.props['m'] = mass
            p.end.props['m'] = mass
            p.start.update_state() # Recalculate extensive V based on new m
            p.end.update_state()
            p.generate_path()
            
            # 2. Recalculate Energy totals in the process
            p.calc_total_energy() # Ensure your Process class has this update method
            
            # 3. Aggregate Component Totals
            self.W += p.W
            if p.Q > 0:
                self.Q_in += p.Q
            else:
                self.Q_out += abs(p.Q)


# -------------------------
# --- COMPRESSOR
# -------------------------
class Compressor(Component):
    def __init__(self, name: str, pressure_ratio: float):
        super().__init__(name)
        self.pressure_ratio = pressure_ratio

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # 1. Calculate Target (Specific Basis)
        p2_target = start_point.props["p"] * self.pressure_ratio
        
        # 2. Process
        self.compression = IsentropicProcess("Isentropic compression", 
                                             start_point=start_point, 
                                             target_type="p", 
                                             target_val=p2_target, 
                                             id_end=start_point.id + 1)
        
        self.processes = [self.compression]
        
        # 3. Store Points
        self.points[start_point.id] = start_point
        self.points[self.compression.end.id] = self.compression.end
        
        return self.compression.end


# -------------------------
# --- INTERCOOLER
# -------------------------
class Intercooler(Component):
    def __init__(self, name: str, delta_T: float):
        super().__init__(name)
        self.delta_T = delta_T

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # 1. Calculate target value
        T2 = start_point.props["T"] - self.delta_T 
        
        # 2. Process
        self.cooling = IsobaricProcess("Isobaric cooling",
                                       start_point=start_point,
                                       target_type="T",
                                       target_val=T2,
                                       id_end=start_point.id + 1)
        
        self.processes = [self.cooling]
        
        # 3. Store points
        self.points[start_point.id] = start_point
        self.points[self.cooling.end.id] = self.cooling.end

        return self.cooling.end

# -------------------------
# --- CYLINDER
# -------------------------
class Cylinder(Component):
    def __init__(self, name: str, compression_ratio: float, pressure_ratio: float, cutoff_ratio: float):
        super().__init__(name)
        self.cr = compression_ratio
        self.pr = pressure_ratio
        self.cutoff = cutoff_ratio

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # 1. Compression
        v2 = start_point.props["v"] / self.cr
        p1 = IsentropicProcess("Compression", start_point, "v", v2, id_end=start_point.id+1)

        # 2. Combustion (V)
        p3_target = p1.end.props["p"] * self.pr
        p2 = IsochoricProcess("Combustion(V)", p1.end, "p", p3_target, id_end=start_point.id+2)

        # 3. Combustion (P)
        v4_target = p2.end.props["v"] * self.cutoff
        p3 = IsobaricProcess("Combustion(P)", p2.end, "v", v4_target, id_end=start_point.id+3)

        # 4. Expansion
        p4 = IsentropicProcess("Expansion", p3.end, "v", start_point.props["v"], id_end=start_point.id+4)

        # 5. Exhaust
        p5 = IsochoricProcess("Exhaust - skip", p4.end, end_point=start_point)

        self.processes = [p1, p2, p3, p4, p5]
        
        # Store Points
        self.points[start_point.id] = start_point
        for p in self.processes:
            self.points[p.end.id] = p.end
            
        return p4.end

# -------------------------
# --- TURBINE 
# -------------------------
class Turbine(Component):
    def __init__(self, name: str, p_out: float, p_manifold_initial: float):
        """
        p_manifold_initial: The inital guess of manifold pressure before balancing
        p_out: The final ambient/tailpipe pressure.
        """
        super().__init__(name)
        self.p_manifold = p_manifold_initial
        self.p_out = p_out
    
    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # 1. First Expansion: Cylinder exhaust valve blowdown into the manifold
        self.exp_blowdown = IsothermalProcess("Exhaust Blowdown - skip",
                                              start_point=start_point,
                                              target_type="p",  
                                              target_val=self.p_manifold,
                                              id_end=start_point.id + 1)
        
        # 2. Second Expansion: Actual turbocharger turbine
        self.exp_turbine = IsentropicProcess("Turbine Expansion",
                                             start_point=self.exp_blowdown.end,
                                             target_type="p",  
                                             target_val=self.p_out,
                                             id_end=start_point.id + 2)
        
        self.processes = [self.exp_blowdown, self.exp_turbine]
        
        # Store Points
        self.points[start_point.id] = start_point
        self.points[self.exp_blowdown.end.id] = self.exp_blowdown.end
        self.points[self.exp_turbine.end.id] = self.exp_turbine.end
        
        return self.exp_turbine.end
    
# -------------------------
# --- GENERAL COMPONENT 
# -------------------------
class GeneralComponent(Component):
    def __init__(self, name, end_point):
        super().__init__(name)
        self.end_point = end_point

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        self.closing_process = IsobaricProcess("Closing Process - skip",
                                               start_point=start_point,
                                               end_point=self.end_point)
        self.processes = [self.closing_process]
        
        self.points[start_point.id] = start_point
        self.points[self.end_point.id] = self.end_point
        
        return self.end_point
    

# -------------------------
# --- ENGINE (The Container)
# -------------------------
class Engine:
    def __init__(self, name: str, geometry: Geometry, components: list):
        self.name = name
        self.geometry = geometry
        self.components = components
        
        # Totals
        self.W = 0.0
        self.Q_in = 0.0
        self.Q_out = 0.0

    def simulate(self, rpm: float, start_point: StatePoint):
        current_state = start_point
        cylinder_intake_state = start_point 

        # Add a final component to close the cycle back to the initial state
        self.components.append(GeneralComponent("Cycle Closing", end_point=start_point)) 

        for comp in self.components:
            if isinstance(comp, Cylinder):
                cylinder_intake_state = current_state
                
            
            # Run simulation
            current_state = comp.simulate_specific(current_state)

        # --- Mass Balance ---
        disp_vol = self.geometry.disp_total() 
        intake_density = cylinder_intake_state.props["D"]
        if intake_density <= 0: intake_density = 1.225
            
        mass_per_cycle = disp_vol * intake_density
        print(f"[DEBUG] Mass per cycle: {mass_per_cycle:.5f} kg (Density={intake_density:.2f} kg/m3)")

        # --- Scale Energy ---
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        for comp in self.components:
            comp.scale_to_mass(mass_per_cycle)
            self.W += comp.W
            self.Q_in += comp.Q_in
            self.Q_out += comp.Q_out

    def report(self):   
        print("="*50)
        print(f"ENGINE REPORT: {self.name}")
        print("="*50)
        print(f"Total Work:      {self.W:.2f} J")
        print(f"Total Heat In:   {self.Q_in:.2f} J")
        print(f"Efficiency:      {self.thermal_efficiency * 100:.2f} %")
        print("="*50)
        
        # Generate files
        write_report(self)
        save_diagrams(self.components, prefix=f"{self.name}", mode=["pV","pv","ts"], log_x=False, log_y=True)

    # --- FIXED PROPERTIES FOR DEDUPLICATION ---
    
    @property
    def points(self):
        """
        Aggregates points from all components into a dictionary.
        This naturally handles deduplication if components share StatePoint IDs.
        """
        all_points = {}
        for c in self.components:
            all_points.update(c.points)
        return all_points

    @property
    def processes(self):
        """
        Aggregates all Process objects into a flat list.
        """
        all_procs = []
        for c in self.components:
            all_procs.extend(c.processes)
        return all_procs
    
    @property
    def thermal_efficiency(self):
        return self.W / self.Q_in if self.Q_in > 0 else 0

# -------------------------
# --- TEST RUN
# -------------------------
if __name__ == "__main__":
    air = Fluid('Air')    
    atm = StatePoint(id=1, fluid=air, p=101325, T=300)
    
    geo = Geometry(bore=0.1, stroke=0.1, con_rod=0.2, compression_ratio=8.0, cylinders=4)
    
    # Setup Components
    comp = Compressor("Turbocharger", pressure_ratio=1.5)
    intcooler = Intercooler("Intercooler", delta_T= 25) 
    cyl = Cylinder("Main Cycle", compression_ratio=8.0, pressure_ratio=2.0, cutoff_ratio=1.8)
    turb = Turbine("Reaction Turbine", p_out=atm.props["p"], p_manifold_initial= atm.props["p"]*1.3) 
    
    # Engine
    engine = Engine("Supercharged_V4", geometry=geo, components=[comp, intcooler, cyl, turb])
    
    # Run
    engine.simulate(rpm=3000, start_point=atm)
    comp_work = engine.components[0].W
    print(f"Compressor Work: {comp_work:.2f} J")
    turb_work = engine.components[3].W
    print(f"Turbine Work: {turb_work:.2f} J")
    
    engine.report()
    
    # Demonstrate access to deduplicated points dictionary
    print(f"Total Unique Points Count: {len(engine.points)}")