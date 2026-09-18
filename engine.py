from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from thermodynamics import * # Assuming your basic classes are here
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
        self.points = {}      
        self.processes = []   
        
        self.W = 0.0       
        self.Q_in = 0.0    
        self.Q_out = 0.0   
        
        # Define default behavior (Closed System)
        self.is_open_system = False

    @abstractmethod
    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        pass

    def scale_to_mass(self, mass: float):
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        
        for p in self.processes:
            p.update_mass(mass)
            
            # --- THE OPEN/CLOSED THERMODYNAMIC SPLIT ---
            if self.is_open_system:
                self.W += p.W_t  # Flow Work (-v dp) for Turbines/Compressors
            else:
                self.W += p.W    # Boundary Work (P dv) for Cylinders
                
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
        self.pressure_ratio = pressure_ratio
        self.is_open_system = True

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # Calculate Target (Specific Basis)
        p2_target = start_point.props["p"] * self.pressure_ratio
        
        self.proc12 = IsentropicProcess("Isentropic compression", 
                                        start_point=start_point, 
                                        target_type="p", 
                                        target_val=p2_target, 
                                        id_end=start_point.id + 1)
        
        self.processes = [self.proc12]
        
        self.points[start_point.id] = start_point
        self.points[self.proc12.end.id] = self.proc12.end
        
        return self.proc12.end


# -------------------------
# --- INTERCOOLER
# -------------------------
class Intercooler(Component):
    def __init__(self, name: str, delta_T: float):
        super().__init__(name)
        self.delta_T = delta_T

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        # Calculate target value
        T2 = start_point.props["T"] - self.delta_T 
        
        self.proc12 = IsobaricProcess("Isobaric cooling",
                                      start_point=start_point,
                                      target_type="T",
                                      target_val=T2,
                                      id_end=start_point.id + 1)
        
        self.processes = [self.proc12]
        
        self.points[start_point.id] = start_point
        self.points[self.proc12.end.id] = self.proc12.end

        return self.proc12.end

# -------------------------
# --- CYLINDER
# -------------------------
class Cylinder(Component):
    def __init__(self, name: str, compression_ratio: float, pressure_ratio: float, cutoff_ratio: float, blowout: bool = False):
        super().__init__(name)
        self.cr = compression_ratio
        self.pr = pressure_ratio
        self.cutoff = cutoff_ratio
        self.blowout = blowout
        self.p_exhaust = 101325.0 

    def simulate_specific(self, start_point: StatePoint) -> StatePoint:
        v_bdc = start_point.props["v"]
        v_tdc = v_bdc / self.cr
        
        # Save variables for the analytical pumping calculation
        self.p_intake = start_point.props["p"]
        self.v_disp = v_bdc - v_tdc

        self.proc12 = IsentropicProcess("Compression", start_point, "v", v_tdc, id_end=start_point.id+1)
        p3_target = self.proc12.end.props["p"] * self.pr
        self.proc23 = IsochoricProcess("Combustion(V)", self.proc12.end, "p", p3_target, id_end=start_point.id+2)
        v4_target = self.proc23.end.props["v"] * self.cutoff
        self.proc34 = IsobaricProcess("Combustion(P)", self.proc23.end, "v", v4_target, id_end=start_point.id+3)
        self.proc45 = IsentropicProcess("Expansion", self.proc34.end, "v", v_bdc, id_end=start_point.id+4)

        if self.blowout:
            # Explicit physical pumping loop
            self.proc56 = IsochoricProcess("Exhaust Blowdown", self.proc45.end, "p", self.p_exhaust, id_end=start_point.id+5)
            self.proc67 = IsobaricProcess("Exhaust Stroke", self.proc56.end, "v", v_tdc, id_end=start_point.id+6)
            self.proc78 = IsochoricProcess("Valve Transition", self.proc67.end, "p", self.p_intake, id_end=start_point.id+7)
            self.proc81 = IsobaricProcess("Intake Stroke", self.proc78.end, end_point=start_point)
            
            self.processes = [self.proc12, self.proc23, self.proc34, self.proc45, 
                              self.proc56, self.proc67, self.proc78, self.proc81]
        else:
            # Idealized closed cycle
            self.proc51 = IsochoricProcess("Exhaust - skip", self.proc45.end, end_point=start_point)
            self.processes = [self.proc12, self.proc23, self.proc34, self.proc45, self.proc51]

        self.points[start_point.id] = start_point
        for p in self.processes:
            self.points[p.end.id] = p.end
            
        return self.proc45.end

    def scale_to_mass(self, mass: float):
        super().scale_to_mass(mass)
        
        # Calculate virtual pumping work if not explicitly drawing the loop
        if not self.blowout:
            w_pump = (self.p_intake - self.p_exhaust) * self.v_disp
            W_pump = w_pump * mass
            
            # Add to cylinder totals
            self.W += W_pump
            
            # Create a fake object to append to reports so the math balances
            class VirtualPump:
                def __init__(self, w, W):
                    self.name = "Virtual Pumping Work"
                    self.w = w
                    self.W = W
                    self.q = 0.0
                    self.Q = 0.0
            
            self.virtual_pump = VirtualPump(w_pump, W_pump)
        else:
            self.virtual_pump = None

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
        self.is_open_system = True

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
# --- ENGINE (The Container)
# -------------------------
class Engine:
    def __init__(self, name: str, geometry: Geometry, components: list):
        self.name = name
        self.geometry = geometry
        self.components = components
        
        self.W = 0.0
        self.Q_in = 0.0
        self.Q_out = 0.0
        self.power = 0.0

    def simulate(self, rpm: float, start_point: StatePoint, tolerance: float = 1.0):
        # Locate the turbo components dynamically
        compressor = next((c for c in self.components if isinstance(c, Compressor)), None)
        turbine = next((c for c in self.components if isinstance(c, Turbine)), None)
        
        # If no turbocharger exists, just run the engine once normally
        if not compressor or not turbine:
            self._run_pass(rpm, start_point)
            return

        # --- TURBOCHARGER BALANCING LOOP (Secant Method) ---
        p_guess = turbine.p_manifold
        p_guess_prev = p_guess * 0.95
        error_prev = None
        
        for i in range(50):
            turbine.p_manifold = p_guess
            self._run_pass(rpm, start_point)
            
            # Check energy balance (Turbine Work must equal Compressor Work)
            error = abs(turbine.W) - abs(compressor.W)
            
            if abs(error) < tolerance:
                print(f"[DEBUG] Turbo balanced after {i+1} iterations! Manifold Pressure: {p_guess/1e5:.3f} bar")
                break
                
            # Predict the next required pressure to eliminate the error
            if error_prev is not None and error != error_prev:
                derivative = (error - error_prev) / (p_guess - p_guess_prev)
                p_next = p_guess - (error / derivative)
            else:
                # Fallback step for the very first iteration
                p_next = p_guess - (error * 0.05) 
                
            p_guess_prev = p_guess
            error_prev = error
            # Prevent the solver from guessing impossible vacuum pressures
            p_guess = max(100000.0, p_next) 
            
        else:
            print("[WARNING] Turbocharger balance loop reached max iterations without converging.")

    def _run_pass(self, rpm: float, start_point: StatePoint):
        """Executes a single thermodynamic pass through all components."""
        # 1. Reset all components for a clean run
        for comp in self.components:
            comp.reset()
            
        current_state = start_point
        cylinder_intake_state = start_point 

        for comp in self.components:
            if isinstance(comp, Cylinder):
                cylinder_intake_state = current_state
            
            current_state = comp.simulate_specific(current_state)

        # 2. Mass Balance
        intake_density = cylinder_intake_state.props.get("D", 1.225)
        if intake_density <= 0: intake_density = 1.225
            
        mass_per_cyl = (self.geometry.volume_total() / self.geometry.cylinders) * intake_density
        mass_total = mass_per_cyl * self.geometry.cylinders
        
        # 3. Scale Energy
        self.W, self.Q_in, self.Q_out = 0.0, 0.0, 0.0
        for comp in self.components:
            if isinstance(comp, Cylinder):
                comp.scale_to_mass(mass_per_cyl)
                self.W += (comp.W * self.geometry.cylinders)
                self.Q_in += (comp.Q_in * self.geometry.cylinders)
                self.Q_out += (comp.Q_out * self.geometry.cylinders)
            else:
                comp.scale_to_mass(mass_total)
                self.W += comp.W
                self.Q_in += comp.Q_in
                self.Q_out += comp.Q_out
                
        self.power = (self.W * rpm) / (120 * 1000)



    def report(self):   
        print("="*50)
        print(f"ENGINE REPORT: {self.name}")
        print("="*50)
        print(f"Net Power:       {self.power:.2f} kW")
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
        all_points = {}
        for c in self.components:
            all_points.update(c.points)
        return all_points

    @property
    def processes(self):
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
    
    geo = Geometry(bore=0.1, stroke=0.1, con_rod=0.2, compression_ratio=8.0, cylinders=1)
    
    # Setup Components
    comp = Compressor("Turbocharger", pressure_ratio=1.5)
    intcooler = Intercooler("Intercooler", delta_T= 25) 
    cyl = Cylinder("Main Cycle", compression_ratio=8.0, pressure_ratio=2.0, cutoff_ratio=1.8, blowout=True)
    turb = Turbine("Reaction Turbine", p_out=atm.props["p"], p_manifold_initial= atm.props["p"]*1.3) 
    
    # Engine
    engine = Engine("Turbocharged_V4_pumping", geometry=geo, components=[comp, intcooler, cyl, turb])
    
    # Run
    engine.simulate(rpm=3000, start_point=atm)
    
    comp_work = engine.components[0].W
    print(f"Compressor Work: {comp_work:.2f} J")
    turb_work = engine.components[3].W
    print(f"Turbine Work: {turb_work:.2f} J")
    
    engine.report()
    
    # Demonstrate access to deduplicated points dictionary
    print(f"Total Unique Points Count: {len(engine.points)}")