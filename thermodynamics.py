import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


# -------------------------
# --- FLUID (Ideal Gas)
# -------------------------
@dataclass
class Fluid:
    name: str = "Air"
    R: float = 287.058   # J/(kg*K) (Air default)
    cp: float = 1005.0   # J/(kg*K) (Air default)

    def __post_init__(self):
        if self.R <= 0:
            raise ValueError(f"Fluid '{self.name}': specific gas constant R must be positive.")
        if self.cp <= self.R:
            raise ValueError(f"Fluid '{self.name}': cp ({self.cp}) must be greater than R ({self.R}).")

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

    def clone(self, new_id=None) -> "StatePoint":
        """Returns an independent copy of this StatePoint (same intensive state & mass)."""
        pt_id = self.id if new_id is None else new_id
        copy_pt = StatePoint.__new__(StatePoint)
        copy_pt.fluid = self.fluid
        copy_pt.id = pt_id
        copy_pt.props = dict(self.props)
        return copy_pt

    def update_state(self, **props):
        R = self.fluid.R

        # Track which intensive properties were explicitly provided in this call
        given = set()
        if "p" in props and props["p"] is not None:
            p = float(props["p"])
            given.add("p")
        else:
            p = self.props.get("p")

        if "T" in props and props["T"] is not None:
            T = float(props["T"])
            given.add("T")
        else:
            T = self.props.get("T")

        if "v" in props and props["v"] is not None:
            v = float(props["v"])
            given.add("v")
        elif "D" in props and props["D"] is not None:
            D_in = float(props["D"])
            if D_in <= 0:
                raise ValueError(f"StatePoint {self.id}: density D must be positive (got {D_in}).")
            v = 1.0 / D_in
            given.add("v")
        else:
            v = self.props.get("v")

        # Solve the ideal-gas triangle (p * v = R * T) respecting newly supplied inputs
        if len(given) >= 2:
            if "p" in given and "T" in given:
                v = (R * T) / p
            elif "p" in given and "v" in given:
                T = (p * v) / R
            elif "v" in given and "T" in given:
                p = (R * T) / v
        elif len(given) == 1:
            if "T" in given:
                if p is not None:
                    v = (R * T) / p
                elif v is not None:
                    p = (R * T) / v
            elif "p" in given:
                if T is not None:
                    v = (R * T) / p
                elif v is not None:
                    T = (p * v) / R
            elif "v" in given:
                if p is not None:
                    T = (p * v) / R
                elif T is not None:
                    p = (R * T) / v
        else:
            if p is not None and v is not None and T is None:
                T = (p * v) / R
            elif p is not None and T is not None and v is None:
                v = (R * T) / p
            elif v is not None and T is not None and p is None:
                p = (R * T) / v

        # Validate positive physical quantities when defined
        if p is not None and p <= 0:
            raise ValueError(f"StatePoint {self.id}: pressure p must be positive (got {p}).")
        if T is not None and T <= 0:
            raise ValueError(f"StatePoint {self.id}: temperature T must be positive (got {T}).")
        if v is not None and v <= 0:
            raise ValueError(f"StatePoint {self.id}: specific volume v must be positive (got {v}).")

        # Mass and total volume reconciliation
        if "V" in props and props["V"] is not None and v is not None:
            V_input = float(props["V"])
            if V_input < 0:
                raise ValueError(f"StatePoint {self.id}: volume V must be non-negative (got {V_input}).")
            m = V_input / v
        elif "m" in props and props["m"] is not None:
            m = float(props["m"])
            if m < 0:
                raise ValueError(f"StatePoint {self.id}: mass m must be non-negative (got {m}).")
        else:
            m = self.props.get("m", 1.0)

        # Save state
        self.props["p"] = p
        self.props["T"] = T
        self.props["v"] = v
        self.props["m"] = m
        self.props["D"] = (1.0 / v) if v is not None else 0.0
        self.props["V"] = (v * m) if (v is not None and m is not None) else 0.0

        # Ideal-gas internal energy, enthalpy, and reference entropy
        if T is not None:
            self.props["u"] = self.fluid.cv * T
            self.props["h"] = self.fluid.cp * T
            self.props["s"] = (
                self.fluid.cp * math.log(T) - self.fluid.R * math.log(p)
                if (p is not None and p > 0)
                else 0.0
            )

    def __repr__(self):
        p_val = self.props.get("p")
        T_val = self.props.get("T")
        p_str = f"P={p_val / 1e5:.3f} bar" if p_val is not None else "P=None"
        T_str = f"T={T_val:.1f} K" if T_val is not None else "T=None"
        return f"Pt {self.id}: {p_str} | {T_str} | m={self.props['m']:.5f} kg"


# -------------------------
# --- PROCESS (Base)
# -------------------------
class Process(ABC):
    def __init__(
        self,
        name: str,
        start_point: StatePoint,
        target_type=None,
        target_val=None,
        end_point=None,
        id_end=None,
        skip_energy: bool = False,
        is_dashed: bool = False,
        is_pumping: bool = False,
    ):
        self.name = name
        self.start = start_point
        self.fluid = start_point.fluid
        self.target_type = target_type
        self.target_val = float(target_val) if target_val is not None else None
        self.skip_energy = skip_energy
        self.is_dashed = is_dashed or skip_energy
        self.is_pumping = is_pumping

        if self.start.props.get("T") is None:
            raise ValueError(f"Process '{name}' start point has undefined Temperature.")

        if end_point is not None:
            self.end = end_point
        elif id_end is not None and self.target_type is not None:
            self.end = self.resolve_end_state(id_end)
            self.end.update_state(m=self.start.props["m"])
        else:
            raise ValueError(f"{name}: Requires either end_point OR (id_end + target_type/target_val)")

        self.mass = self.start.props["m"]

        # Init path arrays
        self.path_p = np.array([])
        self.path_v = np.array([])
        self.path_t = np.array([])
        self.path_s = np.array([])
        self.path_V = np.array([])

        # Build path and analytical energy
        self.generate_path()
        self.w, self.w_t, self.q = self.calc_specific_energy()
        self.W, self.W_t, self.Q = self.calc_total_energy()

    def update_mass(self, new_mass: float):
        """
        Updates the mass of the start/end points and regenerates
        extensive path arrays (path_V) and total energies (W, W_t, Q).
        """
        self.mass = float(new_mass)
        self.start.update_state(m=self.mass)
        self.end.update_state(m=self.mass)
        self.generate_path()
        self.W, self.W_t, self.Q = self.calc_total_energy()

    @abstractmethod
    def resolve_end_state(self, new_id: int) -> StatePoint:
        pass

    @abstractmethod
    def _generate_pv_path(self, steps: int):
        pass

    @abstractmethod
    def _calc_analytical_specific_energy(self):
        """Returns exact ideal-gas (w, w_t, q) in J/kg."""
        pass

    def generate_path(self, steps: int = 50):
        self._generate_pv_path(steps)

        if len(self.path_p) > 0:
            self.path_t = (self.path_p * self.path_v) / self.fluid.R
            safe_t = np.maximum(self.path_t, 1e-9)
            safe_p = np.maximum(self.path_p, 1e-9)
            self.path_s = (self.fluid.cp * np.log(safe_t)) - (self.fluid.R * np.log(safe_p))
            self.path_V = self.path_v * self.mass
        else:
            self.path_t = np.array([])
            self.path_s = np.array([])
            self.path_V = np.array([])

    def calc_specific_energy(self):
        if self.skip_energy:
            return 0.0, 0.0, 0.0
        return self._calc_analytical_specific_energy()

    def calc_total_energy(self):
        return self.w * self.mass, self.w_t * self.mass, self.q * self.mass

    def __repr__(self):
        return f"[{self.name}] {self.start.id}->{self.end.id}: W={self.W:.1f} J, W_t={self.W_t:.1f} J, Q={self.Q:.1f} J"


# -------------------------
# --- SPECIFIC PROCESSES
# -------------------------
class IsentropicProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        kappa = self.fluid.kappa
        T1 = self.start.props["T"]
        if self.target_type == "v":
            v1, v2 = self.start.props["v"], self.target_val
            if v2 <= 0:
                raise ValueError(f"{self.name}: target specific volume must be positive.")
            T2 = T1 * ((v1 / v2) ** (kappa - 1.0))
            return StatePoint(self.fluid, new_id, v=v2, T=T2)
        elif self.target_type == "p":
            p1, p2 = self.start.props["p"], self.target_val
            if p2 <= 0:
                raise ValueError(f"{self.name}: target pressure must be positive.")
            T2 = T1 * ((p2 / p1) ** ((kappa - 1.0) / kappa))
            return StatePoint(self.fluid, new_id, p=p2, T=T2)
        raise ValueError("Isentropic target_type must be 'v' or 'p'")

    def _generate_pv_path(self, steps: int):
        k = self.fluid.kappa
        v_start, v_end = self.start.props["v"], self.end.props["v"]
        self.path_v = np.geomspace(v_start, v_end, steps)
        const = self.start.props["p"] * (v_start ** k)
        self.path_p = const / (self.path_v ** k)

    def _calc_analytical_specific_energy(self):
        dT = self.end.props["T"] - self.start.props["T"]
        w_spec = -self.fluid.cv * dT
        wt_spec = -self.fluid.cp * dT
        q_spec = 0.0
        return w_spec, wt_spec, q_spec


class IsochoricProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        v1 = self.start.props["v"]
        if self.target_type == "T":
            return StatePoint(self.fluid, new_id, v=v1, T=self.target_val)
        elif self.target_type == "p":
            T2 = self.start.props["T"] * (self.target_val / self.start.props["p"])
            return StatePoint(self.fluid, new_id, v=v1, T=T2)
        raise ValueError("Isochoric target_type must be 'T' or 'p'")

    def _generate_pv_path(self, steps: int):
        self.path_v = np.full(steps, self.start.props["v"])
        self.path_p = np.linspace(self.start.props["p"], self.end.props["p"], steps)

    def _calc_analytical_specific_energy(self):
        dT = self.end.props["T"] - self.start.props["T"]
        dp = self.end.props["p"] - self.start.props["p"]
        w_spec = 0.0
        wt_spec = -self.start.props["v"] * dp
        q_spec = self.fluid.cv * dT
        return w_spec, wt_spec, q_spec


class IsobaricProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        p1 = self.start.props["p"]
        if self.target_type == "T":
            return StatePoint(self.fluid, new_id, p=p1, T=self.target_val)
        elif self.target_type == "v":
            return StatePoint(self.fluid, new_id, p=p1, v=self.target_val)
        raise ValueError("Isobaric target_type must be 'T' or 'v'")

    def _generate_pv_path(self, steps: int):
        self.path_p = np.full(steps, self.start.props["p"])
        self.path_v = np.linspace(self.start.props["v"], self.end.props["v"], steps)

    def _calc_analytical_specific_energy(self):
        dT = self.end.props["T"] - self.start.props["T"]
        w_spec = self.fluid.R * dT
        wt_spec = 0.0
        q_spec = self.fluid.cp * dT
        return w_spec, wt_spec, q_spec


class IsothermalProcess(Process):
    def resolve_end_state(self, new_id: int) -> StatePoint:
        T1 = self.start.props["T"]
        if self.target_type == "v":
            return StatePoint(self.fluid, new_id, v=self.target_val, T=T1)
        elif self.target_type == "p":
            return StatePoint(self.fluid, new_id, p=self.target_val, T=T1)
        raise ValueError("Isothermal target_type must be 'v' or 'p'")

    def _generate_pv_path(self, steps: int):
        v_start, v_end = self.start.props["v"], self.end.props["v"]
        self.path_v = np.geomspace(v_start, v_end, steps)
        const = self.start.props["p"] * v_start
        self.path_p = const / self.path_v

    def _calc_analytical_specific_energy(self):
        T1 = self.start.props["T"]
        v1, v2 = self.start.props["v"], self.end.props["v"]
        w_spec = self.fluid.R * T1 * math.log(v2 / v1)
        wt_spec = w_spec
        q_spec = w_spec
        return w_spec, wt_spec, q_spec


class GasExchangeProcess(Process):
    """
    Open-system cylinder gas-exchange segment (blowdown, exhaust stroke,
    valve transition, intake stroke) where cylinder mass changes while
    piston sweeps between v_start_ref and v_end_ref (per unit trapped mass).
    """
    def __init__(
        self,
        name: str,
        start_point: StatePoint,
        end_point: StatePoint,
        v_start_ref: float,
        v_end_ref: float,
        p_const: float | None = None,
        q_spec: float = 0.0,
        skip_energy: bool = False,
        is_dashed: bool = False,
    ):
        self.v_start_ref = float(v_start_ref)
        self.v_end_ref = float(v_end_ref)
        self.p_const = float(p_const) if p_const is not None else None
        self._q_spec_override = float(q_spec)
        super().__init__(
            name=name,
            start_point=start_point,
            end_point=end_point,
            skip_energy=skip_energy,
            is_dashed=is_dashed,
            is_pumping=True,
        )

    def resolve_end_state(self, new_id: int) -> StatePoint:
        raise NotImplementedError("GasExchangeProcess requires an explicit end_point.")

    def _generate_pv_path(self, steps: int):
        if self.p_const is not None:
            self.path_p = np.full(steps, self.p_const)
        else:
            self.path_p = np.linspace(self.start.props["p"], self.end.props["p"], steps)
        self.path_v = np.linspace(self.v_start_ref, self.v_end_ref, steps)

    def _calc_analytical_specific_energy(self):
        if self.p_const is not None:
            w_spec = self.p_const * (self.v_end_ref - self.v_start_ref)
        else:
            w_spec = 0.0
        return w_spec, 0.0, self._q_spec_override

    def update_mass(self, new_mass: float):
        """
        Scales extensive path_V and total energies to trapped cylinder mass,
        while computing the true physical mass inside the cylinder at start/end volumes.
        """
        self.mass = float(new_mass)
        V_start = self.v_start_ref * self.mass
        V_end = self.v_end_ref * self.mass

        # Update each endpoint's instantaneous cylinder mass (m = V_cyl / v_gas)
        # without altering intensive properties (p, T, v).
        self.start.update_state(V=V_start)
        self.end.update_state(V=V_end)

        self.generate_path()
        self.W, self.W_t, self.Q = self.calc_total_energy()
