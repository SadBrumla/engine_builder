from thermodynamics import *
import matplotlib.pyplot as plt
import os
import re

# -------------------------
# --- TEXT REPORTING
# -------------------------
def write_report(engine, filename_suffix="_report.txt", file_dir_path="reports"):
    """
    Exports simulation results to a formatted text file.
    """
    os.makedirs(file_dir_path, exist_ok=True)
    filename = f"{engine.name.replace(' ', '_')}{filename_suffix}"
    file_path = os.path.join(file_dir_path, filename)
    
    # Retrieve number of cylinders for total math expansion
    cylinders = engine.geometry.cylinders if hasattr(engine, 'geometry') else 1
    
    with open(file_path, "w", encoding="utf-8") as f:
        # --- HEADER ---
        f.write(f"{'='*85}\n")
        f.write(f"       SIMULATION REPORT: {engine.name}\n")
        f.write(f"{'='*85}\n\n")

        # --- 1. CYCLE PERFORMANCE ---
        f.write(f"--- CYCLE PERFORMANCE ---\n")
        f.write(f"Total Heat Added (Qin):     {engine.Q_in:10.2f} J\n")
        f.write(f"Total Heat Rejected (Qout): {engine.Q_out:10.2f} J\n")
        f.write(f"Net Work Output (Wnet):     {engine.W:10.2f} J\n")
        
        if engine.Q_in > 0:
            eff = (engine.W / engine.Q_in) * 100
            f.write(f"Thermal Efficiency:         {eff:10.2f} %\n")
        else:
            f.write(f"Thermal Efficiency:                N/A\n")
        f.write(f"\n")

        # --- 2. STATE POINTS TABLE ---
        f.write(f"--- STATE POINTS ---\n")
        header_pts = (f"{'ID':<4} | {'P [bar]':>9} | {'T [K]':>8} | "
                      f"{'v [m3/kg]':>10} | {'V [l/cyl]':>10} | {'m [kg/cyl]':>10} | "
                      f"{'V_total [l]':>11} | {'m_total [kg]':>12}")
        f.write(header_pts + "\n")
        f.write("-" * len(header_pts) + "\n")

        # Sort points mathematically (handles IDs like '10' vs '2' and clones like '3c')
        def sort_key(pt):
            match = re.match(r"(\d+)", str(pt.id))
            return (int(match.group(1)), str(pt.id)[len(match.group(1)):]) if match else (0, str(pt.id))
            
        sorted_points = sorted(engine.points.values(), key=sort_key)
        
        for pt in sorted_points:
            p_bar = pt.props.get('p', 0) / 1e5
            t_val = pt.props.get('T', 0)
            v_spec = pt.props.get('v', 0)
            
            # Base values are now per-cylinder due to updated mass scaling
            m_cyl = pt.props.get('m', 0)
            V_cyl_l = pt.props.get('V', 0) * 1000
            
            # Calculate total extensive values dynamically
            m_tot = m_cyl * cylinders
            V_tot_l = V_cyl_l * cylinders
            
            line = (f"{pt.id:<4} | {p_bar:9.3f} | {t_val:8.1f} | "
                    f"{v_spec:10.4f} | {V_cyl_l:10.4f} | {m_cyl:10.5f} | "
                    f"{V_tot_l:11.4f} | {m_tot:12.5f}")
            f.write(line + "\n")
        f.write("\n")

        # --- 3. PROCESS TABLE ---
        f.write(f"--- PROCESS ENERGY BREAKDOWN ---\n")
        header_proc = (f"{'Process Name':<30} | {'w [kJ/kg]':>10} | {'W_tot [J]':>10} | "
                       f"{'q [kJ/kg]':>10} | {'Q_tot [J]':>10}")
        f.write(header_proc + "\n")
        f.write("-" * len(header_proc) + "\n")

        for p in engine.processes:
            # Scale per-cylinder process energy back to total engine output for reporting
            W_tot = p.W * cylinders
            Q_tot = p.Q * cylinders
            line = (f"{p.name:<30} | {p.w/1000:10.2f} | {W_tot:10.1f} | "
                    f"{p.q/1000:10.2f} | {Q_tot:10.1f}")
            f.write(line + "\n")
            
        # Inject Virtual Pump data if applicable
        cyl_comp = next((c for c in engine.components if c.__class__.__name__ == 'Cylinder'), None)
        vp = getattr(cyl_comp, 'virtual_pump', None) if cyl_comp else None
        
        if vp:
            W_tot = vp.W * cylinders
            Q_tot = vp.Q * cylinders
            line = (f"{vp.name:<30} | {vp.w/1000:10.2f} | {W_tot:10.1f} | "
                    f"{vp.q/1000:10.2f} | {Q_tot:10.1f}")
            f.write(line + "\n")

        f.write("-" * len(header_proc) + "\n")
        
        # Totals Row
        w_net_spec = sum(p.w for p in engine.processes) + (vp.w if vp else 0)
        q_net_spec = sum(p.q for p in engine.processes) + (vp.q if vp else 0)
        net_Q_total = engine.Q_in - engine.Q_out
        
        line_total = (f"{'TOTALS':<30} | "
                      f"{w_net_spec/1000:10.2f} | {engine.W:10.1f} | "
                      f"{q_net_spec/1000:10.2f} | {net_Q_total:10.1f}")
        f.write(line_total + "\n")
        
    print(f"Report saved: {file_path}")

def print_report(component):
    """
    Generates the report file and prints its content to the console.
    """
    # Use a temporary filename or the standard one
    write_report(component, filename_suffix="_temp_report.txt", file_dir_path=".")
    filename = f"{component.name.replace(' ', '_')}_temp_report.txt"
    
    with open(filename, "r", encoding="utf-8") as f:
        print(f.read())
    
    # Optional: Clean up temp file
    os.remove(filename)


# -------------------------
# --- PLOTTING FUNCTIONS
# -------------------------
def _plot_on_axis(ax, cycles, mode, log_x=False, log_y=False):
    """
    Internal helper function to draw a specific diagram type on a given matplotlib axis.
    """
    colors = ['b', 'r', 'g', 'm', 'c']
    
    # --- CONFIGURATION MAPPING ---
    # Defines (Title, X-Label, Y-Label, Point_X_Key, Point_Y_Key, Path_X_Attr, Path_Y_Attr)
    config = {
        'pv': ("p-v Diagram (Specific)", "Specific Volume [m³/kg]", "Pressure [Pa]", 
               'v', 'p', 'path_v', 'path_p'),
        'pV': ("p-V Diagram (Total)", "Total Volume [m³]", "Pressure [Pa]", 
               'V', 'p', 'path_V', 'path_p'),
        'ts': ("T-s Diagram", "Entropy [J/kg*K]", "Temperature [K]", 
               's', 'T', 'path_s', 'path_t')
    }

    if mode not in config:
        return

    title, xlab, ylab, pt_x, pt_y, path_x, path_y = config[mode]

    # Set Labels
    ax.set_title(title)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    # Set Scales
    if log_x: ax.set_xscale('log')
    if log_y: ax.set_yscale('log')

    # Ensure cycles is a list
    cycle_list = cycles if isinstance(cycles, list) else [cycles]

    # --- PLOT LOOP ---
    for idx, cyc in enumerate(cycle_list):
        # Hide Turbine from the Total Volume (pV) diagram
        if mode == 'pV' and 'turbine' in cyc.name.lower():
            continue

        col = colors[idx % len(colors)]
        label_added = False 
        hidden_points = set()
        
        # 1. Draw Processes (Lines)
        for p in cyc.processes:
            pumping_names = ["Exhaust Blowdown", "Exhaust Stroke", "Valve Transition", "Intake Stroke"]
            
            # Hide physical Pumping Loop from both pv and ts diagrams
            if mode in ['pv', 'ts'] and p.name in pumping_names:
                # Flag the intermediate pumping points to be hidden (excludes the final return to Point 1)
                if p.name != "Intake Stroke":
                    hidden_points.add(p.end.id)
                continue

            px = getattr(p, path_x, [])
            py = getattr(p, path_y, [])

            if p.name[-4:] == "skip":  
                linestyle = "--"
            else:
                linestyle = "-"

            if len(px) > 0 and len(py) > 0:
                # Add Legend Label only once per component
                lbl = cyc.name if not label_added else None
                ax.plot(px, py, color=col, lw=2, alpha=0.8, label=lbl, linestyle=linestyle)
                label_added = True
        
        # 2. Draw State Points (Dots)
        for pt in cyc.points.values():
            # Skip drawing the intermediate pumping points we flagged above
            if pt.id in hidden_points:
                continue
                
            val_x = pt.props.get(pt_x)
            val_y = pt.props.get(pt_y)
            
            if val_x is not None and val_y is not None:
                ax.plot(val_x, val_y, 'ko', markersize=4)
                ax.text(val_x, val_y, f" {pt.id}", fontsize=10, weight='bold', va='bottom')
            
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # Enable Legend if multiple components are present
    if len(cycle_list) > 1:
        ax.legend()


def draw_diagrams(cycles, mode=['pv', 'ts'], log_x=False, log_y=False):
    """
    Plots the requested diagrams in a single window with subplots.
    """
    if isinstance(mode, str): mode = [mode]
    valid_modes = [m for m in mode if m in ['pv', 'pV', 'ts']]
    num = len(valid_modes)
    if num == 0: return

    # Create subplots
    fig, axes = plt.subplots(1, num, figsize=(6 * num, 5))
    if num == 1: axes = [axes]

    # Draw each mode
    for ax, m in zip(axes, valid_modes):
        _plot_on_axis(ax, cycles, m, log_x, log_y)

    plt.tight_layout()
    plt.show()


def save_diagrams(cycles, mode=['pv', 'ts'], log_x=False, log_y=False, prefix="cycle", save_dir_path="reports"):
    """
    Saves the requested diagrams as separate .png files.
    """
    if isinstance(mode, str): mode = [mode]
    valid_modes = [m for m in mode if m in ['pv', 'pV', 'ts']]
    
    # Ensure directory exists
    os.makedirs(save_dir_path, exist_ok=True)

    # Ensure input is a list
    cycle_list = cycles if isinstance(cycles, list) else [cycles]

    for m in valid_modes:
        fig, ax = plt.subplots(figsize=(6, 5))
        
        _plot_on_axis(ax, cycle_list, m, log_x, log_y)
        
        # Construct filename
        suffix = "pV_total" if m == "pV" else m
        if log_x or log_y: suffix = suffix + "_log"
        filename = f"{prefix}_{suffix}.png"
        file_path = os.path.join(save_dir_path, filename)
        
        plt.tight_layout()
        plt.savefig(file_path, dpi=300)
        plt.close(fig) 
        print(f"Diagram saved: {file_path}")