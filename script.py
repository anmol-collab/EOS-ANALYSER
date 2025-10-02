import json
import os
import numpy as np # type: ignore

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

R = 8.314  # Universal Gas Constant, J/(mol·K)
FUELS_FILE = 'fuels.json'

class FuelDB:
    """
    Manages the database of fuels, loading from a JSON file.
    """
    def __init__(self, filename=FUELS_FILE):
        self.fuels = {}
        self.filename = filename
        if not self.load():
            print(f"Warning: {self.filename} not found. Using default internal fuels.")
            self.fuels = self._default_fuels()
            self.save() # Create the file for future edits

    def _default_fuels(self):
        """Provides a default set of common substances as a fallback."""
        return {
            'Hydrogen (H2)': {'Tc': 33.19, 'Pc': 1.3130, 'omega': -0.2159, 'MW': 2.016, 'Cp0': 28.84},
            'Methane (CH4)': {'Tc': 190.56, 'Pc': 4.599, 'omega': 0.0115, 'MW': 16.04, 'Cp0': 35.31},
            'Ethane (C2H6)': {'Tc': 305.32, 'Pc': 4.872, 'omega': 0.0995, 'MW': 30.07, 'Cp0': 52.47},
            'Propane (C3H8)': {'Tc': 369.83, 'Pc': 4.248, 'omega': 0.1523, 'MW': 44.10, 'Cp0': 73.60},
            'n-Butane (C4H10)': {'Tc': 425.12, 'Pc': 3.796, 'omega': 0.2002, 'MW': 58.12, 'Cp0': 97.45},
            'Carbon Dioxide (CO2)': {'Tc': 304.13, 'Pc': 7.377, 'omega': 0.2239, 'MW': 44.01, 'Cp0': 37.11},
            'Nitrogen (N2)': {'Tc': 126.19, 'Pc': 3.396, 'omega': 0.0372, 'MW': 28.01, 'Cp0': 29.12},
            'Oxygen (O2)': {'Tc': 154.58, 'Pc': 5.043, 'omega': 0.0222, 'MW': 32.00, 'Cp0': 29.38},
            'Water (H2O)': {'Tc': 647.10, 'Pc': 22.064, 'omega': 0.3449, 'MW': 18.02, 'Cp0': 33.58}
        }

    def load(self):
        """Loads fuels from the JSON file. Returns True on success, False on failure."""
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'r') as f:
                    self.fuels = json.load(f)
                return True
            except (json.JSONDecodeError, IOError) as e:
                print(f"Error loading {self.filename}: {e}")
                return False
        return False

    def save(self):
        """Saves the current fuel database to the JSON file."""
        try:
            with open(self.filename, 'w') as f:
                json.dump(self.fuels, f, indent=4)
        except IOError as e:
            print(f"Error saving {self.filename}: {e}")

class CubicEOS:
    """
    Vectorized cubic Equation of State (EOS) implementation.
    """
    @staticmethod
    def get_constants(eos_type, comp):
        """Get EOS-specific constants (a, b, kappa) based on critical properties."""
        Tc, Pc, omega = comp['Tc'], comp['Pc'] * 1e6, comp['omega']
        
        if eos_type == 'PR':  # Peng-Robinson
            OmegaA, OmegaB = 0.45724, 0.07780
            kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega**2
        elif eos_type == 'SRK':  # Soave-Redlich-Kwong
            OmegaA, OmegaB = 0.42748, 0.08664
            kappa = 0.480 + 1.574 * omega - 0.176 * omega**2
        elif eos_type == 'RK':  # Redlich-Kwong
            OmegaA, OmegaB = 0.42748, 0.08664
            kappa = 0.0 # RK is a special case of SRK with kappa=0, but alpha is different
        else:  # van der Waals or vdW-CS
            OmegaA, OmegaB = 27/64, 1/8
            kappa = 0.0
            
        a0 = OmegaA * R**2 * Tc**2 / Pc
        b = OmegaB * R * Tc / Pc
        return a0, b, kappa

    @staticmethod
    def alpha_function(T, Tc, kappa, eos_type='PR'):
        """Temperature-dependent alpha function for various EOS."""
        Tr = T / Tc
        if eos_type == 'RK':
            return 1 / np.sqrt(Tr)
        # Default to PR/SRK alpha function form
        return (1 + kappa * (1 - np.sqrt(Tr)))**2

    @staticmethod
    def calculate_pressure_vectorized(T, V_array, comp, eos_type='PR'):
        """Vectorized pressure calculation for efficiency."""
        V = np.asarray(V_array)
        a0, b, kappa = CubicEOS.get_constants(eos_type, comp)

        if eos_type == 'vdW-CS':
            eta = b / (4 * V)
            P_repulsive = (R * T / V) * (1 + eta + eta**2 - eta**3) / ((1 - eta)**3)
            P_attractive = -a0 / (V**2)
            P = P_repulsive + P_attractive
            P[V <= b/4] = np.nan # Invalidate physically impossible volumes
        else:
            alpha = CubicEOS.alpha_function(T, comp['Tc'], kappa, eos_type) if eos_type != 'vdW' else 1.0
            a = a0 * alpha
            
            if eos_type == 'PR':
                P = R * T / (V - b) - a / (V * (V + b) + b * (V - b))
            elif eos_type in ['SRK', 'RK']:
                P = R * T / (V - b) - a / (V * (V + b))
            else:  # vdW
                P = R * T / (V - b) - a / (V**2)
            P[V <= b] = np.nan # Invalidate physically impossible volumes

        P[P <= 0] = np.nan # Pressure must be positive
        return P

    @staticmethod
    def solve_cubic_single(A, B, eos_type='PR'):
        """Solves the cubic EOS for the compressibility factor Z for a single T, P point."""
        if eos_type == 'PR':
            coeffs = [1, -(1 - B), (A - 2*B - 3*B**2), -(A*B - B**2 - B**3)]
        elif eos_type in ['SRK', 'RK']:
            coeffs = [1, -1, (A - B - B**2), -A*B]
        else:  # vdW
            coeffs = [1, -(1 + B), A, -A*B]
        
        roots = np.roots(coeffs)
        real_roots = np.real(roots[np.isreal(roots)])
        positive_roots = real_roots[real_roots > B]
        
        return np.max(positive_roots) if len(positive_roots) > 0 else 1.0

    @staticmethod
    def calculate_entropy_departure(T, P, comp, eos_type='PR'):
        """Calculates the residual entropy (S - S_ig), which is typically negative."""
        if eos_type == 'vdW-CS': return 0.0

        a0, b, kappa = CubicEOS.get_constants(eos_type, comp)
        Tc = comp['Tc']
        alpha = CubicEOS.alpha_function(T, Tc, kappa, eos_type) if eos_type != 'vdW' else 1.0
        a = a0 * alpha
        
        A = a * P / (R**2 * T**2)
        B = b * P / (R * T)
        Z = CubicEOS.solve_cubic_single(A, B, eos_type)

        if Z <= B: return 0.0

        Tr = T / Tc
        if eos_type in ['PR', 'SRK'] and kappa != 0:
            T_over_alpha_dalpha_dT = -kappa * np.sqrt(Tr) / (1 + kappa * (1 - np.sqrt(Tr)))
        elif eos_type == 'RK':
            T_over_alpha_dalpha_dT = -0.5
        else: # vdW
            T_over_alpha_dalpha_dT = 0.0
            
        if eos_type == 'PR':
            term_ln = np.log((Z + (1 + np.sqrt(2)) * B) / (Z + (1 - np.sqrt(2)) * B))
            S_res_over_R = np.log(Z - B) + (A / (2 * np.sqrt(2) * B)) * T_over_alpha_dalpha_dT * term_ln
        elif eos_type in ['SRK', 'RK']:
            term_ln = np.log(1 + B / Z)
            S_res_over_R = np.log(Z - B) + (A / B) * T_over_alpha_dalpha_dT * term_ln
        else: # vdW
            S_res_over_R = np.log(Z - B)
        
        return R * S_res_over_R

def perform_analysis(config, db):
    """Main computational function called by the backend."""
    params = config['params']
    
    fuel1_props = db.fuels[config['fuel1']]
    if config.get('mixing_enabled', False):
        fuel2_props = db.fuels[config['fuel2']]
        x1, x2, kij = config['x1'], 1.0 - config['x1'], config.get('kij', 0.0)
        
        # Use simple linear mixing for pseudo-critical properties for simplicity and stability
        props = {
            'Tc': x1 * fuel1_props['Tc'] + x2 * fuel2_props['Tc'],
            'Pc': x1 * fuel1_props['Pc'] + x2 * fuel2_props['Pc'],
            'omega': x1 * fuel1_props['omega'] + x2 * fuel2_props['omega'],
            'MW': x1 * fuel1_props['MW'] + x2 * fuel2_props['MW'],
            'Cp0': x1 * fuel1_props['Cp0'] + x2 * fuel2_props['Cp0'],
        }
        # A simple kij correction
        props['Tc'] *= (1 - kij)

        system_name = f"{x1:.2f} {config['fuel1']} / {x2:.2f} {config['fuel2']}"
    else:
        props = fuel1_props
        system_name = config['fuel1']
        
    results = {'plots': {}, 'properties': {}}
    
    # P-V diagram
    results['plots']['pv'] = []
    V_range = np.logspace(np.log10(0.05), np.log10(50), 200) / 1000  # m3/mol
    temps = np.linspace(params['tmin'], params['tmax'], 5)
    for eos in config['eos_list']:
        for T in temps:
            P_values = CubicEOS.calculate_pressure_vectorized(T, V_range, props, eos)
            valid_indices = ~np.isnan(P_values)
            results['plots']['pv'].append({
                'x': (V_range[valid_indices] * 1000).tolist(), # L/mol
                'y': (P_values[valid_indices] / 1e6).tolist(), # MPa
                'name': f'{eos} @ {T:.0f} K', 'type': 'scatter', 'mode': 'lines'
            })

    # T-S diagram
    results['plots']['ts'] = []
    T_range = np.linspace(params['tmin'], params['tmax'], 100)
    P_ref = params['ts_p'] * 1e6
    for eos in config['eos_list']:
        # Calculate entropy relative to a reference state, then add residual part
        S_values_raw = [
            (props.get('Cp0', 30.0) * np.log(T / 298.15) - R * np.log(P_ref / 1e5)) + 
            CubicEOS.calculate_entropy_departure(T, P_ref, props, eos) for T in T_range
        ]
        # Offset the curve so the minimum value is 0 for clear plotting
        min_S = min(S_values_raw)
        S_values_offset = [s - min_S for s in S_values_raw]
        results['plots']['ts'].append({
            'x': S_values_offset, 'y': list(T_range), 'name': f'{eos}',
            'type': 'scatter', 'mode': 'lines'
        })

    # Z vs P diagram
    results['plots']['zp'] = []
    P_range_mpa = np.linspace(params['pmin'], params['pmax'], 100)
    T_ref = (params['tmin'] + params['tmax']) / 2
    for eos in config['eos_list']:
        if eos == 'vdW-CS': continue # vdW-CS is non-cubic, skip Z-P plot
        
        Z_values = []
        for P_mpa in P_range_mpa:
            P = P_mpa * 1e6
            a0, b, kappa = CubicEOS.get_constants(eos, props)
            alpha = CubicEOS.alpha_function(T_ref, props['Tc'], kappa, eos) if eos != 'vdW' else 1.0
            a = a0 * alpha
            A = a * P / (R**2 * T_ref**2)
            B = b * P / (R * T_ref)
            Z_values.append(CubicEOS.solve_cubic_single(A, B, eos))
            
        results['plots']['zp'].append({
            'x': list(P_range_mpa), 'y': Z_values, 'name': f'{eos}',
            'type': 'scatter', 'mode': 'lines'
        })

    results['plots']['zp'].append({
        'x': [params['pmin'], params['pmax']], 'y': [1, 1], 'name': 'Ideal Gas',
        'type': 'scatter', 'mode': 'lines', 'line': {'dash': 'dash', 'color': 'grey'}
    })

    results['properties'] = {
        'System': system_name, 'Tc (K)': f"{props['Tc']:.2f}",
        'Pc (MPa)': f"{props['Pc']:.3f}", 'Acentric Factor (ω)': f"{props['omega']:.4f}",
        'MW (g/mol)': f"{props['MW']:.2f}", 'Ideal Gas Cp⁰ (J/mol·K)': f"{props.get('Cp0', 30):.1f}"
    }

    return results

