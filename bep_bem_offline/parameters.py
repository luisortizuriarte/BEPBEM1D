import copy
import json
import numpy as np


# Shared diurnal equipment multiplier profile (WRF URBPARM.TBL & URBPARM_LCZ.TBL)
_DEFAULT_HSEQUIP = [
    0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    0.5, 0.25, 0.25, 0.25, 0.25, 0.25,
]


class UrbanParameters:
    """
    Manages parameters for the 1D BEP/BEM urban parameterization model.
    Maps directly to WRF v4.8.0 URBPARM.TBL (USGS categories 1-3) and
    URBPARM_LCZ.TBL (WUDAPT LCZ urban categories 1-10, plus 11 Asphalt).
    """

    _DEFAULT_HSEQUIP = _DEFAULT_HSEQUIP

    # Default parameters for the three USGS urban categories (URBPARM.TBL):
    # 1: Low Density Residential, 2: High Density Residential, 3: Commercial / Industrial
    DEFAULTS = {
        1: {
            "name": "Low Density Residential",
            "FRC_URB": 0.5,
            "ZR": 5.0,
            "SIGMA_ZED": 1.0,
            "building_width": 13.0,
            "street_width": 30.0,
            "street_directions": [0.0, 90.0],
            "building_heights": [5.0, 10.0, 15.0],
            "building_percentages": [0.15, 0.70, 0.15],
            "CAPR": 1.0e6, "CAPB": 1.0e6, "CAPG": 1.4e6,
            "AKSR": 0.67, "AKSB": 0.67, "AKSG": 0.4004,
            "ALBR": 0.20, "ALBB": 0.20, "ALBG": 0.20,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            "COP": 3.5, "BLDAC_FRC": 1.0, "COOLED_FRC": 1.0,
            "PWIN": 0.2, "BETA": 0.75, "SW_COND": 1,
            "TIME_ON": 0.0, "TIME_OFF": 24.0,
            "TARGTEMP": 298.0, "GAPTEMP": 0.5,
            "TARGHUM": 0.005, "GAPHUM": 0.005,
            "PERFLO": 0.01, "HSEQUIP_SCALE_FACTOR": 16.00,
            "HSEQUIP": list(_DEFAULT_HSEQUIP),
        },
        2: {
            "name": "High Density Residential",
            "FRC_URB": 0.9,
            "ZR": 7.5,
            "SIGMA_ZED": 3.0,
            "building_width": 17.0,
            "street_width": 25.0,
            "street_directions": [0.0, 90.0],
            "building_heights": [5.0, 10.0, 15.0, 20.0],
            "building_percentages": [0.00, 0.20, 0.60, 0.20],
            "CAPR": 1.0e6, "CAPB": 1.0e6, "CAPG": 1.4e6,
            "AKSR": 0.67, "AKSB": 0.67, "AKSG": 0.4004,
            "ALBR": 0.20, "ALBB": 0.20, "ALBG": 0.20,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            "COP": 3.5, "BLDAC_FRC": 1.0, "COOLED_FRC": 1.0,
            "PWIN": 0.2, "BETA": 0.75, "SW_COND": 1,
            "TIME_ON": 0.0, "TIME_OFF": 24.0,
            "TARGTEMP": 298.0, "GAPTEMP": 0.5,
            "TARGHUM": 0.005, "GAPHUM": 0.005,
            "PERFLO": 0.01, "HSEQUIP_SCALE_FACTOR": 20.00,
            "HSEQUIP": list(_DEFAULT_HSEQUIP),
        },
        3: {
            "name": "Commercial / Industrial",
            "FRC_URB": 0.95,
            "ZR": 10.0,
            "SIGMA_ZED": 4.0,
            "building_width": 20.0,
            "street_width": 20.0,
            "street_directions": [0.0, 90.0],
            "building_heights": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
            "building_percentages": [0.0, 0.0, 0.10, 0.25, 0.40, 0.25, 0.0],
            "CAPR": 1.0e6, "CAPB": 1.0e6, "CAPG": 1.4e6,
            "AKSR": 0.67, "AKSB": 0.67, "AKSG": 0.4004,
            "ALBR": 0.20, "ALBB": 0.20, "ALBG": 0.20,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            "COP": 3.5, "BLDAC_FRC": 1.0, "COOLED_FRC": 1.0,
            "PWIN": 0.2, "BETA": 0.75, "SW_COND": 1,
            "TIME_ON": 0.0, "TIME_OFF": 24.0,
            "TARGTEMP": 297.0, "GAPTEMP": 0.5,
            "TARGHUM": 0.005, "GAPHUM": 0.005,
            "PERFLO": 0.02, "HSEQUIP_SCALE_FACTOR": 36.00,
            "HSEQUIP": list(_DEFAULT_HSEQUIP),
        },
    }

    # Official WRF v4.8.0 WUDAPT Local Climate Zone (LCZ) defaults (URBPARM_LCZ.TBL)
    # Categories 1-10: urban built LCZs; 11: asphalt/paved
    _LCZ_SPECS = {
        1:  ("LCZ 1: Compact High-Rise",     0.95, 37.5, 4.0, 22.22, 20.0,  [40.0, 45.0, 50.0, 55.0, 60.0], [0.17, 0.21, 0.24, 0.21, 0.17], 0.2, 1, 0.01),
        2:  ("LCZ 2: Compact Mid-Rise",      0.90, 17.5, 3.0, 22.00, 14.0,  [15.0, 20.0],                   [0.50, 0.50],                   0.2, 1, 0.01),
        3:  ("LCZ 3: Compact Low-Rise",      0.85,  6.5, 1.0,  9.60,  5.2,  [5.0, 10.0],                    [0.72, 0.28],                   0.2, 1, 0.01),
        4:  ("LCZ 4: Open High-Rise",        0.65, 37.5, 1.0, 42.86, 50.0,  [40.0, 45.0, 50.0, 55.0, 60.0], [0.17, 0.21, 0.24, 0.21, 0.17], 0.2, 1, 0.01),
        5:  ("LCZ 5: Open Mid-Rise",         0.70, 17.5, 1.0, 26.25, 35.0,  [15.0, 20.0],                   [0.50, 0.50],                   0.2, 1, 0.01),
        6:  ("LCZ 6: Open Low-Rise",         0.60,  6.5, 1.0, 13.00, 13.0,  [5.0, 10.0],                    [0.72, 0.28],                   0.2, 1, 0.01),
        7:  ("LCZ 7: Lightweight Low-Rise",  0.85,  3.0, 1.0, 25.00,  3.33, [5.0],                          [1.00],                         0.2, 1, 0.01),
        8:  ("LCZ 8: Large Low-Rise",        0.85,  6.5, 1.0, 28.90, 32.5,  [5.0, 10.0],                    [0.72, 0.28],                   0.2, 1, 0.01),
        9:  ("LCZ 9: Sparsely Built",        0.30,  6.5, 1.0, 43.33, 43.3,  [5.0, 10.0],                    [0.72, 0.28],                   0.2, 1, 0.01),
        10: ("LCZ 10: Heavy Industry",       0.55, 10.0, 1.0, 23.80, 28.6,  [5.0, 10.0, 15.0],              [0.16, 0.68, 0.16],             0.2, 1, 0.01),
        11: ("LCZ 11: Asphalt / Paved",      1.00, 10.0, 1.0,  5.00, 100.0, [5.0],                          [1.00],                         0.0, 0, 0.00),
    }

    LCZ_DEFAULTS = {
        cat_id: {
            "name": name,
            "FRC_URB": frc,
            "ZR": zr,
            "SIGMA_ZED": sig_z,
            "building_width": bw,
            "street_width": sw,
            "street_directions": [0.0, 90.0],
            "building_heights": list(h_bins),
            "building_percentages": list(p_bins),
            "CAPR": 1.32e6, "CAPB": 1.54e6, "CAPG": 1.74e6,
            "AKSR": 1.54, "AKSB": 1.51, "AKSG": 0.82,
            "ALBR": 0.30, "ALBB": 0.30, "ALBG": 0.08,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            "COP": 4.0, "BLDAC_FRC": 1.0, "COOLED_FRC": 1.0,
            "PWIN": pwin, "BETA": 0.75, "SW_COND": sw_cond,
            "TIME_ON": 0.0, "TIME_OFF": 24.0,
            "TARGTEMP": 294.15, "GAPTEMP": 3.5,
            "TARGHUM": 0.005, "GAPHUM": 0.005,
            "PERFLO": perflo, "HSEQUIP_SCALE_FACTOR": 20.00,
            "HSEQUIP": list(_DEFAULT_HSEQUIP),
        }
        for cat_id, (name, frc, zr, sig_z, bw, sw, h_bins, p_bins, pwin, sw_cond, perflo) in _LCZ_SPECS.items()
    }

    def __init__(self, urban_category=3, custom_params=None, use_lcz=False):
        """
        Initialize the parameter dictionary.

        Parameters:
            urban_category (int): 1-3 for USGS categories (use_lcz=False), or
                1-11 for WUDAPT LCZ categories (use_lcz=True).
            custom_params (dict, optional): Custom overrides for any predefined parameter.
            use_lcz (bool): If True, load defaults from WRF URBPARM_LCZ.TBL.
        """
        table = self.LCZ_DEFAULTS if use_lcz else self.DEFAULTS
        if urban_category not in table:
            valid = sorted(table.keys())
            kind = "LCZ" if use_lcz else "USGS"
            raise ValueError(f"Invalid {kind} urban_category: {urban_category}. Must be one of {valid}.")

        self.category_id = urban_category
        self.use_lcz = bool(use_lcz)
        self.params = copy.deepcopy(table[urban_category])

        if custom_params:
            for key, val in custom_params.items():
                if key in self.params:
                    self.params[key] = copy.deepcopy(val)
                else:
                    raise KeyError(f"Attempting to set unknown parameter: {key}")
        self.validate()

    @classmethod
    def from_continuous_morphology(
        cls,
        base_lcz=2,
        h_mean=None,
        h_std=None,
        lp=None,
        lb=None,
        frc_urb=None,
        max_height=70.0,
        dz_u=5.0,
        overrides=None,
    ):
        """
        Constructs an UrbanParameters instance from continuous urban morphology
        descriptors (building height distribution + WRF NUDAPT/WUDAPT lp, lb, frc_urb).

        Uses WRF's param() equations (module_sf_bep_bem.F:2069-2070) to map
        (h_mean, lp, lb, frc_urb) -> (building_width B, street_width W):
            B = 2 * h_mean * lp / (lb - lp)
            W = 2 * h_mean * lp * ((frc_urb / lp) - 1) / (lb - lp)

        Parameters:
            base_lcz (int): Base WUDAPT LCZ class (1-10) for non-overridden thermal/HVAC defaults.
            h_mean (float, optional): Mean building height [m] (clamped to [dz_u, max_height]).
            h_std (float, optional): Building height standard deviation [m].
            lp (float, optional): Building plan area fraction lambda_p (0 < lp < frc_urb).
            lb (float, optional): Building surface-to-plan area ratio lambda_b (lb > lp).
            frc_urb (float, optional): Impervious urban fraction (0 < frc_urb <= 1).
            max_height (float): Maximum allowed discrete building height bin [m] (default 70.0 m).
            dz_u (float): Urban vertical grid resolution [m] (default 5.0 m).
            overrides (dict, optional): Additional thermal/radiative/HVAC parameter overrides.
        """
        inst = cls(urban_category=base_lcz, use_lcz=True)
        custom = {}

        frc = float(frc_urb) if frc_urb is not None else float(inst["FRC_URB"])
        custom["FRC_URB"] = float(np.clip(frc, 0.05, 1.0))

        # 1. Discretized truncated-normal height distribution on dz_u grid
        if h_mean is not None:
            h_m = float(np.clip(h_mean, dz_u, max_height))
            h_s = float(max(h_std if h_std is not None else 0.25 * h_m, 0.5))
            grid = np.arange(dz_u, max_height + 0.5 * dz_u, dz_u, dtype=float)
            weights = np.exp(-0.5 * ((grid - h_m) / h_s) ** 2)
            # Keep bins within +/- 2 sigma (or closest single bin) and >= 3% weight
            weights /= np.sum(weights)
            keep = weights >= 0.03
            if not np.any(keep):
                keep[int(np.argmin(np.abs(grid - h_m)))] = True
            h_bins = grid[keep]
            p_bins = weights[keep]
            # Limit to at most 6 active bins for compact runtime
            if len(h_bins) > 6:
                top_idx = np.sort(np.argsort(p_bins)[-6:])
                h_bins = h_bins[top_idx]
                p_bins = p_bins[top_idx]
            p_bins = p_bins / np.sum(p_bins)
            custom["building_heights"] = [float(x) for x in h_bins]
            custom["building_percentages"] = [float(x) for x in p_bins]
            eff_h = float(np.sum(h_bins * p_bins))
            custom["ZR"] = eff_h
            custom["SIGMA_ZED"] = float(np.sqrt(np.sum(p_bins * (h_bins - eff_h) ** 2)))
        else:
            eff_h = float(np.sum(np.array(inst["building_heights"]) * np.array(inst["building_percentages"])))

        # 2. WRF param() mapping (lp, lb, frc_urb, eff_h) -> (B, W)
        if lp is not None and lb is not None:
            lp_v = float(lp)
            lb_v = float(lb)
            frc_v = custom["FRC_URB"]
            if 0.0 < lp_v < frc_v and lb_v > lp_v:
                bs = 2.0 * eff_h * lp_v / (lb_v - lp_v)
                ws = 2.0 * eff_h * lp_v * ((frc_v / lp_v) - 1.0) / (lb_v - lp_v)
                if 1.5 <= bs <= 145.0 and 1.5 <= ws <= 145.0:
                    custom["building_width"] = float(bs)
                    custom["street_width"] = float(ws)

        if overrides:
            custom.update(overrides)

        return cls(urban_category=base_lcz, custom_params=custom, use_lcz=True)

    def validate(self):
        """Validates physical and structural consistency of urban parameters."""
        if len(self.params["building_heights"]) == 0:
            raise ValueError("building_heights must not be empty.")
        if len(self.params["building_heights"]) != len(self.params["building_percentages"]):
            raise ValueError("building_heights and building_percentages must have equal length.")
        if sum(self.params["building_percentages"]) <= 0.0:
            raise ValueError("building_percentages must sum to a positive value.")
        if len(self.params["HSEQUIP"]) != 24:
            raise ValueError("HSEQUIP must contain exactly 24 hourly values.")
        if len(self.params["street_directions"]) == 0:
            raise ValueError("street_directions must contain at least one street orientation.")
        for key in ("building_width", "street_width", "COP", "CAPR", "CAPB", "CAPG", "AKSR", "AKSB", "AKSG"):
            if self.params[key] <= 0.0:
                raise ValueError(f"Parameter {key} must be strictly positive, got {self.params[key]}.")
        for key in ("PWIN", "BETA", "BLDAC_FRC", "COOLED_FRC", "FRC_URB"):
            if not (0.0 <= self.params[key] <= 1.0):
                raise ValueError(f"Parameter {key} must be in [0, 1], got {self.params[key]}.")

    def __getitem__(self, key):
        """Enables dictionary-like parameter access: params['ALBR']"""
        return self.params[key]

    def __setitem__(self, key, value):
        """Enables dictionary-like parameter setting: params['ALBR'] = 0.25"""
        if key in self.params:
            self.params[key] = value
        else:
            raise KeyError(f"Parameter {key} is not predefined.")

    def to_json(self, file_path):
        """Saves current parameter configurations to a JSON file."""
        with open(file_path, "w") as f:
            json.dump(self.params, f, indent=4)

    @classmethod
    def from_json(cls, file_path, urban_category=3, use_lcz=False):
        """Loads parameter configurations from a JSON file."""
        with open(file_path, "r") as f:
            custom_params = json.load(f)
        return cls(urban_category=urban_category, custom_params=custom_params, use_lcz=use_lcz)
