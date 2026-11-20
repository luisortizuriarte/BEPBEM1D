import copy
import json

class UrbanParameters:
    """
    Manages parameters for the 1D BEP/BEM urban parameterization model.
    Maps directly to the options defined in the WRF URBPARM.TBL file.
    """
    
    # Class-level default parameters for the three USGS urban categories:
    # Category 1: Low Density Residential
    # Category 2: High Density Residential
    # Category 3: Commercial / Industrial
    DEFAULTS = {
        1: {
            "name": "Low Density Residential",
            "FRC_URB": 0.5,
            "ZR": 5.0,
            "SIGMA_ZED": 1.0,
            "building_width": 13.0,  # B
            "street_width": 30.0,    # W
            "street_directions": [0.0, 90.0],
            "building_heights": [5.0, 10.0, 15.0],
            "building_percentages": [0.15, 0.70, 0.15],
            
            # Thermal & Radiative properties
            "CAPR": 1.0e6, "CAPB": 1.0e6, "CAPG": 1.4e6,
            "AKSR": 0.67, "AKSB": 0.67, "AKSG": 0.4004,
            "ALBR": 0.20, "ALBB": 0.20, "ALBG": 0.20,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            
            # BEM / HVAC parameters
            "COP": 3.5,
            "BLDAC_FRC": 1.0,
            "COOLED_FRC": 1.0,
            "PWIN": 0.2,
            "BETA": 0.75,
            "SW_COND": 1,
            "TIME_ON": 0.0,
            "TIME_OFF": 24.0,
            "TARGTEMP": 298.0,
            "GAPTEMP": 0.5,
            "TARGHUM": 0.005,
            "GAPHUM": 0.005,
            "PERFLO": 0.01,
            "HSEQUIP_SCALE_FACTOR": 16.00,
            "HSEQUIP": [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25]
        },
        2: {
            "name": "High Density Residential",
            "FRC_URB": 0.9,
            "ZR": 7.5,
            "SIGMA_ZED": 3.0,
            "building_width": 17.0,  # B
            "street_width": 25.0,    # W
            "street_directions": [0.0, 90.0],
            "building_heights": [5.0, 10.0, 15.0, 20.0],
            "building_percentages": [0.00, 0.20, 0.60, 0.20],
            
            # Thermal & Radiative properties
            "CAPR": 1.0e6, "CAPB": 1.0e6, "CAPG": 1.4e6,
            "AKSR": 0.67, "AKSB": 0.67, "AKSG": 0.4004,
            "ALBR": 0.20, "ALBB": 0.20, "ALBG": 0.20,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            
            # BEM / HVAC parameters
            "COP": 3.5,
            "BLDAC_FRC": 1.0,
            "COOLED_FRC": 1.0,
            "PWIN": 0.2,
            "BETA": 0.75,
            "SW_COND": 1,
            "TIME_ON": 0.0,
            "TIME_OFF": 24.0,
            "TARGTEMP": 298.0,
            "GAPTEMP": 0.5,
            "TARGHUM": 0.005,
            "GAPHUM": 0.005,
            "PERFLO": 0.01,
            "HSEQUIP_SCALE_FACTOR": 20.00,
            "HSEQUIP": [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25]
        },
        3: {
            "name": "Commercial / Industrial",
            "FRC_URB": 0.95,
            "ZR": 10.0,
            "SIGMA_ZED": 4.0,
            "building_width": 20.0,  # B
            "street_width": 20.0,    # W
            "street_directions": [0.0, 90.0],
            "building_heights": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
            "building_percentages": [0.0, 0.0, 0.10, 0.25, 0.40, 0.25, 0.0],
            
            # Thermal & Radiative properties
            "CAPR": 1.0e6, "CAPB": 1.0e6, "CAPG": 1.4e6,
            "AKSR": 0.67, "AKSB": 0.67, "AKSG": 0.4004,
            "ALBR": 0.20, "ALBB": 0.20, "ALBG": 0.20,
            "EPSR": 0.90, "EPSB": 0.90, "EPSG": 0.95,
            "Z0R": 0.01, "Z0G": 0.01,
            "TRLEND": 293.00, "TBLEND": 293.00, "TGLEND": 293.00,
            
            # BEM / HVAC parameters
            "COP": 3.5,
            "BLDAC_FRC": 1.0,
            "COOLED_FRC": 1.0,
            "PWIN": 0.2,
            "BETA": 0.75,
            "SW_COND": 1,
            "TIME_ON": 0.0,
            "TIME_OFF": 24.0,
            "TARGTEMP": 297.0,
            "GAPTEMP": 0.5,
            "TARGHUM": 0.005,
            "GAPHUM": 0.005,
            "PERFLO": 0.02,
            "HSEQUIP_SCALE_FACTOR": 36.00,
            "HSEQUIP": [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25]
        }
    }

    def __init__(self, urban_category=3, custom_params=None):
        """
        Initialize the parameter dictionary.
        
        Parameters:
            urban_category (int): 1, 2, or 3 (corresponds to default USGS urban categories).
            custom_params (dict): Optional custom dictionary to override any default settings.
        """
        if urban_category not in self.DEFAULTS:
            raise ValueError(f"Invalid urban_category: {urban_category}. Must be 1, 2, or 3.")
            
        self.category_id = urban_category
        # Deep-copy defaults so mutating list fields never affects class DEFAULTS
        self.params = copy.deepcopy(self.DEFAULTS[urban_category])
        
        # Override with custom parameters if supplied
        if custom_params:
            for key, val in custom_params.items():
                if key in self.params:
                    self.params[key] = copy.deepcopy(val)
                else:
                    raise KeyError(f"Attempting to set unknown parameter: {key}")
        self.validate()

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
    def from_json(cls, file_path, urban_category=3):
        """Loads parameter configurations from a JSON file."""
        with open(file_path, "r") as f:
            custom_params = json.load(f)
        return cls(urban_category=urban_category, custom_params=custom_params)