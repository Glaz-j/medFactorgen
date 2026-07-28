"""MIMIC-IV item and code maps for the CV-ICU MCRD pipeline."""

from __future__ import annotations

from typing import Dict, List


DX_PREFIXES: Dict[str, List[str]] = {
    "cad_ami": ["410", "411", "412", "413", "414", "I20", "I21", "I22", "I23", "I24", "I25"],
    "heart_failure": ["428", "I50"],
    "cardiogenic_shock": ["78551", "R570"],
    "cardiac_arrest": ["4275", "I46"],
    "aortic_disease": ["441", "I71"],
    "strict_ad": ["4410", "44100", "44101", "44102", "44103", "I710"],
}

# Broad procedure flags are cohort descriptors only. They are not used as model inputs.
PROC_PREFIXES: Dict[str, List[str]] = {
    "cardiac_great_vessel_procedure": [
        # ICD-9 procedure families: heart valves, coronary procedures, other cardiac,
        # and selected great-vessel procedures.
        "35",
        "36",
        "37",
        "38",
        "39",
        # ICD-10-PCS root systems commonly covering heart and great vessels.
        "02",
        "03",
        "04",
        "05",
    ],
}

CHARTEVENT_ITEMS: Dict[int, str] = {
    220045: "heart_rate",
    220210: "resp_rate",
    220277: "spo2",
    223761: "temperature_f",
    223762: "temperature_c",
    220050: "sbp_invasive",
    220051: "dbp_invasive",
    220052: "map_invasive",
    220179: "sbp_noninvasive",
    220180: "dbp_noninvasive",
    220181: "map_noninvasive",
    223835: "fio2",
    220339: "peep",
    224684: "tidal_volume_set",
    224685: "tidal_volume_observed",
    224686: "tidal_volume_spontaneous",
    224687: "minute_volume",
    224688: "vent_resp_rate_set",
    224689: "vent_resp_rate_spontaneous",
    224690: "vent_resp_rate_total",
    224696: "plateau_pressure",
    224697: "mean_airway_pressure",
    226512: "weight_kg",
    224639: "weight_kg",
}

LAB_ITEMS: Dict[int, str] = {
    50803: "bicarbonate_blood_gas",
    50813: "lactate",
    50818: "paco2",
    50820: "ph",
    50821: "pao2",
    50822: "potassium_whole_blood",
    50868: "anion_gap",
    50882: "bicarbonate",
    50885: "bilirubin_total",
    50893: "calcium_total",
    50902: "chloride",
    50912: "creatinine",
    50931: "glucose",
    50960: "magnesium",
    50970: "phosphate",
    50971: "potassium",
    50983: "sodium",
    51006: "bun",
    51221: "hematocrit",
    51222: "hemoglobin",
    51237: "inr",
    51265: "platelets",
    51274: "pt",
    51275: "ptt",
    51300: "wbc",
    51301: "wbc",
}

INVASIVE_VENT_PROCEDURE_ITEMS = {
    225792: "invasive_ventilation",
}

NONINVASIVE_VENT_PROCEDURE_ITEMS = {
    225794: "noninvasive_ventilation",
}

RRT_PROCEDURE_ITEMS = {
    225441: "hemodialysis",
    225802: "crrt",
    225803: "cvvhd",
    225805: "peritoneal_dialysis",
    225809: "cvvhdf",
    225955: "scuf",
}

VASOPRESSOR_INPUT_ITEMS = {
    221289: "epinephrine",
    221653: "dobutamine",
    221662: "dopamine",
    221749: "phenylephrine",
    221906: "norepinephrine",
    221986: "milrinone",
    222315: "vasopressin",
    229617: "epinephrine",
    229630: "phenylephrine",
    229631: "phenylephrine",
    229632: "phenylephrine",
}

URINE_OUTPUT_ITEMS = {
    226559: "foley",
    226560: "void",
    226566: "urine_and_gu_irrigant_out",
    226627: "or_urine",
    226631: "pacu_urine",
    227489: "gu_irrigant_urine_volume_out",
}

