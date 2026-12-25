# sqd_decoder.py
import csv
import json
import re
import sys
from decimal import Decimal, InvalidOperation



VERIFIED_SKUS = set("""
NF442L2 NF430L1 NQ442L2 NQ430L2
MH44BE MH50BE NC44S NC50S
EGB14015 EGB14020 EGB34015 EGB34020
EGB34025 EGB34050 EGB34070
QO120 QO220 QO230 HDL36150 HGL36100
NQMB2HJ N150MH PK27GTA NQFP15 NFFP15
NQ484L2 MH32BE NC32S QOH240
""".split())


# CATALOG-BACKED BREAKER AVAILABILITY

QH_AMPS = (15, 20, 25, 30)

E_FRAME_AMPS = {
    1: (
        15, 20, 25, 30, 35,
        40, 45, 50, 60, 70
    ),
    2: (
        15, 20, 25, 30, 35,
        40, 45, 50, 60, 70,
        80, 90, 100, 110, 125
    ),
    3: (
        15, 20, 25, 30, 35,
        40, 45, 50, 60, 70,
        80, 90, 100, 110, 125
    )
}


# Lower-voltage maximum rating,
# higher-voltage interrupting rating.

E_FRAME_RATINGS = {
    "EDB": (25, 18),
    "EGB": (65, 35),
    "EJB": (100, 65)
}


# Add catalog-listed QH and QHB breakers.

VERIFIED_SKUS.update(
    f"{family}{poles}{amps}"
    for family in ("QH", "QHB")
    for poles in (1, 2, 3)
    for amps in QH_AMPS
)


# Add catalog-listed standard E-frame breakers.

VERIFIED_SKUS.update(
    f"{family}{poles}4{amps:03d}"
    for family in E_FRAME_RATINGS
    for poles, amp_options in E_FRAME_AMPS.items()
    for amps in amp_options
)


BUS_AMPS = {
    "NQ": {
        "1": 100,
        "2": 225,
        "4": 400,
        "6": 600
    },
    "NF": {
        "1": 125,
        "2": 250,
        "4": 400,
        "6": 600,
        "8": 800
    }
}


ACCESSORIES = {
    "NQMB2HJ": {
        "type": "main_breaker_kit",
        "panel_family": "NQ",
        "kit_amps": 225,
        "breaker_frames": ["H", "J"]
    },
    "N150MH": {
        "type": "main_breaker_kit",
        "panel_family": "NF",
        "kit_amps": 150,
        "breaker_frames": ["H"]
    },
    "PK27GTA": {
        "type": "ground_bar",
        "terminals": 27
    },
    "NQFP15": {
        "type": "filler_plate_kit",
        "panel_family": "NQ",
        "units_per_kit": 15
    },
    "NFFP15": {
        "type": "filler_plate_kit",
        "panel_family": "NF",
        "units_per_kit": 15
    }
}


# =====================================================
# EXPANDED CATALOG COVERAGE
# =====================================================

VERIFIED_SKUS.update("""
NF442L2C MH56BE NC56S
MH80BE MH62BE NC80VS NC62VS
NQ472L4 NQ472L2 NQ430L1 QO320
JGL36225 JGL36150
LGL36400U31X
HJA36060U31X JJA36250U31X
HGA36100U31X HGA36150U31X JGA36250U31X
""".split())


CATALOG_PARTS = {

    # NF MAIN BREAKER KIT

    "N250MJ": {
        "type": "main_breaker_kit",
        "panel_family": "NF",
        "kit_amps": 250,
        "breaker_frames": ["J"]
    },

    # NQ POWERPACT L ADAPTER KIT

    "NQMB6PPL": {
        "type": "breaker_adapter_kit",
        "panel_family": "NQ",
        "compatible_bus_amps": [400, 600],
        "breaker_frames": ["L"],
        "possible_roles": [
            "main_breaker",
            "subfeed_breaker"
        ]
    },

    # WEATHERPROOF ENCLOSURES

    "MH56WP": {
        "type": "enclosure",
        "nema": "3R/5/12",
        "nema_types": ["3R", "5", "12"],
        "height_in": 56,
        "width_in": 20,
        "depth_in": 6.5,
        "includes_trim": True
    },

    # I-LINE INTERIORS

    "HCP32688": {
        "type": "panel_interior",
        "family": "I-LINE",
        "series": "HCP",
        "bus_amps": 800,
        "bus_material": "copper",
        "breaker_space_in": 63,
        "interior_main_type": "MLO",
        "required_box": "HC4268DB"
    },

    "HCP36866M": {
        "type": "panel_interior",
        "family": "I-LINE",
        "series": "HCP",
        "bus_amps": 600,
        "bus_material": "aluminum",
        "breaker_space_in": 72,
        "interior_main_type": "MCB",
        "includes_main_breaker": True,
        "required_box": "HC4286DB"
    },

    # I-LINE ENCLOSURES

    "HC4268DB": {
        "type": "enclosure",
        "panel_family": "I-LINE",
        "nema": "1",
        "width_in": 42,
        "height_in": 68,
        "depth_in": 9.5
    },

    "HC4286DB": {
        "type": "enclosure",
        "panel_family": "I-LINE",
        "nema": "1",
        "width_in": 42,
        "height_in": 86,
        "depth_in": 9.5
    },

    # I-LINE TRIMS

    "HCW68TS": {
        "type": "trim",
        "panel_family": "I-LINE",
        "nema": "1",
        "nominal_height_in": 68,
        "mounting": "surface"
    },

    "HCW86TS": {
        "type": "trim",
        "panel_family": "I-LINE",
        "nema": "1",
        "nominal_height_in": 86,
        "mounting": "surface"
    },

    # I-LINE ACCESSORIES

    "PK32DGTA": {
        "type": "ground_bar",
        "panel_family": "I-LINE",
        "material": "aluminum"
    },

    "HLN1BL": {
        "type": "blank_extension",
        "panel_family": "I-LINE",
        "side": "narrow",
        "coverage_in": 1.5,
        "units_per_kit": 3
    },

    "HLW1BL": {
        "type": "blank_extension",
        "panel_family": "I-LINE",
        "side": "wide",
        "coverage_in": 1.5,
        "units_per_kit": 3
    }
}

VERIFIED_SKUS.update(CATALOG_PARTS)


# =====================================================
# QO SPECIALTY BREAKER AVAILABILITY
# =====================================================

QO_SPECIAL_AMPS = {

    "VH": {
        1: [15, 20, 30, 40, 60],
        2: [15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100],
        3: [15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
    },

    "GFI": {
        1: [15, 20, 30],
        2: [15, 20, 25, 30, 35, 40, 45, 50, 60],
        3: [15, 20, 30, 40, 50]
    },

    "VHGFI": {
        1: [15, 20],
        2: [],
        3: []
    }
}

VERIFIED_SKUS.update(
    f"QO{poles}{amps}{suffix}"
    for suffix, pole_map in QO_SPECIAL_AMPS.items()
    for poles, amp_values in pole_map.items()
    for amps in amp_values
)


# =====================================================
# POWERPACT INTERRUPTING RATINGS
# =====================================================

POWERPACT_RATINGS = {

    "D": {"240": 25,  "480": 18,  "600": 14},
    "G": {"240": 65,  "480": 35,  "600": 18},
    "J": {"240": 100, "480": 65,  "600": 25},
    "L": {"240": 125, "480": 100, "600": 50},
    "R": {"240": 200, "480": 200, "600": 100}
}


# =====================================================
# ADDITIONAL VERIFIED COMPONENTS
# =====================================================

VERIFIED_SKUS.update("""
MH68BE NC68F
MH38BE NC38S
NQ442L4C NQ484L4C
NQ442L2C NQ454L2C NF454L1C
LGL36250U31X HDL36100
QOB120 QOB215 QOB220 QOB230 QOB3100
""".split())


CATALOG_PARTS.update({

    # QO LOAD CENTERS

    "QO124M100P": {
        "type": "load_center",
        "family": "QO",
        "phase": 1,
        "wires": 3,
        "nominal_voltage": "120/240",
        "bus_amps": 100,
        "bus_material": "copper",
        "pole_spaces": 24,
        "max_circuits": 34,
        "max_tandem_breakers": 10,
        "interior_main_type": "MCB",
        "main_breaker_amps": 100,
        "includes_main_breaker": True,
        "includes_enclosure": True,
        "includes_trim": False,
        "plug_on_neutral": True,
        "nema": "1",
        "catalog_sccr_ka": 22
    },

    # QO LOAD CENTER COVERS

    "QOC24US": {
        "type": "trim",
        "panel_family": "QO",
        "cover_spaces": 24,
        "nema": "1",
        "mounting": "surface"
    },

    "QOC24UF": {
        "type": "trim",
        "panel_family": "QO",
        "cover_spaces": 24,
        "nema": "1",
        "mounting": "flush"
    },

    # QO FILLER PLATES

    "QOFP": {
        "type": "filler_plate_kit",
        "panel_family": "QO",
        "units_per_kit": 1,
        "pole_spaces_per_unit": 1
    },

    # LEGACY LA-FRAME BREAKERS

    "LAL36300MB": {
        "type": "molded_case_breaker",
        "frame": "LA",
        "poles": 3,
        "amps": 300,
        "termination": "lug",
        "trip_type": "thermal_magnetic",
        "trip_setting_amps": 300,
        "short_handle": True,
        "interrupting_ka_by_voltage": {
            "240": 42,
            "480": 30,
            "600": 22
        }
    },

    # MAIN BREAKER ADAPTER KITS

    "NQMB4LA": {
        "type": "main_breaker_kit",
        "panel_family": "NQ",
        "kit_amps": 400,
        "breaker_frames": ["LA", "LH"]
    },

    # SERVICE ENTRANCE ACCESSORIES

    "NFHJLLC": {
        "type": "service_entrance_barrier_kit",
        "panel_family": "NF",
        "breaker_frames": ["H", "J"],
        "includes_line_lug_cover": True,
        "includes_neutral_bonding_strap": True
    }

})

VERIFIED_SKUS.update(CATALOG_PARTS)


# =====================================================
# QOB SPECIALTY BREAKER AVAILABILITY
# =====================================================

QOB_SPECIAL_AMPS = {

    "VH": {
        1: [15, 20, 25, 30, 40, 50, 60, 70],
        2: [15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100],
        3: [15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
    },

    "GFI": {
        1: [15, 20, 25, 30],
        2: [15, 20, 25, 30, 40, 50, 60],
        3: [15, 20, 30, 40, 50]
    },

    "VHGFI": {
        1: [15, 20, 25, 30],
        2: [],
        3: []
    }
}

VERIFIED_SKUS.update(
    f"QOB{poles}{amps}{suffix}"
    for suffix, pole_map in QOB_SPECIAL_AMPS.items()
    for poles, amp_values in pole_map.items()
    for amps in amp_values
)

def decode_extended_sqd_part(pn, decoded):

    # EXACT CATALOG COMPONENTS

    if pn in CATALOG_PARTS:
        return decoded(**CATALOG_PARTS[pn])

    # VENTED PANELBOARD TRIMS

    m = re.fullmatch(
        r"NC(\d{2})V(S|F)",
        pn
    )

    if m:
        return decoded(
            type="trim",
            nema="1",
            nominal_height_in=int(m[1]),
            mounting=(
                "surface" if m[2] == "S"
                else "flush"
            ),
            vented=True
        )

    # QO / QOB SPECIALTY BREAKERS

    m = re.fullmatch(
        r"(QOB|QO)([123])(\d{2,3})(VHGFI|GFI|VH)",
        pn
    )

    if m:

        family, poles, amps, suffix = m.groups()

        poles = int(poles)
        amps = int(amps)

        availability_table = (
            QOB_SPECIAL_AMPS if family == "QOB"
            else QO_SPECIAL_AMPS
        )

        properties = {
            "type": "branch_breaker",
            "family": family,
            "poles": poles,
            "amps": amps,
            "mounting": (
                "bolt_on" if family == "QOB"
                else "plug_on"
            ),
            "special_features": (
                ["GFI"] if "GFI" in suffix
                else []
            )
        }

        # CONFIRM CATALOG AVAILABILITY

        if amps not in availability_table[suffix][poles]:

            return decoded(
                **properties,
                decode_status="pattern_only",
                catalog_issue=(
                    "Suffix/pole/amp combination not "
                    "confirmed in decoder catalog table."
                )
            )

        # DETERMINE VOLTAGE RATING

        if "GFI" in suffix:

            voltage = {
                1: "120",
                2: "120/240",
                3: "208Y/120"
            }[poles]

        else:

            voltage = (
                "240" if poles == 3
                else "120/240"
            )

        # SPECIAL APPLICATION RESTRICTIONS

        if suffix == "GFI" and poles == 2 and amps == 60:

            properties["application_note"] = (
                "For 208V or 240V two-wire loads only. "
                "No load neutral connection."
            )

        # RETURN DECODED BREAKER

        return decoded(
            **properties,
            interrupting_ka_by_voltage={
                voltage: (
                    22 if suffix.startswith("VH")
                    else 10
                )
            }
        )

    # UNCONFIRMED L-FRAME PART NUMBER

    if pn == "LJ36400U31X":

        return decoded(
            type="molded_case_breaker",
            frame="L",
            poles=3,
            amps=400,
            decode_status="pattern_only",
            candidate_part_number="LJA36400U31X",
            catalog_issue=(
                "I-Line termination code A "
                "appears to be missing."
            )
        )

    # POWERPACT H / J / L BREAKERS

    m = re.fullmatch(
        r"([HJL])([DGJLR])([LA])([23])6(\d{3})(U31X|U44X)?",
        pn
    )

    if m:

        (
            frame,
            level,
            termination,
            poles,
            amps,
            trip_suffix
        ) = m.groups()

        if frame == "L" and (
            level == "D"
            or poles != "3"
            or not trip_suffix
        ):
            return None

        electronic = bool(trip_suffix)

        # I-LINE BREAKER MOUNTING SPACE

        mounting_space_in = None

        if termination == "A":

            if frame == "H":

                mounting_space_in = (
                    3.0
                    if poles == "2" and level in ("D", "G")
                    else 4.5
                )

            elif frame == "J":

                mounting_space_in = 4.5

            elif frame == "L":

                mounting_space_in = 6.0

        return decoded(
            type="molded_case_breaker",
            frame=frame,
            poles=int(poles),
            amps=int(amps),
            termination=(
                "iline" if termination == "A"
                else "lug"
            ),
            mounting_space_in=mounting_space_in,
            trip_type=(
                "electronic" if electronic
                else "thermal_magnetic"
            ),
            trip_suffix=trip_suffix,
            trip_setting_amps=(
                None if electronic
                else int(amps)
            ),
            interrupting_ka_by_voltage=(
                POWERPACT_RATINGS[level]
            )
        )

    return None

# =====================================================
# NQ / NF CATALOG LOOKUP
# =====================================================

NQ_NF_PARTS = {}


# =====================================================
# PANELBOARD INTERIORS
# =====================================================

# Family, phase, amp code, copper spaces,
# aluminum spaces, bus amperage

INTERIOR_ROWS = [
    ("NQ", 1, 1, [18, 30], [18, 30], 100),
    ("NQ", 1, 2, [30, 42, 72, 84], [30, 42, 72, 84], 225),
    ("NQ", 1, 4, [30, 42, 54, 84], [30, 42, 54], 400),
    ("NQ", 1, 6, [30, 42, 54, 84], [], 600),

    ("NQ", 3, 1, [18, 30], [18, 30], 100),
    ("NQ", 3, 2, [30, 42, 54, 72, 84], [30, 42, 54, 72, 84], 225),
    ("NQ", 3, 4, [30, 42, 54, 72, 84], [30, 42, 54, 72], 400),
    ("NQ", 3, 6, [30, 42, 54, 72, 84], [], 600),

    ("NF", 3, 1, [18, 30, 42, 54], [18, 30], 125),
    ("NF", 3, 2, [30, 42, 54, 66], [30, 42, 54, 66], 250),
    ("NF", 3, 4, [30, 42, 54, 66, 84], [30, 42, 54, 66, 84], 400),
    ("NF", 3, 6, [30, 42, 54, 66, 84], [], 600)
]

for family, phase, code, copper_spaces, aluminum_spaces, amps in INTERIOR_ROWS:

    for material, spaces_list in (
        ("copper", copper_spaces),
        ("aluminum", aluminum_spaces)
    ):

        for spaces in spaces_list:

            prefix = family + ("4" if phase == 3 else "")
            suffix = "C" if material == "copper" else ""

            pn = f"{prefix}{spaces}L{code}{suffix}"

            NQ_NF_PARTS[pn] = dict(
                type="panel_interior",
                family=family,
                phase=phase,
                wires=4 if phase == 3 else 3,
                pole_spaces=spaces,
                bus_amps=amps,
                bus_material=material,
                interior_main_type="MLO",
                max_ac_voltage=(
                    "240" if family == "NQ"
                    else "600Y/347"
                )
            )


# =====================================================
# STANDARD AND WEATHERPROOF ENCLOSURES
# =====================================================

for height in (
    26, 32, 38, 44, 50, 56,
    62, 68, 74, 80, 86
):

    for suffix in ("", "BE"):

        NQ_NF_PARTS[f"MH{height}{suffix}"] = dict(
            type="enclosure",
            nema="1",
            height_in=height,
            width_in=20,
            depth_in=5.75,
            blank_endwalls=suffix == "BE"
        )

    NQ_NF_PARTS[f"MH{height}WP"] = dict(
        type="enclosure",
        nema="3R/5/12",
        nema_types=["3R", "5", "12"],
        height_in=height,
        width_in=20,
        depth_in=6.5,
        includes_trim=True
    )


# =====================================================
# DEEP ENCLOSURES
# =====================================================

for height in (62, 68, 74, 80, 86):

    NQ_NF_PARTS[f"MH{height}D9"] = dict(
        type="enclosure",
        nema="1",
        height_in=height,
        width_in=20,
        depth_in=8.75,
        blank_endwalls=True
    )

    NQ_NF_PARTS[f"MH{height}D9VWP"] = dict(
        type="enclosure",
        nema="3R",
        height_in=height,
        width_in=26,
        depth_in=8.75,
        vented=True,
        includes_trim=True
    )


# =====================================================
# PANELBOARD TRIMS
# =====================================================

TRIM_ROWS = [
    ((26, 32, 38, 44, 50, 56, 62, 74), False, "", ("", "HR")),

    ((50, 56, 62, 68, 74, 80, 86), True, "", ("", "HR")),

    ((50, 56), True, "3P", ("",)),

    ((62, 68, 74, 80, 86), True, "3P", ("", "HR")),

    ((62, 68, 74, 80, 86, 92), True, "3PNF", ("", "HR"))
]

for heights, vented, latch_suffix, hinged_options in TRIM_ROWS:

    for height in heights:

        for mount in ("F", "S"):

            for hinge in hinged_options:

                pn = (
                    f"NC{height}"
                    f"{'V' if vented else ''}"
                    f"{mount}"
                    f"{latch_suffix}"
                    f"{hinge}"
                )

                NQ_NF_PARTS[pn] = dict(
                    type="trim",
                    nema="1",
                    nominal_height_in=height,
                    mounting=(
                        "surface" if mount == "S"
                        else "flush"
                    ),
                    vented=vented,
                    hinged=bool(hinge),
                    three_point_latch=bool(latch_suffix)
                )

                if latch_suffix == "3PNF":

                    NQ_NF_PARTS[pn]["panel_family"] = "NF"


# =====================================================
# NEUTRAL KITS
# =====================================================

for family, rating_pairs in [
    ("NQ", [(1, 100), (2, 225), (4, 400)]),
    ("NF", [(1, 125), (2, 250), (4, 400)])
]:

    for code, amps in rating_pairs:

        NQ_NF_PARTS[f"{family}NL{code}"] = dict(
            type="neutral_kit",
            panel_family=family,
            neutral_percent=200,
            compatible_bus_amps=[amps]
        )

        if code in (1, 2):

            NQ_NF_PARTS[f"{family}N{code}CU"] = dict(
                type="neutral_kit",
                panel_family=family,
                neutral_percent=100,
                neutral_material="copper",
                compatible_bus_amps=[amps]
            )

    NQ_NF_PARTS[f"{family}N6CU"] = dict(
        type="neutral_kit",
        panel_family=family,
        neutral_percent=100,
        neutral_material="copper",
        compatible_bus_amps=[400, 600]
    )

NQ_NF_PARTS["NQNL2ACCY"] = dict(
    type="neutral_kit",
    panel_family="NQ",
    neutral_percent=200,
    compatible_bus_amps=[225],
    accessory_variant=True
)


# =====================================================
# FEED-THROUGH LUG KITS
# =====================================================

for code, amps in [(2, 225), (4, 400)]:

    for variant, spaces in [
        ("L", [30, 42]),
        ("H", [54, 72, 84])
    ]:

        NQ_NF_PARTS[f"NQFTL{code}{variant}"] = dict(
            type="feed_through_lug_kit",
            panel_family="NQ",
            kit_amps=amps,
            compatible_pole_spaces=spaces
        )

for amps in (125, 250, 400):

    NQ_NF_PARTS[f"NF{amps}FTL"] = dict(
        type="feed_through_lug_kit",
        panel_family="NF",
        kit_amps=amps
    )


# =====================================================
# SUBFEED LUG KITS
# =====================================================

for amps in (125, 250, 400):

    NQ_NF_PARTS[f"NF{amps}SFL"] = dict(
        type="subfeed_lug_kit",
        panel_family="NF",
        kit_amps=amps
    )

for code, amps in [(1, 100), (2, 225), (4, 400)]:

    NQ_NF_PARTS[f"NQSFL{code}"] = dict(
        type="subfeed_lug_kit",
        panel_family="NQ",
        kit_amps=amps
    )


# =====================================================
# ADDITIONAL MAIN BREAKER KITS
# =====================================================

for pn, family, amps, frames in [
    ("NQMB2Q", "NQ", 225, ["Q"]),
    ("N400M", "NF", 400, ["LA", "LH"])
]:

    NQ_NF_PARTS[pn] = dict(
        type="main_breaker_kit",
        panel_family=family,
        kit_amps=amps,
        breaker_frames=frames
    )

NQ_NF_PARTS["N600MPPL"] = dict(
    type="breaker_adapter_kit",
    panel_family="NF",
    compatible_bus_amps=[400, 600],
    breaker_frames=["L"],
    possible_roles=[
        "main_breaker",
        "subfeed_breaker"
    ]
)


# =====================================================
# SERVICE ENTRANCE BARRIER KITS
# =====================================================

BARRIER_ROWS = [
    ("NQHJQLLC", "NQ", ["H", "J", "Q"]),
    ("NQLALLC", "NQ", ["LA", "LH"]),
    ("NQPPLLLC", "NQ", ["L"]),

    ("NFHJLLC", "NF", ["H", "J"]),
    ("NFLALLC", "NF", ["LA", "LH"]),
    ("NFPPLLLC", "NF", ["L"]),
    ("NFPPPLLC", "NF", ["P"]),
    ("NFEDBS", "NF", ["E"])
]

for pn, family, frames in BARRIER_ROWS:

    NQ_NF_PARTS[pn] = dict(
        type="service_entrance_barrier_kit",
        panel_family=family,
        breaker_frames=frames,
        includes_line_lug_cover=True,
        includes_neutral_bonding_strap=True
    )


# =====================================================
# RAIL EXTENSIONS
# =====================================================

for family, extensions in [
    ("NQ", [6, 12, 18, 24]),
    ("NF", [6, 12, 18])
]:

    for inches in extensions:

        NQ_NF_PARTS[f"{family}{inches}RDE"] = dict(
            type="rail_extension_kit",
            panel_family=family,
            extension_in=inches
        )


# =====================================================
# GROUND BARS
# =====================================================

NQ_NF_PARTS["PK27GTACU"] = dict(
    type="ground_bar",
    material="copper",
    terminals=27,
    compatible_panel_families=["NQ", "NF"]
)


# =====================================================
# INTEGRATED SURGE PROTECTION DEVICES
# =====================================================

SPD_ROWS = [
    ("01", 1, 3, "120/240", [80, 100, 120, 160, 200, 240]),

    ("02", 3, 4, "208Y/120", [80, 100, 120, 160, 200, 240]),

    ("03", 3, 4, "240/120_HIGH_LEG_DELTA", [240])
]

for code, phase, wires, voltage, amps_list in SPD_ROWS:

    for surge_ka in amps_list:

        pn = f"SSP{code}SBA{surge_ka // 10:02d}D"

        NQ_NF_PARTS[pn] = dict(
            type="surge_protection_device",
            panel_family="NQ",
            phase=phase,
            wires=wires,
            nominal_voltage=voltage,
            surge_ka=surge_ka
        )


# =====================================================
# REGISTER CATALOG PARTS
# =====================================================

CATALOG_PARTS.update(NQ_NF_PARTS)
VERIFIED_SKUS.update(NQ_NF_PARTS)

# =====================================================
# I-LINE CATALOG LOOKUP
# =====================================================

ILINE_PARTS = {}


def add_iline_interior(
    pn, series, amps, inches, material,
    main_type, boxes, neutral=False
):

    props = dict(
        type="panel_interior",
        family="I-LINE",
        series=series,
        bus_amps=amps,
        bus_material=material,
        breaker_space_in=inches,
        main_poles=3,
        max_ac_voltage="600",
        interior_main_type=main_type,
        includes_neutral=neutral,
        includes_main_breaker=main_type == "MCB",
        standard_box=boxes[0],
        compatible_boxes=list(boxes)
    )

    if main_type == "MCB":

        props["main_breaker_amps"] = amps
        props["main_breaker_mounting"] = "vertical"

        props["factory_main_breaker_part_number"] = {
            400: "LAP36400MB",
            600: "MGP36600",
            800: "MGP36800"
        }[amps]

    elif main_type == "UNIVERSAL":

        props["possible_main_types"] = [
            "MLO",
            "MCB"
        ]

        props["requires_main_device"] = True

    ILINE_PARTS[pn] = props


# =====================================================
# HCJ MAIN LUG INTERIORS
# =====================================================

for prefix, inches, height in [
    ("HCJ1448", 27, 48),
    ("HCJ2373", 45, 73),
    ("HCJ3273", 63, 73),
    ("HCJ5091", 99, 91)
]:

    boxes = (
        f"HC32{height}DB9",
        f"HCJ32{height}WP"
    )

    for code, amps in [
        (4, 400),
        (6, 600),
        (8, 800)
    ]:

        pn = f"{prefix}{code}"

        material = (
            "copper"
            if pn in ("HCJ23738", "HCJ50918")
            else "aluminum"
        )

        add_iline_interior(
            pn, "HCJ", amps, inches,
            material, "MLO", boxes
        )

        if (
            prefix in ("HCJ1448", "HCJ3273")
            and amps in (400, 600)
        ):

            add_iline_interior(
                pn + "CU", "HCJ", amps, inches,
                "copper", "MLO", boxes
            )


# =====================================================
# HCJ FACTORY MAIN BREAKER INTERIORS
# =====================================================

for pn, amps, inches, height, material in [
    ("HCJ14734M", 400, 27, 73, "aluminum"),
    ("HCJ23734M", 400, 45, 73, "aluminum"),

    ("HCJ18736MP", 600, 36, 73, "aluminum"),
    ("HCJ18738MP", 800, 36, 73, "aluminum"),

    ("HCJ36916MP", 600, 72, 91, "aluminum"),
    ("HCJ36918MP", 800, 72, 91, "copper"),

    ("HCJ41914M", 400, 81, 91, "aluminum"),
    ("HCJ41914MCU", 400, 81, 91, "copper")
]:

    add_iline_interior(
        pn, "HCJ", amps, inches,
        material, "MCB",
        (
            f"HC32{height}DB9",
            f"HCJ32{height}WP"
        )
    )


# =====================================================
# HCP MAIN LUG INTERIORS
# =====================================================

for prefix, inches, height in [
    ("HCP1450", 27, 50),
    ("HCP2359", 45, 59),
    ("HCP3268", 63, 68),
    ("HCP5086", 99, 86)
]:

    for code, amps in [
        ("4", 400),
        ("6", 600),
        ("8", 800),
        ("12N", 1200)
    ]:

        add_iline_interior(
            prefix + code,
            "HCP",
            amps,
            inches,
            "copper" if amps >= 800 else "aluminum",
            "MLO",
            (
                f"HC42{height}DB",
                f"HC42{height}WP"
            ),
            neutral=amps == 1200
        )


# =====================================================
# HCP FACTORY MAIN BREAKER INTERIORS
# =====================================================

for prefix, inches, height in [
    ("HCP1868", 36, 68),
    ("HCP3686", 72, 86)
]:

    for code, amps in [
        (6, 600),
        (8, 800)
    ]:

        add_iline_interior(
            f"{prefix}{code}M",
            "HCP",
            amps,
            inches,
            "copper" if amps == 800 else "aluminum",
            "MCB",
            (
                f"HC42{height}DB",
                f"HC42{height}WP"
            )
        )


# =====================================================
# UNIVERSAL INTERIORS
# =====================================================

add_iline_interior(
    "HCP54868SU",
    "HCP-SU",
    800,
    54,
    "copper",
    "UNIVERSAL",
    ("HC2686DB", "HC2886WP")
)

add_iline_interior(
    "HCR548612U",
    "HCR-U",
    1200,
    108,
    "copper",
    "UNIVERSAL",
    ("HC4486DB", "HC4486WP")
)


# =====================================================
# ENCLOSURES AND TRIMS
# =====================================================

for series, width, heights, trim_prefix, box_suffix in [
    ("HCJ", 32, (48, 73, 91), "HCM", "DB9"),
    ("HCP", 42, (50, 59, 68, 86), "HCW", "DB"),
    ("HCR-U", 44, (86,), "HCR", "DB")
]:

    for height in heights:

        box = f"HC{width}{height}{box_suffix}"

        ILINE_PARTS[box] = dict(
            type="enclosure",
            panel_family="I-LINE",
            compatible_series=[series],
            nema="1",
            width_in=width,
            height_in=height,
            depth_in=9.5,
            includes_trim=False
        )

        # STANDARD AND DOOR TRIMS

        for mounting_code in ("F", "S"):

            for door_suffix in ("", "D"):

                pn = (
                    f"{trim_prefix}{height}"
                    f"T{mounting_code}{door_suffix}"
                )

                ILINE_PARTS[pn] = dict(
                    type="trim",
                    panel_family="I-LINE",
                    compatible_series=[series],
                    nema="1",
                    nominal_height_in=height,
                    mounting=(
                        "flush"
                        if mounting_code == "F"
                        else "surface"
                    ),
                    includes_door=bool(door_suffix),
                    compatible_boxes=[box]
                )

        # WEATHERPROOF ENCLOSURES

        wp = (
            f"HCJ32{height}WP"
            if series == "HCJ"
            else f"HC{width}{height}WP"
        )

        outdoor_width, depth = {
            "HCJ": (32, 9.5),
            "HCP": (43.19, 12.95),
            "HCR-U": (45.19, 14.63)
        }[series]

        ILINE_PARTS[wp] = dict(
            type="enclosure",
            panel_family="I-LINE",
            compatible_series=[series],
            nema="3R/5/12",
            nema_types=["3R", "5", "12"],
            width_in=outdoor_width,
            height_in=height,
            depth_in=depth,
            includes_trim=True
        )


# =====================================================
# HCP-SU ENCLOSURES AND TRIMS
# =====================================================

ILINE_PARTS["HC2686DB"] = dict(
    type="enclosure",
    panel_family="I-LINE",
    compatible_series=["HCP-SU", "I-LINE-COMBO"],
    nema="1",
    width_in=26,
    height_in=86,
    depth_in=9.5,
    includes_trim=False
)

ILINE_PARTS["HC2886WP"] = dict(
    type="enclosure",
    panel_family="I-LINE",
    compatible_series=["HCP-SU"],
    nema="3R/12",
    nema_types=["3R", "12"],
    width_in=28,
    height_in=86,
    depth_in=13,
    includes_trim=True
)

# This enclosure is listed for the Combo panel,
# rather than the HCP-SU interior.

ILINE_PARTS["HC2686WP"] = dict(
    type="enclosure",
    panel_family="I-LINE",
    compatible_series=["I-LINE-COMBO"],
    nema="3R/5/12",
    nema_types=["3R", "5", "12"],
    includes_trim=True
)

for mount in ("F", "S"):

    for suffix in ("4P", "HR"):

        ILINE_PARTS[f"HC2686T{mount}{suffix}"] = dict(
            type="trim",
            panel_family="I-LINE",
            compatible_series=["HCP-SU", "I-LINE-COMBO"],
            nema="1",
            nominal_height_in=86,
            mounting=(
                "flush" if mount == "F"
                else "surface"
            ),
            includes_door=suffix == "HR",
            hinged=suffix == "HR",
            compatible_boxes=["HC2686DB"]
        )


# =====================================================
# ALUMINUM NEUTRAL KITS
# =====================================================

for series, prefix, ratings in [
    (
        "HCJ", "HC",
        [(2, 225), (4, 400), (6, 600), (8, 800)]
    ),
    (
        "HCP", "HCW",
        [(4, 400), (6, 600), (8, 800), (12, 1200)]
    )
]:

    for code, amps in ratings:

        ILINE_PARTS[f"{prefix}{code}SN"] = dict(
            type="neutral_kit",
            panel_family="I-LINE",
            compatible_series=[series],
            kit_amps=amps,
            neutral_material="aluminum",
            lug_material="aluminum"
        )

for pn, series, amps in [
    ("HCPSU8SN", "HCP-SU", 800),
    ("HCWM12SN", "HCR-U", 1200)
]:

    ILINE_PARTS[pn] = dict(
        type="neutral_kit",
        panel_family="I-LINE",
        compatible_series=[series],
        kit_amps=amps,
        neutral_material="aluminum",
        lug_material="aluminum"
    )


# =====================================================
# COPPER NEUTRALS WITH ALUMINUM LUGS
# =====================================================

for series, prefix, codes in [
    ("HCJ", "HC", (6, 8)),
    ("HCP", "HCP", (4, 6, 8, 12)),
    ("HCP-SU", "HCPSU", (8,)),
    ("HCR-U", "HCR", (12,))
]:

    for code in codes:

        ILINE_PARTS[f"{prefix}{code}SNALCU"] = dict(
            type="neutral_kit",
            panel_family="I-LINE",
            compatible_series=[series],
            kit_amps=code * 100,
            neutral_material="copper",
            lug_material="aluminum"
        )


# =====================================================
# COPPER NEUTRALS WITH COPPER LUGS
# =====================================================

for series, prefix, codes in [
    ("HCJ", "HC", (6, 8)),
    ("HCP", "HCW", (4, 6, 8, 12)),
    ("HCP", "HCP", (12,)),
    ("HCP-SU", "HCPSU", (8,)),
    ("HCR-U", "HCR", (12,))
]:

    for code in codes:

        ILINE_PARTS[f"{prefix}{code}SNCU"] = dict(
            type="neutral_kit",
            panel_family="I-LINE",
            compatible_series=[series],
            kit_amps=code * 100,
            neutral_material="copper",
            lug_material="copper"
        )


# =====================================================
# GROUND BARS
# =====================================================

for pn, material in [
    ("PK32DGTA", "aluminum"),
    ("PK32DGTACU", "copper")
]:

    ILINE_PARTS[pn] = dict(
        type="ground_bar",
        panel_family="I-LINE",
        material=material,
        compatible_series=[
            "HCJ",
            "HCP",
            "HCP-SU",
            "HCR-U",
            "I-LINE-COMBO"
        ]
    )


# =====================================================
# FILLER PLATE KITS
# =====================================================

for pn, inches, units in [
    ("HNM1BL", 1.5, 3),
    ("HNM4BL", 4.5, 5)
]:

    ILINE_PARTS[pn] = dict(
        type="filler_plate_kit",
        panel_family="I-LINE",
        coverage_in=inches,
        units_per_kit=units
    )


# =====================================================
# BLANK EXTENSIONS
# =====================================================

for pn, side, inches, units, electronic in [
    ("HLN1BL", "narrow", 1.5, 3, False),
    ("HLW1BL", "wide", 1.5, 3, False),

    ("HLN4BL", "narrow", 4.5, 5, False),
    ("HLW4BL", "wide", 4.5, 5, False),

    ("HLN4EBL", "narrow", 4.5, 5, True),
    ("HLW4EBL", "wide", 4.5, 5, True)
]:

    ILINE_PARTS[pn] = dict(
        type="blank_extension",
        panel_family="I-LINE",
        side=side,
        coverage_in=inches,
        units_per_kit=units,
        electronic_trip_access=electronic,
        compatible_breaker_frames=(
            ["H", "J"] if electronic else None
        )
    )


# =====================================================
# SERVICE ENTRANCE BARRIER KITS
# =====================================================

for pn, series, frames in [
    ("ILBFMHCJHULC", ["HCJ"], ["H", "J"]),

    ("ILBFMHCPHJULC", ["HCP", "HCP-SU"], ["H", "J"]),

    ("ILBFMHCPLULC", ["HCP", "HCP-SU"], ["LA", "LH", "L"]),

    ("ILBFMHCPMPULC", ["HCP", "HCP-SU"], ["M", "P"]),

    ("ILBFMHCRLULC", ["HCR-U"], ["LA", "LH", "L"]),

    ("ILBFMHCRMULC", ["HCR-U"], ["M"]),

    ("ILBFMHCRPULC", ["HCR-U"], ["P"]),

    ("ILBFMHCRRULC", ["HCR-U"], ["R"])
]:

    ILINE_PARTS[pn] = dict(
        type="service_entrance_barrier_kit",
        panel_family="I-LINE",
        compatible_series=series,
        breaker_frames=frames,
        main_breaker_mounting="backfed"
    )


# =====================================================
# SUBFEED LUG KITS
# =====================================================

for pn, amps, inches, series in [
    ("S33930", 1200, 15, ["HCR-U"]),

    ("S33931", 1200, 9, ["HCP", "HCP-SU", "HCR-U"])
]:

    ILINE_PARTS[pn] = dict(
        type="subfeed_lug_kit",
        panel_family="I-LINE",
        kit_amps=amps,
        mounting_space_in=inches,
        compatible_series=series,
        poles=3,
        possible_roles=["main_lug", "subfeed_lug"]
    )


# =====================================================
# I-LINE SURGE PROTECTION DEVICES
# =====================================================

for prefix, voltage, wires, ratings in [
    ("HL2", "208Y/120", 4, (120, 160, 240)),
    ("HL4", "480Y/277", 4, (120, 160, 240)),
    ("HL6", "240_DELTA", 3, (240,)),
    ("HL5", "480_DELTA", 3, (240,)),
    ("HR2", "208Y/120", 4, (240,)),
    ("HR4", "480Y/277", 4, (120, 240)),
    ("HR5", "480_DELTA", 3, (240,)),
    ("HR8", "600Y/347", 4, (160, 240))
]:

    for surge_ka in ratings:

        pn = f"{prefix}IMA{surge_ka // 10:02d}C"

        ILINE_PARTS[pn] = dict(
            type="surge_protection_device",
            panel_family="I-LINE",
            nominal_voltage=voltage,
            phase=3,
            wires=wires,
            surge_ka=surge_ka,
            mounting_space_in=13.5
        )

        # C1 SUFFIX: UL TYPE 1

        if prefix in ("HL2", "HL4", "HL5", "HR8"):

            ILINE_PARTS[pn + "1"] = {
                **ILINE_PARTS[pn],
                "spd_type": 1
            }

        # C SUFFIX: UL TYPE 2

        ILINE_PARTS[pn]["spd_type"] = 2


# =====================================================
# REGISTER VERIFIED I-LINE PARTS
# =====================================================

CATALOG_PARTS.update(ILINE_PARTS)
VERIFIED_SKUS.update(ILINE_PARTS)


# =====================================================
# UNCONFIRMED HCP-SU TRIM VARIANTS
# =====================================================

for mount in ("F", "S"):

    candidate = f"HC2686T{mount}4P"
    alias = f"HC2686T{mount}4AP"

    CATALOG_PARTS[alias] = {
        **ILINE_PARTS[candidate],
        "decode_status": "pattern_only",
        "candidate_part_number": candidate,
        "catalog_issue": (
            "HCP-SU 4AP trim suffix not confirmed."
        )
    }

# =====================================================
# QO / HOM LOAD CENTER CATALOG
# =====================================================

LOAD_CENTER_PARTS = {}


def add_load_center(
    pn, family, spaces, circuits, mains,
    bus, main, *, phase=1, pon=True,
    cover=True, ground=False, outdoor=False,
    mounting=None, covers=(), convertible=True,
    qwik=False, feed_through=False
):

    props = dict(
        type="load_center",
        family=family,
        phase=phase,
        pole_spaces=spaces,
        max_circuits=circuits,
        max_tandem_breakers=circuits - spaces,
        mains_amps=mains,
        bus_amps=bus,
        bus_material="copper" if family == "QO" else "aluminum",
        interior_main_type="MCB" if main == "M" else "MLO",
        includes_main_breaker=main == "M",
        includes_enclosure=True,
        includes_trim=cover,
        includes_ground_bar=ground,
        plug_on_neutral=pon,
        convertible_mains=convertible,
        qwik_grip=qwik,
        feed_through_lugs=feed_through,
        value_pack=False,
        nema="3R" if outdoor else "1"
    )

    if main == "M":
        props["main_breaker_amps"] = mains

    if phase == 1:

        props.update(
            wires=3,
            nominal_voltage="120/240",
            catalog_sccr_ka=(
                22 if main == "M"
                else (65 if family == "QO" else 10)
            )
        )

    else:

        props["supported_voltages"] = [
            "208Y/120",
            "240/120_HIGH_LEG",
            "240_DELTA"
        ]

    if mounting:
        props["mounting"] = mounting

    if not cover:
        props["compatible_covers"] = list(covers)

    LOAD_CENTER_PARTS[pn] = props


# =====================================================
# QO COVER COMPATIBILITY
# =====================================================

QO_COVER_GROUPS = {
    str(size): [
        f"QOC{size}UF",
        f"QOC{size}US"
    ]
    for size in (12, 16, 24, 30, 40, 42)
}

QO_COVER_GROUPS.update({

    "20U100": ["QOC20U100F", "QOC20U100S"],
    "30C": ["QOC30U125C"],
    "32": ["QOC32UF"],

    "30M": [
        "QOC30UF",
        "QOC30US",
        "QOCMF30UCW"
    ],

    "42M": [
        "QOC42UF",
        "QOC42US",
        "QOCMF42UCW"
    ],

    "54": ["QOC54UF", "QOCMF54UCW"],
    "54F": ["QOC54UF"],
    "342MQ": ["QOC342MQF", "QOC342MQS"]
})


# =====================================================
# SINGLE-PHASE QO LOAD CENTERS
# =====================================================

# Main, mains rating, suffix,
# (physical spaces, maximum circuits, cover group)

QO_SINGLE_ROWS = [

    # MAIN LUG

    ("L", 125, "PG", [
        (12,24,"16"), (16,24,"24"),
        (20,24,"20U100"), (24,34,"24"),
        (30,34,"30C"), (32,38,"32")
    ]),

    ("L", 200, "PG", [
        (12,24,"30M"), (24,36,"30M"),
        (30,40,"30M"), (40,60,"40")
    ]),

    ("L", 225, "PG", [
        (42,52,"42M"), (54,64,"54")
    ]),

    # MAIN BREAKER

    ("M", 100, "P", [
        (12,24,"12"), (16,24,"20U100"),
        (20,24,"20U100"), (24,34,"24"),
        (32,38,"32")
    ]),

    ("M", 125, "P", [
        (24,34,"24"), (32,38,"32")
    ]),

    ("M", 150, "P", [
        (20,30,"30M"), (24,36,"30M"),
        (30,40,"30M"), (32,40,"40")
    ]),

    ("M", 200, "P", [
        (20,30,"30M"), (24,36,"30M"),
        (30,40,"30M"), (40,60,"40"),
        (42,52,"42M"), (54,72,"54")
    ]),

    ("M", 225, "P", [
        (40,60,"42M"), (42,52,"42M")
    ]),

    # QWIK-GRIP

    ("L", 125, "PQG", [(24,34,"24")]),
    ("L", 200, "PQG", [(30,40,"30")]),

    ("L", 225, "PQG", [
        (42,52,"42"), (54,64,"54F")
    ]),

    ("M", 200, "PQ", [
        (30,40,"30"), (42,52,"42"),
        (54,64,"54F")
    ]),

    # FACTORY INCLUDED COVERS

    ("L", 125, "PGC", [
        (12,24,None), (20,24,None), (24,34,None)
    ]),

    ("L", 200, "PGC", [(30,40,None)]),

    ("L", 225, "PGC", [
        (42,52,None), (54,64,None)
    ]),

    ("M", 100, "PC", [
        (12,24,None), (16,24,None),
        (20,24,None), (24,34,None),
        (32,38,None)
    ]),

    ("M", 150, "PC", [
        (30,40,None), (42,52,None)
    ]),

    ("M", 200, "PC", [
        (30,40,None), (40,60,None),
        (42,52,None), (54,72,None),
        (60,72,None)
    ]),

    ("M", 200, "PQC", [(42,52,None)]),

    # NEMA 3R MAIN LUG

    ("L", 125, "PGRB", [
        (12,24,None), (16,24,None),
        (24,34,None)
    ]),

    ("L", 200, "PGRB", [
        (12,24,None), (30,40,None),
        (40,60,None)
    ]),

    ("L", 225, "PGRB", [(42,52,None)]),

    # NEMA 3R MAIN BREAKER

    ("M", 100, "PRB", [
        (12,24,None), (16,24,None),
        (20,24,None), (24,34,None)
    ]),

    ("M", 125, "PRB", [(24,34,None)]),

    ("M", 150, "PRB", [
        (20,30,None), (30,40,None)
    ]),

    ("M", 200, "PRB", [
        (20,30,None), (30,40,None),
        (40,60,None), (42,52,None)
    ]),

    ("M", 225, "PRB", [(42,52,None)])
]


for main, mains, suffix, entries in QO_SINGLE_ROWS:

    for spaces, circuits, group in entries:

        pn = f"QO1{spaces:02d}{main}{mains}{suffix}"

        add_load_center(
            pn, "QO", spaces, circuits, mains,
            125 if mains <= 125 else 225,
            main,
            cover=group is None,
            covers=QO_COVER_GROUPS.get(group, []),
            ground="G" in suffix,
            outdoor=suffix.endswith("RB"),
            qwik="Q" in suffix,
            mounting=(
                "combination"
                if suffix.endswith("C")
                else None
            )
        )


# =====================================================
# THREE-PHASE QO LOAD CENTERS
# =====================================================

# Part number, spaces, mains, main type,
# cover group, outdoor version available

QO_THREE_ROWS = [

    ("QO312L125G", 12, 125, "L", "16", True),
    ("QO320L125G", 20, 125, "L", "24", True),
    ("QO324L125G", 24, 125, "L", "24", False),
    ("QO318L200G", 18, 200, "L", "30", True),
    ("QO330L200G", 30, 200, "L", "30", True),
    ("QO342L225G", 42, 225, "L", "42", True),

    ("QO327M100", 27, 100, "M", "30", True),
    ("QO330MQ125", 30, 125, "M", "342MQ", True),
    ("QO330MQ150", 30, 150, "M", "342MQ", True),
    ("QO342MQ150", 42, 150, "M", "342MQ", False),
    ("QO330MQ200", 30, 200, "M", "342MQ", True),
    ("QO342MQ200", 42, 200, "M", "342MQ", True),
    ("QO342MQ225", 42, 225, "M", "342MQ", True)
]


for pn, spaces, mains, main, group, has_rb in QO_THREE_ROWS:

    add_load_center(
        pn, "QO", spaces, spaces, mains,
        None, main,
        phase=3,
        pon=False,
        cover=False,
        covers=QO_COVER_GROUPS[group],
        ground=main == "L",
        convertible=main == "M"
    )

    if has_rb:

        add_load_center(
            pn + "RB", "QO",
            spaces, spaces, mains,
            None, main,
            phase=3,
            pon=False,
            ground=main == "L",
            outdoor=True,
            convertible=main == "M"
        )


# =====================================================
# HOMELINE FIXED MAIN LUG LOAD CENTERS
# =====================================================

for prefix, spaces, circuits, mains, suffixes in [

    ("HOM24L70", 2, 4, 70, ("F", "S", "RB")),
    ("HOM612L100", 6, 12, 100, ("F", "S", "RB")),
    ("HOM48L125", 4, 8, 125, ("GC", "GRB"))

]:

    for suffix in suffixes:

        add_load_center(
            prefix + suffix,
            "HOM", spaces, circuits,
            mains, mains, "L",
            pon=False,
            convertible=False,
            ground="G" in suffix,
            outdoor=suffix.endswith("RB"),
            mounting={
                "F": "flush",
                "S": "surface",
                "GC": "combination"
            }.get(suffix)
        )


# =====================================================
# HOMELINE CONVERTIBLE LOAD CENTERS
# =====================================================

# Main, mains rating, suffix, physical spaces.
# Each listed model supports twice its physical spaces.

HOM_ROWS = [

    # NEMA 1 MAIN LUG

    ("L", 125, "PC", [8,12,16,20,30]),
    ("L", 225, "PC", [30,40,42,60]),
    ("L", 125, "PGC", [8,12,20,24]),
    ("L", 225, "PGC", [16,20,30,40,42]),

    # NEMA 1 MAIN BREAKER

    ("M", 100, "PC", [8,12,20,24,30]),
    ("M", 125, "PC", [24,30]),
    ("M", 150, "PC", [30]),
    ("M", 200, "PC", [20,30,40,42,60]),
    ("M", 225, "PC", [42]),

    # QWIK-GRIP

    ("L", 125, "PQGC", [24,30]),
    ("L", 225, "PQGC", [30,40,42]),
    ("M", 100, "PQC", [20]),
    ("M", 200, "PQC", [30,40,42]),

    # NEMA 3R

    ("L", 125, "PRB", [8,12,20,24]),
    ("L", 225, "PRB", [16,20,30,40,42]),

    ("M", 100, "PRB", [8,12,20]),
    ("M", 125, "PRB", [8,12,24]),
    ("M", 150, "PRB", [30]),
    ("M", 200, "PRB", [20,30,40])
]


for main, mains, suffix, space_options in HOM_ROWS:

    for spaces in space_options:

        circuits = spaces * 2

        pn = f"HOM{spaces}{circuits}{main}{mains}{suffix}"

        add_load_center(
            pn, "HOM", spaces, circuits,
            mains,
            125 if mains <= 125 else 225,
            main,
            ground="G" in suffix,
            outdoor=suffix.endswith("RB"),
            qwik="Q" in suffix,
            mounting=(
                "combination"
                if suffix.endswith("C")
                else None
            )
        )


# MODELS WITHOUT TANDEM CAPACITY

for pn, main, mains in [

    ("HOM12L225PRB", "L", 225),
    ("HOM12M200PRB", "M", 200)

]:

    add_load_center(
        pn, "HOM", 12, 12,
        mains, 225, main,
        outdoor=True
    )


# FACTORY FEED-THROUGH LUG MODELS

for mains, bus in [(150, 150), (200, 225)]:

    add_load_center(
        f"HOM816M{mains}PFTRB",
        "HOM", 8, 16,
        mains, bus, "M",
        outdoor=True,
        feed_through=True
    )


# =====================================================
# VALUE PACKS
# =====================================================

# Base part number, included 1P 20A breakers,
# included 2P 30A breakers, Qwik-Grip assembly kit.

for base, one_pole, two_pole, qwik_kit in [

    ("HOM1224L125PGC", 2, 0, False),
    ("HOM3060L225PGC", 3, 2, False),
    ("HOM2040M100PC", 2, 1, False),
    ("HOM2448M100PC", 3, 2, False),
    ("HOM3060M150PC", 3, 2, False),
    ("HOM2040M200PC", 3, 2, False),
    ("HOM3060M200PC", 3, 2, False),
    ("HOM4080M200PC", 3, 2, False),
    ("HOM2040M100PQC", 2, 1, True),
    ("HOM3060M200PQC", 3, 2, True),
    ("HOM4080M200PQC", 2, 1, True),
    ("HOM1224M125PRB", 3, 2, False),
    ("HOM3060M200PRB", 3, 2, False),
    ("QO142M200PQC", 3, 2, True)

]:

    family = LOAD_CENTER_PARTS[base]["family"]

    bundled = [

        {
            "part_number": family + code,
            "quantity": qty
        }

        for code, qty in [
            ("120", one_pole),
            ("230", two_pole)
        ]

        if qty
    ]

    if qwik_kit:

        bundled.append({
            "part_number": "PKQGA",
            "quantity": 1
        })

    LOAD_CENTER_PARTS[base + "VP"] = {

        **LOAD_CENTER_PARTS[base],

        "value_pack": True,
        "base_part_number": base,
        "included_components": bundled
    }


# =====================================================
# QO / HOM ACCESSORIES
# =====================================================

# QO COVERS

for group, covers in QO_COVER_GROUPS.items():

    for pn in covers:

        mounting = (
            "mono_flat" if pn.startswith("QOCMF")
            else "combination" if pn.endswith("C")
            else "flush" if pn.endswith("F")
            else "surface"
        )

        LOAD_CENTER_PARTS[pn] = {

            **CATALOG_PARTS.get(pn, {}),

            "type": "trim",
            "panel_family": "QO",
            "nema": "1",
            "mounting": mounting
        }


# GROUND BARS

for pn, terminals in [

    ("PK3GTA1", 3),
    ("PK4GTA", 4),
    ("PK7GTA", 7),
    ("PK9GTA", 9),
    ("PK15GTA", 15),
    ("PK18GTA", 18),
    ("PK23GTA", 23),
    ("PK27GTA", 27),
    ("PK15GTAL", 15),
    ("PK23GTAL", 23)

]:

    LOAD_CENTER_PARTS[pn] = dict(
        type="ground_bar",
        terminals=terminals
    )


for pn in ("PKGTALP1", "PKGTALP2", "PKGTALP3"):

    LOAD_CENTER_PARTS[pn] = dict(
        type="ground_bar_kit"
    )


LOAD_CENTER_PARTS.update({

    "LK100AN": dict(
        type="lug_kit",
        amps=100
    ),

    "PKQGA": dict(
        type="qwik_grip_kit"
    ),

    "HOMFP": dict(
        type="filler_plate_kit",
        panel_family="HOM",
        units_per_kit=5,
        pole_spaces_per_unit=1
    )
})


# =====================================================
# QOM MAIN BREAKER CONVERSION KITS
# =====================================================

for frame, prefix, options in [

    ("QOM1", "QOM", (
        50,60,70,80,90,100,110,125
    )),

    ("QOM2", "QOM2", (
        100,125,150,175,200,225
    ))

]:

    for amps in options:

        LOAD_CENTER_PARTS[f"{prefix}{amps}VH"] = dict(

            type="main_breaker_kit",
            frame=frame,
            poles=2,
            amps=amps,
            kit_amps=amps,
            compatible_families=["QO", "HOM"],
            includes_main_breaker=True,

            interrupting_ka_by_voltage={
                "120/240": 22
            }
        )


# MAIN LUG CONVERSION KITS

for pn, amps, frame in [

    ("QOL125", 125, "QOM1"),
    ("QOL125VD", 125, "QOM1"),
    ("QOL225", 225, "QOM2")

]:

    LOAD_CENTER_PARTS[pn] = dict(
        type="main_lug_kit",
        kit_amps=amps,
        frame=frame,
        compatible_families=["QO", "HOM"]
    )


# =====================================================
# HOMELINE BRANCH BREAKERS
# =====================================================

# Suffix, poles, amperages, special features,
# neutral connection type.

HOM_BREAKER_ROWS = [

    ("", 1, (
        15,20,25,30,40,50
    ), [], None),

    ("", 2, (
        15,20,25,30,35,40,45,50,60,
        70,80,90,100,110,125
    ), [], None),

    ("BB", 2, (
        150,175,200
    ), [], None),

    ("GFI", 1, (
        15,20
    ), ["GFI"], "pigtail"),

    ("GFI", 2, (
        15,20,25,30,35,40,45,50
    ), ["GFI"], "pigtail"),

    ("PGFI", 1, (
        15,20
    ), ["GFI"], "plug_on_neutral"),

    ("CAFI", 1, (
        15,20
    ), ["CAFI"], "pigtail"),

    ("CAFI", 2, (
        15,20
    ), ["CAFI"], "pigtail"),

    ("PCAFI", 1, (
        15,20
    ), ["CAFI"], "plug_on_neutral"),

    ("PAF", 1, (
        15,20
    ), ["CAFI"], "plug_on_neutral"),

    ("DF", 1, (
        15,20
    ), ["CAFI", "GFI"], "pigtail"),

    ("PDF", 1, (
        15,20
    ), ["CAFI", "GFI"], "plug_on_neutral"),

    ("PAFGF", 1, (
        15,20
    ), ["CAFI", "GFI"], "plug_on_neutral"),

    ("EPD", 1, (
        20,
    ), ["EPD"], "pigtail"),

    ("EPD", 2, (
        20,30,40,50
    ), ["EPD"], "pigtail")
]


for suffix, poles, options, features, neutral in HOM_BREAKER_ROWS:

    for amps in options:

        voltage = (
            "120"
            if poles == 1 or suffix == "CAFI"
            else "120/240"
        )

        LOAD_CENTER_PARTS[f"HOM{poles}{amps}{suffix}"] = dict(

            type="branch_breaker",
            family="HOM",
            poles=poles,
            amps=amps,
            mounting="plug_on",

            pole_spaces=4 if suffix == "BB" else poles,

            special_features=list(features),
            neutral_connection=neutral,

            interrupting_ka_by_voltage={
                voltage: 10
            }
        )


# =====================================================
# TANDEM AND QUAD BREAKERS
# =====================================================

def add_tandem(
    pn, family, spaces, circuits,
    pon_compatible=None
):

    LOAD_CENTER_PARTS[pn] = dict(

        type=(
            "tandem_breaker"
            if spaces == 1
            else "quad_breaker"
        ),

        family=family,
        pole_spaces=spaces,
        mounting="plug_on",

        circuits=[
            {
                "poles": p,
                "amps": a
            }
            for p, a in circuits
        ],

        interrupting_ka_by_voltage={
            "120/240": 10
        }
    )

    if pon_compatible is not None:

        LOAD_CENTER_PARTS[pn]["pon_compatible"] = pon_compatible


# STANDARD TANDEMS

for prefix, family, pairs, pon in [

    ("QOT", "QO", [
        (15,15), (15,20), (20,20)
    ], False),

    ("QO", "QO", [
        (15,15), (15,20), (20,20),
        (20,30), (30,20)
    ], True),

    ("HOMT", "HOM", [
        (15,15), (15,20), (20,20),
        (30,15), (30,20)
    ], None)

]:

    for a, b in pairs:

        add_tandem(
            f"{prefix}{a}{b}",
            family,
            1,
            [(1,a), (1,b)],
            pon
        )


# HOM QUAD: TWO 1P BREAKERS AND ONE 2P BREAKER

for outer, inner_options in [

    (15, (15,20,30,40,50)),
    (20, (20,25,30,40,50))

]:

    for inner in inner_options:

        add_tandem(
            f"HOMT{outer}{outer}2{inner}",
            "HOM",
            2,
            [
                (1,outer),
                (2,inner),
                (1,outer)
            ]
        )


# HOM QUAD: TWO 2P BREAKERS

for outer, inner_options in [

    (15, (15,20,25,30,40,50)),
    (20, (20,25,30,40,50)),
    (25, (25,30,40,50)),
    (30, (30,40,50))

]:

    for inner in inner_options:

        add_tandem(
            f"HOMT2{outer}2{inner}",
            "HOM",
            2,
            [(2,outer), (2,inner)]
        )


LOAD_CENTER_PARTS["QOTHT"] = dict(
    type="handle_tie",
    panel_family="QO"
)


LOAD_CENTER_PARTS["QO20303020"] = dict(

    type="tandem_breaker_kit",
    family="QO",
    pole_spaces=2,

    included_components=[

        {
            "part_number": "QO2030",
            "quantity": 1
        },

        {
            "part_number": "QO3020",
            "quantity": 1
        },

        {
            "part_number": "QOTHT",
            "quantity": 1
        }
    ]
)


# =====================================================
# CATALOG REVIEW FLAGS
# =====================================================

# Known discontinued products remain decodable.

for pn in [

    "QO154L225PGC",
    "QO154M200PQ",
    "HOM1632L125PC",
    "HOM1632L225PGC",
    "HOM1632L225PRB",
    "HOM816M125PRB",
    "HOM4284M200PQC"

]:

    LOAD_CENTER_PARTS[pn]["commercial_status"] = "discontinued"


# REGISTER CATALOG-CHECKED PART NUMBERS

CATALOG_PARTS.update(LOAD_CENTER_PARTS)
VERIFIED_SKUS.update(LOAD_CENTER_PARTS)


# POSSIBLE INCORRECT OR UNCONFIRMED PART NUMBERS

for pn, candidate in [

    ("QP342MQ150", "QO342MQ150"),
    ("HOM3030M150PCVP", "HOM3060M150PCVP"),
    ("QO130L200PQ", "QO130L200PQG"),
    ("HOM2150", "HOM2150BB"),
    ("HOM2175", "HOM2175BB"),
    ("HOM2200", "HOM2200BB")

]:

    CATALOG_PARTS[pn] = dict(

        type=LOAD_CENTER_PARTS[candidate]["type"],
        decode_status="pattern_only",
        candidate_part_number=candidate,

        catalog_issue=(
            "Exact SKU not confirmed; "
            "candidate may differ."
        )
    )


for pn in [

    "QO120L200PQ",
    "QO142L200PQ",
    "QO154L200PQ",
    "QOC54US",
    "QOCMF40UCW"

]:

    CATALOG_PARTS[pn] = dict(

        type=(
            "trim"
            if pn.startswith("QOC")
            else "load_center"
        ),

        decode_status="pattern_only",

        catalog_issue=(
            "Exact SKU in builder not catalog-confirmed."
        )
    )

def decode_sqd_part(part_number):

    pn = part_number.strip().upper()

    result = {
        "manufacturer": "SQD",
        "part_number": pn
    }

    def decoded(**properties):

        return {
            **result,
            "decode_status": (
                "verified"
                if pn in VERIFIED_SKUS
                else "pattern_only"
            ),
            **properties
        }

    # =================================================
    # EXACT CATALOG LOOKUP
    # =================================================

    if pn in CATALOG_PARTS:

        return decoded(**CATALOG_PARTS[pn])


    # =================================================
    # NF HINGED THREE-POINT TRIM SUFFIX REVIEW
    # =================================================

    m = re.fullmatch(r"NC(\d{2})V([FS])HR3PNF", pn)

    if m:

        candidate = f"NC{m[1]}V{m[2]}3PNFHR"

        if candidate in NQ_NF_PARTS:

            return decoded(
                **NQ_NF_PARTS[candidate],
                decode_status="pattern_only",
                candidate_part_number=candidate,
                catalog_issue=(
                    "NF hinged three-point trim suffix order "
                    "is not catalog-confirmed. Confirm candidate."
                )
            )

    # ACCESSORIES
    if pn in ACCESSORIES:
        return decoded(**ACCESSORIES[pn])

    # NQ / NF PANELBOARD INTERIORS
    m = re.fullmatch(
        r"(NQ|NF)4(\d{2,3})L([12468])(C?)",
        pn
    )

    if m:
        family, spaces, code, copper = m.groups()
        bus = BUS_AMPS[family].get(code)

        if bus and (bus < 600 or copper):
            return decoded(
                type="panel_interior",
                family=family,
                phase=3,
                wires=4,
                pole_spaces=int(spaces),
                bus_amps=bus,
                bus_material=(
                    "copper" if copper else "aluminum"
                ),
                interior_main_type="MLO",
                max_ac_voltage=(
                    "240" if family == "NQ"
                    else "600Y/347"
                )
            )

    # PANELBOARD ENCLOSURES
    m = re.fullmatch(r"MH(\d{2})BE", pn)

    if m:
        return decoded(
            type="enclosure",
            nema="1",
            height_in=int(m[1]),
            width_in=20,
            depth_in=5.75,
            blank_endwalls=True
        )

    # PANELBOARD TRIMS
    m = re.fullmatch(r"NC(\d{2})(S|F)", pn)

    if m:
        return decoded(
            type="trim",
            nema="1",
            nominal_height_in=int(m[1]),
            mounting=(
                "surface" if m[2] == "S" else "flush"
            )
        )


    # EDB / EGB / EJB STANDARD E-FRAME BRANCH BREAKERS

    m = re.fullmatch(
        r"(EDB|EGB|EJB)([123])4(\d{3})",
        pn
    )

    if m:

        family, poles, amps = m.groups()

        poles = int(poles)
        amps = int(amps)

        if amps in E_FRAME_AMPS[poles]:

            low_voltage_ka, high_voltage_ka = (
                E_FRAME_RATINGS[family]
            )

            ratings = (
                {
                    "120": low_voltage_ka,
                    "120/240": high_voltage_ka,
                    "240": high_voltage_ka,
                    "277": high_voltage_ka
                }
                if poles == 1
                else {
                    "120": low_voltage_ka,
                    "120/240": low_voltage_ka,
                    "240": low_voltage_ka,
                    "480Y/277": high_voltage_ka
                }
            )

            return decoded(
                type="branch_breaker",
                family=family,
                poles=poles,
                amps=amps,
                mounting="bolt_on",
                interrupting_ka_by_voltage=ratings
            )


    # QH / QHB HIGH-INTERRUPTING BRANCH BREAKERS

    m = re.fullmatch(
        r"(QHB|QH)([123])(\d{2})",
        pn
    )

    if m:

        family, poles, amps = m.groups()

        poles = int(poles)
        amps = int(amps)

        if amps in QH_AMPS:

            return decoded(
                type="branch_breaker",
                family=family,
                poles=poles,
                amps=amps,
                mounting=(
                    "bolt_on"
                    if family == "QHB"
                    else "plug_on"
                ),
                interrupting_ka_by_voltage=(
                    {"240": 65}
                    if poles == 3
                    else {"120/240": 65}
                )
            )


    # QOH HIGH-INTERRUPTING BRANCH BREAKERS

    m = re.fullmatch(
        r"QOH2(\d{2,3})",
        pn
    )

    if m:

        amps = int(m[1])

        if amps in (
            40, 45, 50, 60, 70,
            80, 90, 100, 110, 125
        ):

            lifecycle = {}

            if pn == "QOH240":

                lifecycle = {
                    "commercial_status": "discontinued",
                    "discontinued_date": "2023-06-30"
                }

            return decoded(
                type="branch_breaker",
                family="QOH",
                poles=2,
                amps=amps,
                mounting="plug_on",
                interrupting_ka_by_voltage={
                    "120/240": 42
                },
                **lifecycle
            )


    # QO / QOB STANDARD BRANCH BREAKERS
    m = re.fullmatch(
        r"(QOB|QO)([123])(\d{2,3})",
        pn
    )

    if m:
        family, poles, amps = m.groups()

        return decoded(
            type="branch_breaker",
            family=family,
            poles=int(poles),
            amps=int(amps),
            mounting=(
                "bolt_on" if family == "QOB"
                else "plug_on"
            ),
            interrupting_ka_by_voltage=(
                {"240": 10}
                if poles == "3"
                else {"120/240": 10}
            )
        )

    # EXTENDED CATALOG AND PART NUMBER DECODING

    extended_result = decode_extended_sqd_part(
        pn,
        decoded
    )

    if extended_result is not None:
        return extended_result

    # UNKNOWN PART NUMBER
    return {
        **result,
        "type": "unknown",
        "decode_status": "unknown"
    }


# CSV COLUMN IDENTIFICATION

ALIASES = {
    "part_number": {
        "product", "partnumber", "catalognumber",
        "part", "sku", "item"
    },
    "designation": {
        "designation", "panel", "mark",
        "tag", "equipment"
    },
    "quantity": {
        "quantity", "qty", "count", "units"
    }
}


def normalize_header(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def decode_bom(csv_path, column_map=None):

    result = {
        "equipment": {},
        "unassigned": []
    }

    with open(
        csv_path,
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)
        headers = reader.fieldnames or []

        if len(headers) != len(set(headers)):
            raise ValueError(
                "Duplicate CSV column names."
            )

        columns = {}

        for field, aliases in ALIASES.items():

            if column_map and field in column_map:
                matches = [
                    h for h in headers
                    if h == column_map[field]
                ]
            else:
                matches = [
                    h for h in headers
                    if normalize_header(h) in aliases
                ]

            if len(matches) != 1:
                raise ValueError(
                    f"Confirm CSV column for "
                    f"{field}: {matches}"
                )

            columns[field] = matches[0]

        if len(set(columns.values())) != len(columns):
            raise ValueError(
                "One CSV column cannot represent "
                "multiple fields."
            )

        # DECODE EACH CSV ROW
        for row in reader:

            if None in row:
                raise ValueError(
                    f"Malformed CSV row {reader.line_num}"
                )

            if not any(
                v and v.strip() for v in row.values()
            ):
                continue

            pn = (
                row[columns["part_number"]] or ""
            ).strip()

            designation = (
                row[columns["designation"]] or ""
            ).strip()

            try:
                qty = Decimal(
                    (row[columns["quantity"]] or "").strip()
                )

                if (
                    not qty.is_finite()
                    or qty <= 0
                    or qty != qty.to_integral_value()
                ):
                    raise ValueError

            except (InvalidOperation, ValueError):
                raise ValueError(
                    f"Invalid quantity on row "
                    f"{reader.line_num}"
                ) from None

            if not pn:
                raise ValueError(
                    f"Missing part number on row "
                    f"{reader.line_num}"
                )

            item = {
                **decode_sqd_part(pn),
                "raw_part_number": pn,
                "quantity": int(qty),
                "source_row": reader.line_num
            }

            if designation:
                result["equipment"].setdefault(
                    designation, []
                ).append(item)
            else:
                result["unassigned"].append(item)

    return result


if __name__ == "__main__":

    result = decode_bom(sys.argv[1])

    print(json.dumps(result, indent=2))
