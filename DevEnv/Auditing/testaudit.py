# testaudit.py
import json
import time
from pathlib import Path
from collections import Counter

from sqd_decoder import decode_bom, decode_sqd_part


# =====================================================
# AUDIT TEST CONTROLS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MANUFACTURER = "SQD"

RUN_CSV_AUDITS = True
RUN_DECODER_TESTS = True

# None processes every CSV in the Auditing folder.
# Specify filenames to process only selected CSVs.
#
# CSV_FILES = ["CS.csv", "EP.csv"]

CSV_FILES = None

PRINT_FULL_JSON = False
PRINT_SUMMARY = True
PRINT_REVIEW_ITEMS = True

SAVE_JSON = True

OUTPUT_DIR = BASE_DIR / "decoded_boms"


# =====================================================
# CSV COLUMN MAPPING
# =====================================================

COLUMN_MAP = None

# Default manual mapping for all CSV files:
#
# COLUMN_MAP = {
#     "part_number": "Product",
#     "designation": "Designation",
#     "quantity": "Quantity"
# }


# Individual CSV mapping overrides:

COLUMN_MAPS = {}

# Example:
#
# COLUMN_MAPS = {
#     "EP.csv": {
#         "part_number": "Catalog Number",
#         "designation": "Panel",
#         "quantity": "Qty"
#     }
# }


# =====================================================
# CSV FILE DISCOVERY
# =====================================================

def get_csv_files():

    if CSV_FILES is not None:

        return [
            BASE_DIR / filename
            for filename in CSV_FILES
        ]

    return sorted(
        (
            path
            for path in BASE_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".csv"
        ),
        key=lambda path: path.name.lower()
    )


# =====================================================
# ITEM COLLECTION
# =====================================================

def get_all_items(result):

    return [
        item
        for items in result["equipment"].values()
        for item in items
    ] + result.get("unassigned", [])


# =====================================================
# REVIEW ITEM IDENTIFICATION
# =====================================================

def requires_review(item):

    return bool(
        item["decode_status"] != "verified"
        or item.get("catalog_issue")
        or item.get("commercial_status") == "discontinued"
    )


# =====================================================
# INDIVIDUAL CSV PROCESSING
# =====================================================

def run_audit(csv_path):

    start_time = time.perf_counter()

    print("\n" + "=" * 80)
    print("ARGUS AUDIT TEST")
    print("=" * 80)

    print(f"Manufacturer: {MANUFACTURER}")
    print(f"Input CSV:    {csv_path.name}")

    if not csv_path.is_file():

        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    column_map = COLUMN_MAPS.get(
        csv_path.name,
        COLUMN_MAP
    )

    # MANUFACTURER SELECTION

    if MANUFACTURER.upper() == "SQD":

        result = decode_bom(
            csv_path,
            column_map=column_map
        )

    else:

        raise ValueError(
            f"Unsupported manufacturer: {MANUFACTURER}"
        )

    elapsed = time.perf_counter() - start_time

    # FULL JSON OUTPUT

    if PRINT_FULL_JSON:

        print("\n" + "=" * 80)
        print("DECODED JSON")
        print("=" * 80)

        print(json.dumps(result, indent=4))

    # EQUIPMENT SUMMARY

    if PRINT_SUMMARY:

        print_summary(result)

    # REVIEW ITEMS

    if PRINT_REVIEW_ITEMS:

        print_review_items(result)

    # SAVE INDIVIDUAL JSON

    if SAVE_JSON:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            OUTPUT_DIR / f"{csv_path.name}.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(result, f, indent=4)

        print(f"\nJSON saved to: {output_path}")

    print(f"\nProcessing time: {elapsed:.3f} seconds")

    return result, elapsed


# =====================================================
# TERMINAL SUMMARY
# =====================================================

def print_summary(result):

    equipment = result["equipment"]
    unassigned = result.get("unassigned", [])

    all_items = get_all_items(result)

    statuses = Counter(
        item["decode_status"]
        for item in all_items
    )

    total_quantity = sum(
        item["quantity"]
        for item in all_items
    )

    print("\n" + "=" * 80)
    print("AUDIT SUMMARY")
    print("=" * 80)

    print(f"Equipment groups:    {len(equipment)}")
    print(f"Total CSV rows:      {len(all_items)}")
    print(f"Total quantity:      {total_quantity}")
    print(f"Verified rows:       {statuses['verified']}")
    print(f"Pattern-only rows:   {statuses['pattern_only']}")
    print(f"Unknown rows:        {statuses['unknown']}")
    print(f"Unassigned rows:     {len(unassigned)}")

    for designation, items in equipment.items():

        print("\n" + "-" * 80)
        print(f"EQUIPMENT: {designation}")
        print("-" * 80)

        for item in items:

            print_item(item)

    if unassigned:

        print("\n" + "-" * 80)
        print("UNASSIGNED ITEMS")
        print("-" * 80)

        for item in unassigned:

            print_item(item)


def print_item(item):

    pn = item["part_number"]
    qty = item["quantity"]
    component = item["type"]
    status = item["decode_status"]

    print(
        f"{pn:<23} "
        f"QTY: {qty:<5} "
        f"{component:<30} "
        f"[{status}]"
    )


# =====================================================
# REVIEW ITEMS
# =====================================================

def print_review_items(result):

    review_items = [
        item
        for item in get_all_items(result)
        if requires_review(item)
    ]

    if not review_items:

        return

    print("\n" + "=" * 80)
    print("PART NUMBERS REQUIRING REVIEW")
    print("=" * 80)

    for item in review_items:

        print(
            f"{item['part_number']:<23} "
            f"QTY: {item['quantity']:<5} "
            f"Row: {item['source_row']:<5} "
            f"[{item['decode_status']}]"
        )

        if item.get("commercial_status"):

            print(
                f"  Commercial status: "
                f"{item['commercial_status']}"
            )

        if item.get("catalog_issue"):

            print(
                f"  Reason: {item['catalog_issue']}"
            )

        if item.get("candidate_part_number"):

            print(
                f"  Possible SKU: "
                f"{item['candidate_part_number']}"
            )


# =====================================================
# BATCH CSV PROCESSING
# =====================================================

def run_batch_audit():

    batch_start = time.perf_counter()

    csv_paths = get_csv_files()

    successful = []
    failed = []

    print("\n" + "=" * 80)
    print("ARGUS BATCH AUDIT")
    print("=" * 80)

    print(f"Directory: {BASE_DIR}")
    print(f"CSV files: {len(csv_paths)}")

    if not csv_paths:

        print("\nNo CSV files found.")

        return False

    for index, csv_path in enumerate(
        csv_paths,
        start=1
    ):

        print(
            f"\nProcessing file "
            f"{index}/{len(csv_paths)}: "
            f"{csv_path.name}"
        )

        try:

            result, elapsed = run_audit(csv_path)

            all_items = get_all_items(result)

            statuses = Counter(
                item["decode_status"]
                for item in all_items
            )

            successful.append({
                "filename": csv_path.name,

                "equipment": len(
                    result["equipment"]
                ),

                "rows": len(all_items),

                "quantity": sum(
                    item["quantity"]
                    for item in all_items
                ),

                "verified": statuses["verified"],

                "pattern_only": statuses["pattern_only"],

                "unknown": statuses["unknown"],

                "unassigned": len(
                    result.get("unassigned", [])
                ),

                "review": sum(
                    requires_review(item)
                    for item in all_items
                ),

                "elapsed": elapsed
            })

        except Exception as exc:

            failed.append({
                "filename": csv_path.name,
                "error": str(exc)
            })

            print(f"\nERROR: {csv_path.name}")
            print(f"Reason: {exc}")


    # =================================================
    # COMBINED BATCH SUMMARY
    # =================================================

    print("\n" + "=" * 95)
    print("COMBINED BATCH SUMMARY")
    print("=" * 95)

    print(
        f"{'FILE':<22}"
        f"{'EQUIP':>7}"
        f"{'ROWS':>7}"
        f"{'QTY':>7}"
        f"{'VERIFIED':>10}"
        f"{'PATTERN':>10}"
        f"{'UNKNOWN':>10}"
        f"{'REVIEW':>10}"
    )

    print("-" * 95)

    totals = Counter()

    for entry in successful:

        print(
            f"{entry['filename']:<22}"
            f"{entry['equipment']:>7}"
            f"{entry['rows']:>7}"
            f"{entry['quantity']:>7}"
            f"{entry['verified']:>10}"
            f"{entry['pattern_only']:>10}"
            f"{entry['unknown']:>10}"
            f"{entry['review']:>10}"
        )

        for field in (
            "equipment",
            "rows",
            "quantity",
            "verified",
            "pattern_only",
            "unknown",
            "unassigned",
            "review"
        ):

            totals[field] += entry[field]

    print("-" * 95)

    print(
        f"{'TOTAL':<22}"
        f"{totals['equipment']:>7}"
        f"{totals['rows']:>7}"
        f"{totals['quantity']:>7}"
        f"{totals['verified']:>10}"
        f"{totals['pattern_only']:>10}"
        f"{totals['unknown']:>10}"
        f"{totals['review']:>10}"
    )

    verification_rate = (
        totals["verified"] / totals["rows"] * 100
        if totals["rows"]
        else 0
    )

    print(f"\nSuccessful CSV files: {len(successful)}")
    print(f"Failed CSV files:     {len(failed)}")
    print(f"Unassigned rows:      {totals['unassigned']}")
    print(f"Verification rate:    {verification_rate:.2f}%")

    if failed:

        print("\nFAILED FILES:")

        for entry in failed:

            print(
                f"  {entry['filename']}: "
                f"{entry['error']}"
            )

    batch_elapsed = time.perf_counter() - batch_start

    print(f"\nTotal batch time: {batch_elapsed:.3f} seconds")
    print("=" * 95)

    return not failed


# =====================================================
#
# DECODER REGRESSION TESTING AREA
#
# Add new tests here as decoder coverage expands.
#
# Each test contains:
#
#   1. Part number
#   2. Expected decoded properties
#
# Only specified properties are compared.
#
# =====================================================

DECODER_TESTS = [

    # =================================================
    # NQ / NF INTERIORS
    # =================================================

    ("NQ30L1C", {
        "decode_status": "verified",
        "type": "panel_interior",
        "family": "NQ",
        "phase": 1,
        "wires": 3,
        "pole_spaces": 30,
        "bus_amps": 100,
        "bus_material": "copper"
    }),

    ("NQ472L6C", {
        "decode_status": "verified",
        "type": "panel_interior",
        "family": "NQ",
        "phase": 3,
        "wires": 4,
        "pole_spaces": 72,
        "bus_amps": 600,
        "bus_material": "copper"
    }),

    ("NQ442L2", {
        "decode_status": "verified",
        "type": "panel_interior",
        "family": "NQ",
        "phase": 3,
        "pole_spaces": 42,
        "bus_amps": 225,
        "bus_material": "aluminum"
    }),

    ("NF466L6C", {
        "decode_status": "verified",
        "type": "panel_interior",
        "family": "NF",
        "phase": 3,
        "pole_spaces": 66,
        "bus_amps": 600,
        "bus_material": "copper"
    }),

    ("NF442L2", {
        "decode_status": "verified",
        "type": "panel_interior",
        "family": "NF",
        "pole_spaces": 42,
        "bus_amps": 250,
        "bus_material": "aluminum"
    }),


    # =================================================
    # ENCLOSURES
    # =================================================

    ("MH44BE", {
        "decode_status": "verified",
        "type": "enclosure",
        "nema": "1",
        "height_in": 44,
        "depth_in": 5.75,
        "blank_endwalls": True
    }),

    ("MH68D9", {
        "decode_status": "verified",
        "type": "enclosure",
        "nema": "1",
        "height_in": 68,
        "depth_in": 8.75
    }),

    ("MH56WP", {
        "decode_status": "verified",
        "type": "enclosure",
        "height_in": 56,
        "includes_trim": True
    }),

    ("MH68D9VWP", {
        "decode_status": "verified",
        "type": "enclosure",
        "nema": "3R",
        "vented": True,
        "includes_trim": True
    }),


    # =================================================
    # TRIMS
    # =================================================

    ("NC44S", {
        "decode_status": "verified",
        "type": "trim",
        "mounting": "surface",
        "nominal_height_in": 44
    }),

    ("NC44FHR", {
        "decode_status": "verified",
        "type": "trim",
        "mounting": "flush",
        "hinged": True
    }),

    ("NC68VS3PNFHR", {
        "decode_status": "verified",
        "type": "trim",
        "mounting": "surface",
        "panel_family": "NF",
        "vented": True,
        "hinged": True,
        "three_point_latch": True
    }),


    # =================================================
    # NEUTRAL KITS
    # =================================================

    ("NQNL2", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "neutral_percent": 200,
        "compatible_bus_amps": [225]
    }),

    ("NFNL4", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "neutral_percent": 200,
        "compatible_bus_amps": [400]
    }),

    ("NQN2CU", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "neutral_material": "copper",
        "neutral_percent": 100
    }),


    # =================================================
    # FEED-THROUGH AND SUBFEED LUGS
    # =================================================

    ("NQFTL2L", {
        "decode_status": "verified",
        "type": "feed_through_lug_kit",
        "panel_family": "NQ",
        "kit_amps": 225,
        "compatible_pole_spaces": [30, 42]
    }),

    ("NF250FTL", {
        "decode_status": "verified",
        "type": "feed_through_lug_kit",
        "panel_family": "NF",
        "kit_amps": 250
    }),

    ("NQSFL4", {
        "decode_status": "verified",
        "type": "subfeed_lug_kit",
        "kit_amps": 400
    }),


    # =================================================
    # MAIN BREAKER ADAPTERS
    # =================================================

    ("NQMB2HJ", {
        "decode_status": "verified",
        "type": "main_breaker_kit",
        "panel_family": "NQ",
        "kit_amps": 225,
        "breaker_frames": ["H", "J"]
    }),

    ("N600MPPL", {
        "decode_status": "verified",
        "type": "breaker_adapter_kit",
        "panel_family": "NF",
        "compatible_bus_amps": [400, 600],
        "possible_roles": [
            "main_breaker",
            "subfeed_breaker"
        ]
    }),


    # =================================================
    # ACCESSORIES
    # =================================================

    ("NFHJLLC", {
        "decode_status": "verified",
        "type": "service_entrance_barrier_kit",
        "panel_family": "NF"
    }),

    ("NQ12RDE", {
        "decode_status": "verified",
        "type": "rail_extension_kit",
        "extension_in": 12
    }),

    ("PK27GTACU", {
        "decode_status": "verified",
        "type": "ground_bar",
        "material": "copper",
        "terminals": 27
    }),

    ("SSP02SBA16D", {
        "decode_status": "verified",
        "type": "surge_protection_device",
        "nominal_voltage": "208Y/120",
        "surge_ka": 160
    }),


    # =================================================
    # EXISTING BREAKER REGRESSION TESTS
    # =================================================

    ("EGB34020", {
        "decode_status": "verified",
        "type": "branch_breaker",
        "family": "EGB",
        "poles": 3,
        "amps": 20,
        "mounting": "bolt_on"
    }),

    ("QO120VH", {
        "decode_status": "verified",
        "type": "branch_breaker",
        "family": "QO",
        "poles": 1,
        "amps": 20,
        "mounting": "plug_on",
        "interrupting_ka_by_voltage": {
            "120/240": 22
        }
    }),

    ("QO220", {
        "decode_status": "verified",
        "type": "branch_breaker",
        "poles": 2,
        "amps": 20
    }),

    ("HDL36150", {
        "decode_status": "verified",
        "type": "molded_case_breaker",
        "frame": "H",
        "poles": 3,
        "amps": 150
    }),

    # =================================================
    # I-LINE INTERIOR TESTS
    # =================================================

    ("HCJ14484", {
        "decode_status": "verified",
        "series": "HCJ",
        "bus_amps": 400,
        "bus_material": "aluminum",
        "breaker_space_in": 27,
        "interior_main_type": "MLO"
    }),

    ("HCJ32736CU", {
        "decode_status": "verified",
        "bus_amps": 600,
        "bus_material": "copper",
        "breaker_space_in": 63
    }),

    ("HCJ23738", {
        "decode_status": "verified",
        "bus_amps": 800,
        "bus_material": "copper",
        "breaker_space_in": 45
    }),

    ("HCJ36918MP", {
        "decode_status": "verified",
        "bus_material": "copper",
        "breaker_space_in": 72,
        "includes_main_breaker": True,
        "main_breaker_amps": 800
    }),

    ("HCJ41914MCU", {
        "decode_status": "verified",
        "bus_material": "copper",
        "breaker_space_in": 81,
        "main_breaker_amps": 400
    }),

    ("HCP32688", {
        "decode_status": "verified",
        "series": "HCP",
        "bus_amps": 800,
        "breaker_space_in": 63,
        "interior_main_type": "MLO"
    }),

    ("HCP508612N", {
        "decode_status": "verified",
        "bus_amps": 1200,
        "breaker_space_in": 99,
        "includes_neutral": True
    }),

    ("HCP36866M", {
        "decode_status": "verified",
        "bus_amps": 600,
        "breaker_space_in": 72,
        "includes_main_breaker": True,
        "factory_main_breaker_part_number": "MGP36600",
        "standard_box": "HC4286DB"
    }),

    ("HCP54868SU", {
        "decode_status": "verified",
        "series": "HCP-SU",
        "bus_amps": 800,
        "bus_material": "copper",
        "breaker_space_in": 54,
        "interior_main_type": "UNIVERSAL",
        "includes_main_breaker": False,
        "requires_main_device": True
    }),

    ("HCR548612U", {
        "decode_status": "verified",
        "series": "HCR-U",
        "bus_amps": 1200,
        "bus_material": "copper",
        "breaker_space_in": 108,
        "interior_main_type": "UNIVERSAL"
    }),


    # =================================================
    # I-LINE ENCLOSURES AND TRIMS
    # =================================================

    ("HC3248DB9", {
        "decode_status": "verified",
        "type": "enclosure",
        "width_in": 32,
        "height_in": 48,
        "depth_in": 9.5
    }),

    ("HCJ3273WP", {
        "decode_status": "verified",
        "type": "enclosure",
        "includes_trim": True,
        "compatible_series": ["HCJ"]
    }),

    ("HC2886WP", {
        "decode_status": "verified",
        "type": "enclosure",
        "width_in": 28,
        "includes_trim": True,
        "compatible_series": ["HCP-SU"]
    }),

    ("HCW86TSD", {
        "decode_status": "verified",
        "type": "trim",
        "mounting": "surface",
        "includes_door": True,
        "compatible_boxes": ["HC4286DB"]
    }),

    ("HC2686TF4P", {
        "decode_status": "verified",
        "type": "trim",
        "mounting": "flush",
        "includes_door": False
    }),

    ("HC2686TF4AP", {
        "decode_status": "pattern_only",
        "candidate_part_number": "HC2686TF4P"
    }),


    # =================================================
    # I-LINE NEUTRAL KITS
    # =====================================================

    ("HC4SN", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "compatible_series": ["HCJ"],
        "kit_amps": 400
    }),

    ("HCW12SN", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "compatible_series": ["HCP"],
        "kit_amps": 1200
    }),

    ("HCPSU8SN", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "compatible_series": ["HCP-SU"],
        "kit_amps": 800
    }),

    ("HCWM12SN", {
        "decode_status": "verified",
        "type": "neutral_kit",
        "compatible_series": ["HCR-U"],
        "kit_amps": 1200
    }),


    # =================================================
    # I-LINE ACCESSORIES
    # =================================================

    ("HLW4EBL", {
        "decode_status": "verified",
        "type": "blank_extension",
        "side": "wide",
        "coverage_in": 4.5,
        "units_per_kit": 5,
        "electronic_trip_access": True
    }),

    ("HNM1BL", {
        "decode_status": "verified",
        "type": "filler_plate_kit",
        "coverage_in": 1.5,
        "units_per_kit": 3
    }),

    ("ILBFMHCPMPULC", {
        "decode_status": "verified",
        "type": "service_entrance_barrier_kit",
        "breaker_frames": ["M", "P"],
        "compatible_series": ["HCP", "HCP-SU"]
    }),

    ("S33930", {
        "decode_status": "verified",
        "type": "subfeed_lug_kit",
        "kit_amps": 1200,
        "mounting_space_in": 15
    }),

    ("HL2IMA16C", {
        "decode_status": "verified",
        "type": "surge_protection_device",
        "nominal_voltage": "208Y/120",
        "surge_ka": 160,
        "mounting_space_in": 13.5,
        "spd_type": 2
    }),


    # =================================================
    # I-LINE BREAKER MOUNTING SPACE
    # =================================================

    ("HJA36060U31X", {
        "decode_status": "verified",
        "termination": "iline",
        "mounting_space_in": 4.5
    }),

    ("JJA36250U31X", {
        "decode_status": "verified",
        "termination": "iline",
        "mounting_space_in": 4.5
    }),

    ("HDL36150", {
        "decode_status": "verified",
        "termination": "lug",
        "mounting_space_in": None
    }),


    # =================================================
    # UNVERIFIED / UNKNOWN PART NUMBERS
    # =================================================

    ("NC68VSHR3PNF", {
        "decode_status": "pattern_only",
        "candidate_part_number": "NC68VS3PNFHR"
    }),

    ("NQ484L4", {
        "decode_status": "pattern_only"
    }),

    ("ARGUS-FAKE-PART-123", {
        "decode_status": "unknown",
        "type": "unknown"
    })

]


# =====================================================
# REGRESSION TEST RUNNER
# =====================================================

def run_decoder_tests():

    if MANUFACTURER.upper() != "SQD":

        print(
            f"No regression tests configured "
            f"for {MANUFACTURER}"
        )

        return False

    start_time = time.perf_counter()

    passed = 0
    failed = 0

    print("\n" + "=" * 80)
    print("DECODER REGRESSION TESTS")
    print("=" * 80)

    for pn, expected in DECODER_TESTS:

        mismatches = []

        try:

            result = decode_sqd_part(pn)

            for field, expected_value in expected.items():

                if field not in result:

                    mismatches.append(
                        f"{field}: missing from decoded result"
                    )

                    continue

                actual_value = result[field]

                if actual_value != expected_value:

                    mismatches.append(
                        f"{field}: "
                        f"expected {expected_value!r}, "
                        f"received {actual_value!r}"
                    )

        except Exception as exc:

            mismatches.append(
                f"Decoder exception: {exc}"
            )

        if mismatches:

            failed += 1

            print(f"[FAIL] {pn}")

            for mismatch in mismatches:

                print(f"       {mismatch}")

        else:

            passed += 1

            print(f"[PASS] {pn}")

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 80)

    print(
        f"DECODER REGRESSION: "
        f"{passed}/{len(DECODER_TESTS)} PASSED"
    )

    print(f"Failed tests: {failed}")
    print(f"Testing time: {elapsed:.3f} seconds")

    print("=" * 80)

    return failed == 0

# =====================================================
# LOAD CENTER REGRESSION TESTS
# =====================================================

def run_load_center_tests():

    cases = [

        ("QO124M100P", dict(
            bus_amps=125,
            main_breaker_amps=100,
            pole_spaces=24,
            max_circuits=34,
            includes_trim=False
        )),

        ("QO124M100PC", dict(
            includes_trim=True
        )),

        ("QO124L200PG", dict(
            bus_amps=225,
            mains_amps=200,
            includes_ground_bar=True,
            compatible_covers=[
                "QOC30UF",
                "QOC30US",
                "QOCMF30UCW"
            ]
        )),

        ("QO154L225PG", dict(
            pole_spaces=54,
            max_circuits=64
        )),

        ("QO154M200P", dict(
            pole_spaces=54,
            max_circuits=72
        )),

        ("QO342MQ150", dict(
            phase=3,
            plug_on_neutral=False,
            max_tandem_breakers=0,
            bus_amps=None
        )),

        ("QO312L125GRB", dict(
            nema="3R",
            includes_trim=True,
            convertible_mains=False
        )),

        ("QOC24US", dict(
            type="trim",
            mounting="surface"
        )),

        ("HOM24L70F", dict(
            pole_spaces=2,
            max_circuits=4,
            plug_on_neutral=False,
            mounting="flush"
        )),

        ("HOM2040M100PC", dict(
            pole_spaces=20,
            max_circuits=40,
            bus_amps=125
        )),

        ("HOM1224L125PGC", dict(
            includes_ground_bar=True,
            interior_main_type="MLO"
        )),

        ("HOM816M150PFTRB", dict(
            feed_through_lugs=True,
            bus_amps=150,
            nema="3R"
        )),

        ("HOM12M200PRB", dict(
            pole_spaces=12,
            max_circuits=12,
            max_tandem_breakers=0
        )),

        ("HOM2040M100PCVP", dict(
            value_pack=True,
            included_components=[
                {
                    "part_number": "HOM120",
                    "quantity": 2
                },
                {
                    "part_number": "HOM230",
                    "quantity": 1
                }
            ]
        )),

        ("HOM3060M150PCVP", dict(
            max_circuits=60,
            main_breaker_amps=150
        )),

        ("HOM4080M200PQCVP", dict(
            qwik_grip=True,
            included_components=[
                {
                    "part_number": "HOM120",
                    "quantity": 2
                },
                {
                    "part_number": "HOM230",
                    "quantity": 1
                },
                {
                    "part_number": "PKQGA",
                    "quantity": 1
                }
            ]
        )),

        ("HOM2150BB", dict(
            poles=2,
            amps=150,
            pole_spaces=4
        )),

        ("HOM120PDF", dict(
            special_features=["CAFI", "GFI"],
            neutral_connection="plug_on_neutral"
        )),

        ("HOM230EPD", dict(
            poles=2,
            amps=30,
            special_features=["EPD"]
        )),

        ("QOM2100VH", dict(
            frame="QOM2",
            kit_amps=100
        )),

        ("QOL225", dict(
            type="main_lug_kit",
            kit_amps=225
        )),

        ("HOMFP", dict(
            units_per_kit=5
        )),

        ("HOMT1520", dict(
            pole_spaces=1,
            circuits=[
                {"poles": 1, "amps": 15},
                {"poles": 1, "amps": 20}
            ]
        )),

        ("HOMT1515230", dict(
            pole_spaces=2,
            circuits=[
                {"poles": 1, "amps": 15},
                {"poles": 2, "amps": 30},
                {"poles": 1, "amps": 15}
            ]
        )),

        ("QOT2020", dict(
            pon_compatible=False
        )),

        ("QO2020", dict(
            pon_compatible=True
        )),

        ("HOM1632L125PC", dict(
            commercial_status="discontinued"
        )),

        ("QP342MQ150", dict(
            decode_status="pattern_only",
            candidate_part_number="QO342MQ150"
        )),

        ("HOM3030M150PCVP", dict(
            decode_status="pattern_only",
            candidate_part_number="HOM3060M150PCVP"
        )),

        ("QOC54US", dict(
            decode_status="pattern_only"
        )),

        ("HOM3999", dict(
            decode_status="unknown"
        ))
    ]

    passed = 0

    print("\n" + "=" * 80)
    print("LOAD CENTER REGRESSION TESTS")
    print("=" * 80)

    for pn, expected in cases:

        expected = {
            "decode_status": "verified",
            **expected
        }

        actual = decode_sqd_part(pn)

        errors = {

            key: (value, actual.get(key))

            for key, value in expected.items()

            if (
                key not in actual
                or actual[key] != value
            )
        }

        if errors:

            print(f"[FAIL] {pn}")

            for field, values in errors.items():

                print(
                    f"  {field}: "
                    f"Expected {values[0]}, "
                    f"Received {values[1]}"
                )

        else:

            print(f"[PASS] {pn}")

            passed += 1

    print("\n" + "=" * 80)

    print(
        f"LOAD CENTER REGRESSION: "
        f"{passed}/{len(cases)} PASSED"
    )

    print(f"Failed tests: {len(cases) - passed}")
    print("=" * 80)

    return passed == len(cases)


# =====================================================
# MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    success = True

    if RUN_CSV_AUDITS:

        if not run_batch_audit():

            success = False

    if RUN_DECODER_TESTS:

        if not run_decoder_tests():

            success = False

        if not run_load_center_tests():

            success = False

    raise SystemExit(0 if success else 1)