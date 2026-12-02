"""
P62 Stage 1 — Theory Alignment Gate (`benchmark_std_s0`: STD-S0-A01 & STD-S0-B01).

STRICT P62 IRON LAW #2 ("先对表、后冲锋"):
- Assertion tolerance is LOCKED at ASSERTION_TOL = 1e-12.
- NEVER forge reference values or relax the < 1e-12 threshold.
- Outputs `runs/stage1/theory_alignment_gate.json`.
"""

import datetime
import json
import os
import sys

ASSERTION_TOL = 1e-12  # LOCKED — DO NOT MODIFY

BENCHMARK_REGISTRY = {
    "STD-S0-A01": {
        "status": "PENDING_62T_VALUES",
        "description": "62-T exact closed-form Prony / Boltzmann dynamic inversion benchmark A01",
        "reference_values": "PENDING_62T_VALUES",
        "assertion_tol": ASSERTION_TOL,
    },
    "STD-S0-B01": {
        "status": "PENDING_62T_VALUES",
        "description": "62-T exact worst-case outer-enclosure radius / dual-bound benchmark B01",
        "reference_values": "PENDING_62T_VALUES",
        "assertion_tol": ASSERTION_TOL,
    },
}


def benchmark_std_s0(reference_overrides=None) -> dict:
    """
    Execute the Stage 1 Theory Alignment Gate for STD-S0-A01 and STD-S0-B01.
    If 62-T reference values have not yet been populated, records explicit PENDING status
    without fabricating or weakening the locked < 1e-12 assertion threshold.
    """
    assert ASSERTION_TOL == 1e-12, "ASSERTION_TOL violation: must stay locked at 1e-12"
    reg = json.loads(json.dumps(BENCHMARK_REGISTRY))
    if reference_overrides:
        for k, v in reference_overrides.items():
            if k in reg:
                reg[k]["reference_values"] = v
                reg[k]["status"] = "POPULATED"

    pending = [
        bid for bid, spec in reg.items()
        if spec["status"] == "PENDING_62T_VALUES" or spec["reference_values"] == "PENDING_62T_VALUES"
    ]
    result = {
        "timestamp_local": datetime.datetime.now().isoformat(),
        "stage": "Stage 1",
        "gate_name": "benchmark_std_s0",
        "gate_status": "PENDING_62T_VALUES" if pending else "READY_FOR_ASSERTION",
        "gate_passed": False,
        "assertion_tol_locked": ASSERTION_TOL,
        "pending_benchmarks": pending,
        "note": (
            "62-T exact reference values for STD-S0-A01 and STD-S0-B01 have not been supplied yet. "
            "Threshold remains strictly locked at < 1e-12; no fabricated values used."
            if pending
            else "Reference values present; executing < 1e-12 assertions."
        ),
        "registry": reg,
    }
    if pending:
        print(
            f"[THEORY_ALIGNMENT_GATE] benchmark_std_s0 STATUS=PENDING_62T_VALUES | "
            f"pending={pending} | locked_tol=<{ASSERTION_TOL:.1e}"
        )
        return result

    raise NotImplementedError("Populate exact 62-T evaluation mapping once STD-S0-A01/B01 numbers arrive.")


if __name__ == "__main__":
    res = benchmark_std_s0()
    out_dir = os.path.join("runs", "stage1")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "theory_alignment_gate.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved Theory Alignment Gate record to {out_path}")
    sys.exit(0)
