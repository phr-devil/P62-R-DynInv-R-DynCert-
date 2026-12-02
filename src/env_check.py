"""Cross-platform environment & solver readiness check for P62."""

import datetime
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    res_highs = linprog([1, 1], A_ub=[[-1, -2]], b_ub=[-2], method="highs")
    try:
        import skfem
        skfem_ver = skfem.__version__
    except ImportError:
        skfem_ver = None

    report = {
        "timestamp_local": datetime.datetime.now().isoformat(),
        "project": "P62",
        "workspace_root": str(REPO_ROOT),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "cpu_logical_cores": os.cpu_count(),
        "python_env": {
            "python_version": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scipy_highs_available": bool(res_highs.success),
            "scikit_fem": skfem_ver,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
