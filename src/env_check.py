import datetime
import json
import os
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
import torch


def main():
    res_highs = linprog([1, 1], A_ub=[[-1, -2]], b_ub=[-2], method="highs")

    py312 = r"C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe"
    p312_info = {}
    if os.path.exists(py312):
        probe_code = (
            "import json, sys, scipy, numpy, skfem; "
            "from scipy.optimize import linprog; "
            "r = linprog([1, 1], A_ub=[[-1, -2]], b_ub=[-2], method='highs'); "
            "print(json.dumps({"
            "'python_version': sys.version.split()[0], "
            "'executable': sys.executable, "
            "'scipy': scipy.__version__, "
            "'scipy_highs_available': bool(r.success), "
            "'scikit_fem': skfem.__version__, "
            "'numpy': numpy.__version__"
            "}))"
        )
        out = subprocess.check_output([py312, "-c", probe_code], text=True)
        p312_info = json.loads(out.strip())

    gpu_info = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "total_memory_mib": round(props.total_memory / (1024 ** 2), 1),
            "cuda_runtime_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
        }

    cpu_name = platform.processor()
    try:
        wmic = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
        ).strip()
        if wmic:
            cpu_name = wmic
    except Exception:
        pass

    report = {
        "timestamp_local": datetime.datetime.now().isoformat(),
        "project": "P62",
        "stage": "Stage 0",
        "workspace_root": os.getcwd(),
        "nominal_root_note": (
            r"G:\antigravity\P62\ is not mounted on this host (only C:\ and D:\ exist); "
            r"all Stage 0 artifacts are stored under active workspace root D:\Antigravity\62"
        ),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": {
            "name": cpu_name,
            "logical_cores": os.cpu_count(),
        },
        "gpu": gpu_info,
        "primary_python_env": {
            "python_version": sys.version.split()[0],
            "executable": sys.executable,
            "torch": torch.__version__,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "scipy": scipy.__version__,
            "scipy_highs_available": bool(res_highs.success),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_fem": None,
        },
        "secondary_fem_python_env": p312_info,
    }

    out_path = os.path.join("runs", "stage0_baseline", "env_check.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
