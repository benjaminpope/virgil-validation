#!/usr/bin/env python
"""One case of the family binary_pipeline: virgil's ``BinaryPipeline`` as documented, on one OIFITS file.

    e2e_fit_binary_pipeline.py --settings JSON [--rival-peak] DATA CASE_ID

The output goes under the folder it runs in. The last line printed is the JSON that ``crosscheck.sealed`` reads.
The sampler seed is the pipeline's default, so CASE_ID is not used.
"""

import argparse
import json

import numpy as np
import virgil
from scipy.ndimage import maximum_filter
from virgil.oidata import OIData
from virgil.pipeline import BinaryPipeline

RIVAL_SEPARATION_MAS, RIVAL_DELTA_CHI2 = 1.2, 12.0  # design/e2e/binary_pipeline.yml


def rival_peak(grid):
    """``"warn"`` if the search map has a second local maximum more than 1.2 mas from the best and within 12 of it,
    or is not finite everywhere: a hole could hide one."""
    dra, ddec = np.asarray(grid["axes"]["dra"]), np.asarray(grid["axes"]["ddec"])
    chi2 = np.asarray(grid["delta_chi2"], float)  # delta chi2 of the companion over the single star
    if chi2.shape != (dra.size, ddec.size):
        raise ValueError(f"delta_chi2 has shape {chi2.shape}, not (dra, ddec) = ({dra.size}, {ddec.size})")
    if not np.all(np.isfinite(chi2)):
        return "warn"
    i, j = np.unravel_index(chi2.argmax(), chi2.shape)
    peak = (chi2 == maximum_filter(chi2, size=3, mode="nearest")) & (chi2 > 0)  # a plateau at zero is no peak
    far = np.hypot(dra[:, None] - dra[i], ddec[None, :] - ddec[j]) > RIVAL_SEPARATION_MAS
    return "warn" if np.any(peak & far & (chi2 >= chi2[i, j] - RIVAL_DELTA_CHI2)) else "pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=json.loads, default={})
    parser.add_argument("--rival-peak", action="store_true")
    parser.add_argument("data")
    parser.add_argument("case_id")
    args = parser.parse_args()
    result = BinaryPipeline(OIData(args.data), output="run", **args.settings).run()
    samples = {name: np.ravel(value) for name, value in result.samples().items()}
    checks = {check.name: check.status for check in result.checks}
    if "start_at_bound" not in checks:  # written only when it warns: then the list it warns from must be empty
        checks["start_at_bound"] = "warn" if result.summary["fit"]["at_bound"] else "pass"
    if args.rival_peak:
        checks["rival_peak"] = rival_peak(result.grid())
    print(json.dumps({"draws": {"dra": samples["dra"].tolist(), "ddec": samples["ddec"].tolist(),
                                "ln_flux": np.log(samples["flux"]).tolist()},
                      "virgil": virgil.__file__, "diagnostics": {"checks": checks}}))


if __name__ == "__main__":
    main()
