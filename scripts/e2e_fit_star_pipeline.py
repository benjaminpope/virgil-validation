#!/usr/bin/env python
"""One case of the family star_pipeline: virgil's ``StarPipeline`` as documented, on one OIFITS file.

    e2e_fit_star_pipeline.py --settings JSON DATA CASE_ID

The output goes under the folder it runs in. The last line printed is the JSON that ``crosscheck.sealed`` reads: the
uniform disk's samples and the summary's ``star.diam_mas``. The sampler seed is the pipeline's default.
"""

import argparse
import json

import numpy as np
import virgil
from virgil.oidata import OIData
from virgil.pipeline import StarPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=json.loads, default={})
    parser.add_argument("data")
    parser.add_argument("case_id")
    args = parser.parse_args()
    result = StarPipeline(OIData(args.data), output="run", **args.settings).run()
    diam = np.ravel(result.samples(name="uniform")["diam"])
    print(json.dumps({"draws": {"ln_diam_uniform": np.log(diam).tolist()},
                      "diam_mas": float(result.summary["star"]["diam_mas"]), "virgil": virgil.__file__,
                      "diagnostics": {"checks": {check.name: check.status for check in result.checks}}}))


if __name__ == "__main__":
    main()
