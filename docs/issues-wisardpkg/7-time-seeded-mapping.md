<!-- wnn-ames/docs/issues-wisardpkg/7-time-seeded-mapping.md -->
**Title:** Default mapping is seeded with time(NULL): models created in the same second share it

---

**Version:** wisardpkg 2.0.0a7 (branch `develop`, commit `c51b395`). Output below from Python 3.13 on Linux (gcc 13); the same behaviour was confirmed on Windows (Python 3.14, MSVC 14.52).

**Reproduction**

```python
import json
import time

import numpy as np
import wisardpkg as wp

data = wp.DataSet([[1, 0] * 16, [0, 1] * 16], [1.0, 2.0])
time.sleep(1.05 - time.time() % 1.0)               # start right after a second boundary
m1 = wp.RegressionWisard(8)
m1.train(data)
m2 = wp.RegressionWisard(8)
m2.train(data)
time.sleep(1.1)
m3 = wp.RegressionWisard(8)
m3.train(data)
maps = [json.loads(m.json())["mapping"] for m in (m1, m2, m3)]
print("same second:", maps[0] == maps[1], "| one second later:", maps[0] == maps[2])

rng = np.random.default_rng(1)
clus = wp.ClusRegressionWisard(8, 0.9, 1, 6)
clus.train(wp.DataSet(rng.integers(0, 2, (300, 64)).tolist(), [float(v) for v in 10 * rng.random(300)]))
internal = json.loads(clus.json())["data"]
print(len(internal), "internal models,", len({json.dumps(r["mapping"]) for r in internal}), "distinct mapping(s)")
```

Output:

```text
same second: True | one second later: False
6 internal models, 1 distinct mapping(s)
```

**Expected:** different mappings for different models (or a `seed` argument to control them).

**Cause:** `src/common/utils.cc:1–5`: `randint(min, max, isSeed=true)` calls `std::srand(time(NULL))` and returns
`min + rand() % (max - min + 1)`. The `RegressionWisard` constructor calls `srand(randint(0, 100000))`
(`regressionwisard.cc:55`), and the default mapping is built on the first `train()` (`setRAMShuffle`, line 78)
with `random_shuffle` (line 213), which draws from `rand()`. So the mapping is a function of the clock second:

- two models created and trained within the same second get the same mapping, the usual pattern inside a
  cross-validation loop or a hyperparameter search;
- the internal models of a `ClusRegressionWisard` are created during `train()` (line 223) and usually share one
  mapping, which removes part of the diversity the clustering is meant to add;
- on Windows `RAND_MAX` is 32767, so `randint(0, 100000)` never exceeds 32767.

Passing `mapping=` avoids it for `RegressionWisard`; for `ClusRegressionWisard`, `mapping=` goes to every internal
model, so they still share one mapping.

**Suggested fix:** build the mapping with a `std::mt19937` (already used in `src/mapping/randommapping.cc`), with an
optional `seed` keyword, and give each internal model of a `ClusRegressionWisard` its own draw.
