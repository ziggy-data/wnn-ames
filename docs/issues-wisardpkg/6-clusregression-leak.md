<!-- wnn-ames/docs/issues-wisardpkg/6-clusregression-leak.md -->
**Title:** ClusRegressionWisard leaks its internal RegressionWisard models

---

**Version:** wisardpkg 2.0.0a7 (branch `develop`, commit `c51b395`). Output below from Python 3.13 on Linux (gcc 13); the same behaviour was confirmed on Windows (Python 3.14, MSVC 14.52).

**Reproduction**

```python
import gc
import os

import numpy as np
import psutil
import wisardpkg as wp

rng = np.random.default_rng(0)
data = wp.DataSet(rng.integers(0, 2, (1000, 4000)).tolist(), [float(v) for v in 10 + rng.random(1000)])
mapping = list(range(4000))
proc = psutil.Process(os.getpid())
for name, make in (("RegressionWisard", lambda: wp.RegressionWisard(20, mapping=mapping)),
                   ("ClusRegressionWisard", lambda: wp.ClusRegressionWisard(20, 0.0, 100, 5, mapping=mapping))):
    gc.collect()
    before = proc.memory_info().rss
    growth = []
    for cycle in range(1, 21):                     # create, train, delete
        model = make()
        model.train(data)
        del model
        gc.collect()
        if cycle % 5 == 0:
            growth.append(f"+{(proc.memory_info().rss - before) / 2**20:.0f} MB")
    print(f"{name}, after 5/10/15/20 cycles:", ", ".join(growth))
```

Output:

```text
RegressionWisard, after 5/10/15/20 cycles: +0 MB, +0 MB, +0 MB, +0 MB
ClusRegressionWisard, after 5/10/15/20 cycles: +26 MB, +112 MB, +199 MB, +285 MB
```

**Expected:** no growth, as with `RegressionWisard`. Memory grows by about 17 MB per trained and deleted model,
even after `del` and `gc.collect()`. On Windows the growth is larger (different allocator). In a hyperparameter
search with ~25 thousand input bits we saw about 250 MB per trained model; the only workaround is to fit each
model in a fresh process.

**Cause:** `src/models/clusregressionwisard/clusregressionwisard.cc`: the member is
`std::map<int, RegressionWisard*> rews;`, filled with `new RegressionWisard(...)` (lines 48 and 223), and the
destructor (lines 54–56) only calls `rews.clear()`, which does not free the pointers.

**Suggested fix:** `delete` each pointer in the destructor (and wherever `rews` is replaced), or store
`std::unique_ptr<RegressionWisard>`. (Requires `numpy` and `psutil` to run the reproduction.)
