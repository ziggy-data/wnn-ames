<!-- wnn-ames/docs/issues-wisardpkg/2-geometricmean.md -->
**Title:** RegressionWisard: GeometricMean() overflows to inf with a few hundred RAMs

---

**Version:** wisardpkg 2.0.0a7 (branch `develop`, commit `c51b395`). Output below from Python 3.13 on Linux (gcc 13); the same behaviour was confirmed on Windows (Python 3.14, MSVC 14.52).

**Reproduction**

```python
import wisardpkg as wp


def rew(n_bits, address_size, X, y, **kw):
    """RegressionWisard with the identity mapping, trained on X -> y."""
    model = wp.RegressionWisard(address_size, mapping=list(range(n_bits)), **kw)
    model.train(wp.DataSet(X, [float(v) for v in y]))
    return model


n = 700                                            # 350 RAMs of 2 bits, every RAM mean is 12
model = rew(n, 2, [[1] * n], [12.0], mean=wp.GeometricMean())
print(model.predict(wp.DataSet([[1] * n])))        # expected [12.0]
```

Output:

```text
[inf]
```

**Expected:** `[12.0]` (every RAM mean is 12).

**Cause:** `GeometricMean::calculate` (`meanfunctions.cc`, lines 194–211) multiplies the per-RAM means
(`gmean *= amean`) and only takes the root at the end (`pow(gmean, 1.0/counter)`). With means around 12 the
product passes `DBL_MAX` at about 286 RAMs. Inputs with a few thousand bits easily have that many RAMs.

**Suggested fix:** accumulate logarithms: `exp(sum(log(amean)) / counter)`.
