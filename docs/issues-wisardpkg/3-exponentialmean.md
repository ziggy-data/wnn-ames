<!-- wnn-ames/docs/issues-wisardpkg/3-exponentialmean.md -->
**Title:** RegressionWisard: ExponentialMean() starts the sum at 1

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


model = rew(2, 2, [[1, 1]], [0.5], mean=wp.ExponentialMean())   # one RAM, mean 0.5
print(model.predict(wp.DataSet([[1, 1]])))         # expected [0.5]
```

Output:

```text
[0.9740769841801067]
```

**Expected:** `[0.5]`. The prediction is `log(1 + e^0.5) = 0.974`.

**Cause:** `ExponentialMean::calculate` (`meanfunctions.cc`, line 233) initializes `double emean = 1;`, so it
returns `log((1 + sum(exp(m_i))) / c)` instead of `log(sum(exp(m_i)) / c)`. The bias is negligible when
`exp(m_i)` is large, but not for targets near 0 or negative.

**Suggested fix:** `double emean = 0;`.
