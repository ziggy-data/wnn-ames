<!-- wnn-ames/docs/issues-wisardpkg/1-median.md -->
**Title:** RegressionWisard: Median() returns the wrong element, and NaN when no RAM has seen the address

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


# 3 RAMs of 2 bits; at address 11 their means are 25, 20 and 10
X = [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]]
model = rew(6, 2, X, [10, 30, 35], mean=wp.Median())
print(model.predict(wp.DataSet([[1] * 6])))        # expected [20.0]

# no RAM has seen the address
n = 200
for mean in (wp.Median(), wp.SimpleMean(), wp.PowerMean(2), wp.HarmonicMean(), wp.ExponentialMean()):
    print(type(mean).__name__, rew(n, 2, [[1] * n], [12.0], mean=mean).predict(wp.DataSet([[0] * n])))
```

Output:

```text
[25.0]
Median [nan]
SimpleMean [0.0]
PowerMean [0.0]
HarmonicMean [0.0]
ExponentialMean [0.0]
```

**Expected:** the median of the per-RAM means `[25, 20, 10]` is 20. When no RAM has seen the address, the other
means return `0.0`; `Median` returns NaN.

**Cause:** `src/models/regressionwisard/meanfunctions.cc`, `Median::calculate` (lines 81–95):

- every RAM enters the vector, including RAMs that never saw the address: `outputRams[i][1] / outputRams[i][0]`
  is `0/0 = NaN`, and `std::sort` over NaN has an unspecified order;
- off-by-one indices: for odd sizes it reads `means[(n-1)/2 + 1]` instead of `means[(n-1)/2]`; for even sizes it
  averages `means[n/2]` and `means[n/2+1]` instead of `means[n/2-1]` and `means[n/2]`. With 1 or 2 RAMs both
  branches read past the end of the vector.

**Suggested fix:** skip RAMs whose counter is 0 (as `GeometricMean` and `ExponentialMean` do), return 0 when none
is left (like the other means), and use the usual indices.
