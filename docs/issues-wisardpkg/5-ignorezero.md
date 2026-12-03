<!-- wnn-ames/docs/issues-wisardpkg/5-ignorezero.md -->
**Title:** RegressionWisard: ignoreZero=True skips the all-ones address (the opposite of Wisard)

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


zeros, ones = [0, 0, 0, 0], [1, 1, 1, 1]
X, y = [zeros, ones], [10.0, 20.0]
print(rew(4, 4, X, y, ignoreZero=True).predict(wp.DataSet(X)))   # skips the all-ones address
print(rew(4, 4, X, y, minOne=1).predict(wp.DataSet(X)))          # skips the all-zeros address
```

Output:

```text
[10.0, 0.0]
[0.0, 20.0]
```

**Expected:** with `ignoreZero=True`, `[0.0, 20.0]`: in the classification `Wisard`, `ignoreZero` skips address 0,
the one made only of zeros (`ram.cc:25`; `docs/models/wisard.md`: "enable or disable the wisard to read the
address zero in each RAM"). In `RegressionWisard` it skips the address made only of **ones** instead.

**Cause:** `src/wrappers/regressionwisardwrapper.cc:48` and `clusregressionwisardwrapper.cc:49` translate it as
`minZero = ignoreZero ? 1 : minZero;`. In `RegressionRAM::getIndex` an address is skipped when its number of
zeros is below `minZero` (`(mapping.size() - countOne) < minZero`), so `minZero = 1` skips the all-ones
address. The wrapper comment (`// TODO: Remove ignoreZero. Use instead minZero = 1`) suggests the replacement
was meant to be equivalent, which it is not; `minOne = 1` is.

**Suggested fix:** `minOne = ignoreZero ? 1 : minOne;` (the classification meaning), or document the regression
behaviour and point to `minOne=1`. The regression models have no page in `docs/` yet.
