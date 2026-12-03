<!-- wnn-ames/docs/issues-wisardpkg/4-address-size.md -->
**Title:** RegressionWisard accepts addressSize > 64 and silently ignores the extra bits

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


a, b = [0] * 65, [0] * 64 + [1]                    # differ only in the 65th bit
model = rew(65, 65, [a, b], [10.0, 20.0])          # addressSize = 65
print(model.predict(wp.DataSet([a, b])))           # expected [10.0, 20.0], or an error
```

Output:

```text
[15.0, 15.0]
```

**Expected:** `[10.0, 20.0]`, or an error at construction (as in the classification `Wisard`).

**Cause:** `src/models/regressionwisard/regressionram.cc`, `getIndex` (lines 111–126), builds the address in an
`unsigned long long` (`addr_t`) with `p *= 2`. After 64 bits `p` wraps to 0, so bit 65 and the following ones
never change the address: the two inputs share it and both predict their mean. The only check on the address
size is the lower bound in `regressionwisard.cc:233`.

The classification RAM already has the guard: `checkLimitAddressSize` in `src/models/wisard/ram.cc`
(lines 155–161) throws "The base power to addressSize passed the limit of 2^64!" for base 2 and
`addressSize > 64`.

**Suggested fix:** call the same check from the `RegressionRAM` constructor.
