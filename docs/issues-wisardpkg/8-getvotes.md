<!-- wnn-ames/docs/issues-wisardpkg/8-getvotes.md -->
**Title:** Feature request: expose RegressionWisard.getVotes in Python

---

**Version:** wisardpkg 2.0.0a7 (branch `develop`, commit `c51b395`). Output below from Python 3.13 on Linux (gcc 13); the same behaviour was confirmed on Windows (Python 3.14, MSVC 14.52).

**Reproduction**

```python
import wisardpkg as wp

print(hasattr(wp.RegressionWisard(4), "getVotes"))
```

Output:

```text
False
```

`RegressionWisard::getVotes` (`regressionwisard.cc:107–114`) returns, for each RAM, how many training samples hit
the input's address, but it is not bound in `src/wisard_bind.cc` (lines 240–246 bind only the constructors,
`train` and `setMeanFunc` for this class). From Python, the only sign that no RAM voted is the `0.0` prediction,
which is ambiguous when 0 is a valid target. Binding `getVotes` (or an option to return NaN for "no vote") would
make it explicit, and would also let users compute other means or leave-one-out predictions without
retraining.
