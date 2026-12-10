# Data

| file | series | source |
|---|---|---|
| `santa_fe_laser.txt` | Santa Fe competition data set A: intensity of a far-infrared laser in a chaotic state (the tasks use the first 1000 samples) | A. S. Weigend and N. A. Gershenfeld (eds.), *Time Series Prediction: Forecasting the Future and Understanding the Past*, Addison-Wesley (1993) |
| `santafe_b_respiration_2hz.txt` | Santa Fe data set B: chest volume (respiration) of a sleep-apnoea patient, sampled at 2 Hz (the tasks use the first 1000 samples) | D. R. Rigney et al., in the same volume; PhysioNet, <https://physionet.org/content/santa-fe/> |

The respiration file is the chest-volume column of PhysioNet's `b1.txt` followed by `b2.txt`
(columns: heart rate, chest volume, blood oxygen concentration):

```python
b = np.vstack([np.loadtxt("raw/b1.txt"), np.loadtxt("raw/b2.txt")])
np.savetxt("santafe_b_respiration_2hz.txt", b[:, 1], fmt="%.1f")
```

`raw/` (not tracked) holds the original downloads.

`calibrations/` holds IBM Quantum device calibration files (the device page's calibration download), used by
`hardware/device.py` to model the device on that day.
