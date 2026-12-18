# Licences of the model weights in 06-models/

| Files | Licence |
|---|---|
| `AxialPolCap_final.keras`, `retrain_20261122/*_scratch_*.keras`, all `.json` | MIT (`LICENSE`) |
| the 23 transfer-learning weights listed below | GPL-3.0-or-later (`LICENSES/GPL-3.0-or-later.txt`) |

## Transfer-learning weights (GPL-3.0-or-later)

These models were initialized from the pretrained PolarCAP weights of Chakraborty et al.
(2022), doi:10.1016/j.aiig.2022.08.001. Those weights are published with SAIPy
(<https://github.com/srivastavaresearchgroup/SAIPy>, `saipy/saved_models/PolarCAP.h5`,
copyright 2023 srivastavaresearchgroup) under the GNU General Public License version 3
or later.
They are modified versions of that work: retrained on Axial Seamount waveforms by
M. Zhang in November 2026 with `01-scripts/04_train.py` (strategies `probe`, `finetune`
and `freezecls`, described in README, Model). They are distributed under the GNU General
Public License version 3 or (at your option) any later version, without any warranty.
The code that produced them, `01-scripts/04_train.py`, is in this repository.

- `STEP010_freezecls_s0.keras`
- `STEP010_freezecls_s1.keras`
- `STEP010_freezecls_s2.keras`
- `STEP_freezecls_s0.keras`
- `STEP_freezecls_s1.keras`
- `STEP_freezecls_s2.keras`
- `TMSF_Tra_000_finetune_s0.keras`
- `TMSF_Tra_000_finetune_s1.keras`
- `TMSF_Tra_000_finetune_s2.keras`
- `TMSF_Tra_000_freezecls_s0.keras`
- `TMSF_Tra_000_freezecls_s1.keras`
- `TMSF_Tra_000_freezecls_s2.keras`
- `TMSF_Tra_000_probe_s0.keras`
- `TMSF_Tra_000_probe_s1.keras`
- `TMSF_Tra_000_probe_s2.keras`
- `TMSF_Tra_001_finetune_s0.keras`
- `TMSF_Tra_001_freezecls_s0.keras`
- `TMSF_Tra_001_freezecls_s1.keras`
- `TMSF_Tra_001_freezecls_s2.keras`
- `TMSF_Tra_001_probe_s0.keras`
- `TMSF_Tra_002s_freezecls_s0.keras`
- `TMSF_Tra_002s_freezecls_s1.keras`
- `TMSF_Tra_002s_freezecls_s2.keras`
