# nga4c_nobreadth_k_rho_queue results (NGA-4-no_breadth, k x rho)

Mean ± sd over 4 splits (seed 0, split_seed 3/15/27/97) -- ordinal not included yet, see EXPERIMENTS.md. --no_val protocol, same as four_method_sweep Part B.

| k | rho | A | F | BWT | plasticity | dead_ever | gini |
|---|---|---|---|---|---|---|---|
| 1 | 0 | failed† | n/a | n/a | n/a | n/a | n/a |
| 1 | 0.01 | 0.652 ± 0.019 | 0.327 ± 0.033 | -0.327 ± 0.033 | 0.913 ± 0.009 | 3.000 ± 1.414 | 0.796 ± 0.002 |
| 1 | 0.2 | 0.455 ± 0.042 | 0.564 ± 0.068 | -0.564 ± 0.068 | 0.906 ± 0.014 | 46.250 ± 2.217 | 0.948 ± 0.001 |
| 10 | 0 | failed† | n/a | n/a | n/a | n/a | n/a |
| 10 | 0.01 | 0.512 ± 0.035 | 0.562 ± 0.057 | -0.562 ± 0.057 | 0.962 ± 0.011 | 0.000 ± 0.000 | 0.283 ± 0.013 |
| 10 | 0.2 | 0.500 ± 0.037 | 0.587 ± 0.058 | -0.587 ± 0.058 | 0.970 ± 0.010 | 0.000 ± 0.000 | 0.719 ± 0.004 |
| 25 | 0 | failed† | n/a | n/a | n/a | n/a | n/a |
| 25 | 0.01 | 0.234 ± 0.029 | 0.924 ± 0.045 | -0.922 ± 0.048 | 0.972 ± 0.010 | 0.000 ± 0.000 | 0.291 ± 0.044 |
| 25 | 0.2 | 0.489 ± 0.022 | 0.608 ± 0.038 | -0.608 ± 0.038 | 0.975 ± 0.009 | 0.000 ± 0.000 | 0.297 ± 0.014 |

(6/9 configs finished 4/4 splits; 3/9 failed at startup [validation error, never ran]; 0/9 pending.)

†failed at startup — NGA/config.py's validate() rejects commitment_c0=1 as out of its plausible range [100, 1e8] for commitment_kind='activation_count'.
