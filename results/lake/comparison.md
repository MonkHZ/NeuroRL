# FrozenLake reward comparison

Every cell in the first table of each section is mean goal probability in percent. Each row covers 20 seeds after 20,000 training steps. The last three learners use a linear Q-learning head on frozen model features.

Differences are percentage points with paired 95% intervals over training seeds. Positive differences favor the first reward in the column heading.

## Initial comparison · standard

| Learner | Native | Progress | Fixed | Adaptive |
|---|---:|---:|---:|---:|
| Q-learning | 55.40 | 43.24 | 71.63 | 67.56 |
| SARSA | 52.61 | 35.45 | 72.03 | 70.76 |
| SmolLM2 | 27.01 | 6.83 | 44.98 | 33.08 |
| Granite | 23.37 | 0.32 | 33.96 | 27.84 |
| Qwen | 33.15 | 0.00 | 37.12 | 44.63 |

| Learner | Fixed - Native | Adaptive - Native | Adaptive - Fixed |
|---|---:|---:|---:|
| Q-learning | +16.23 (+5.57, +26.90) | +12.16 (-0.24, +24.57) | -4.07 (-12.58, +4.44) |
| SARSA | +19.42 (+9.59, +29.24) | +18.15 (+7.64, +28.66) | -1.27 (-3.88, +1.34) |
| SmolLM2 | +17.98 (+5.36, +30.60) | +6.08 (-6.23, +18.38) | -11.90 (-22.63, -1.17) |
| Granite | +10.60 (-4.86, +26.05) | +4.48 (-10.94, +19.89) | -6.12 (-18.97, +6.73) |
| Qwen | +3.97 (-12.91, +20.85) | +11.48 (-1.53, +24.49) | +7.51 (-12.34, +27.37) |

## Initial comparison · transfer

| Learner | Native | Progress | Fixed | Adaptive |
|---|---:|---:|---:|---:|
| Q-learning | 59.00 | 46.63 | 73.05 | 69.86 |
| SARSA | 54.66 | 39.89 | 74.95 | 73.44 |
| SmolLM2 | 31.98 | 7.84 | 53.82 | 40.46 |
| Granite | 27.28 | 0.21 | 41.07 | 34.85 |
| Qwen | 40.06 | 0.00 | 43.79 | 53.07 |

| Learner | Fixed - Native | Adaptive - Native | Adaptive - Fixed |
|---|---:|---:|---:|
| Q-learning | +14.05 (+0.79, +27.31) | +10.86 (-4.45, +26.16) | -3.19 (-12.61, +6.23) |
| SARSA | +20.29 (+8.66, +31.93) | +18.78 (+6.37, +31.18) | -1.51 (-4.27, +1.25) |
| SmolLM2 | +21.85 (+6.44, +37.26) | +8.48 (-7.63, +24.59) | -13.37 (-25.53, -1.21) |
| Granite | +13.79 (-6.78, +34.37) | +7.58 (-14.32, +29.48) | -6.22 (-22.68, +10.24) |
| Qwen | +3.73 (-16.80, +24.25) | +13.01 (-4.70, +30.72) | +9.28 (-14.27, +32.84) |

## Exploratory follow-up on fresh seeds · standard

| Learner | Native | Pain | Progress + Pain | Fixed | Adaptive |
|---|---:|---:|---:|---:|---:|
| Q-learning | 65.01 | 71.94 | 72.28 | 70.81 | 70.89 |
| SARSA | 63.26 | 70.57 | 71.12 | 68.43 | 70.42 |
| SmolLM2 | 32.51 | 43.31 | 11.24 | 30.54 | 37.61 |
| Granite | 26.90 | 41.73 | 26.24 | 32.90 | 32.05 |
| Qwen | 39.37 | 64.11 | 20.85 | 42.68 | 44.31 |

| Learner | Fixed - Native | Adaptive - Native | Adaptive - Fixed |
|---|---:|---:|---:|
| Q-learning | +5.80 (-1.33, +12.94) | +5.88 (-2.44, +14.20) | +0.08 (-4.17, +4.32) |
| SARSA | +5.17 (-2.20, +12.54) | +7.16 (+1.30, +13.01) | +1.99 (-2.34, +6.31) |
| SmolLM2 | -1.97 (-19.65, +15.71) | +5.10 (-11.45, +21.65) | +7.07 (-4.28, +18.42) |
| Granite | +6.00 (-11.39, +23.40) | +5.15 (-9.29, +19.60) | -0.85 (-15.06, +13.36) |
| Qwen | +3.32 (-11.33, +17.96) | +4.94 (-8.99, +18.88) | +1.63 (-14.52, +17.77) |

| Learner | Pain - Native | Fixed - Pain | Adaptive - Pain | Fixed - Progress + Pain |
|---|---:|---:|---:|---:|
| Q-learning | +6.93 (-0.64, +14.50) | -1.13 (-4.37, +2.11) | -1.05 (-4.51, +2.40) | -1.46 (-4.09, +1.16) |
| SARSA | +7.31 (+1.34, +13.27) | -2.14 (-6.06, +1.79) | -0.15 (-3.62, +3.32) | -2.69 (-6.33, +0.95) |
| SmolLM2 | +10.81 (-4.20, +25.81) | -12.78 (-29.58, +4.03) | -5.71 (-18.31, +6.90) | +19.29 (+3.47, +35.11) |
| Granite | +14.84 (-0.98, +30.65) | -8.83 (-28.68, +11.02) | -9.68 (-30.32, +10.95) | +6.66 (-12.58, +25.89) |
| Qwen | +24.75 (+15.52, +33.98) | -21.43 (-33.76, -9.10) | -19.81 (-34.28, -5.33) | +21.84 (+7.72, +35.96) |

## Exploratory follow-up on fresh seeds · transfer

| Learner | Native | Pain | Progress + Pain | Fixed | Adaptive |
|---|---:|---:|---:|---:|---:|
| Q-learning | 69.31 | 74.65 | 74.60 | 74.41 | 71.97 |
| SARSA | 68.80 | 73.03 | 74.78 | 74.16 | 74.26 |
| SmolLM2 | 40.20 | 45.15 | 15.15 | 37.24 | 46.95 |
| Granite | 29.11 | 46.56 | 31.62 | 38.49 | 38.57 |
| Qwen | 47.89 | 70.06 | 25.47 | 50.48 | 51.01 |

| Learner | Fixed - Native | Adaptive - Native | Adaptive - Fixed |
|---|---:|---:|---:|
| Q-learning | +5.11 (-2.56, +12.77) | +2.66 (-6.63, +11.96) | -2.44 (-7.09, +2.20) |
| SARSA | +5.35 (-1.29, +12.00) | +5.46 (-0.91, +11.83) | +0.11 (-0.94, +1.15) |
| SmolLM2 | -2.96 (-27.11, +21.19) | +6.75 (-16.13, +29.63) | +9.71 (-3.00, +22.42) |
| Granite | +9.37 (-12.83, +31.57) | +9.46 (-10.42, +29.34) | +0.09 (-17.43, +17.61) |
| Qwen | +2.59 (-17.68, +22.85) | +3.12 (-14.23, +20.47) | +0.53 (-18.86, +19.92) |

| Learner | Pain - Native | Fixed - Pain | Adaptive - Pain | Fixed - Progress + Pain |
|---|---:|---:|---:|---:|
| Q-learning | +5.34 (-2.34, +13.02) | -0.23 (-1.18, +0.72) | -2.68 (-7.31, +1.96) | -0.19 (-1.28, +0.91) |
| SARSA | +4.23 (-2.66, +11.11) | +1.13 (-1.83, +4.09) | +1.23 (-1.34, +3.81) | -0.62 (-1.52, +0.27) |
| SmolLM2 | +4.95 (-15.74, +25.65) | -7.91 (-27.67, +11.84) | +1.79 (-12.80, +16.38) | +22.09 (+1.83, +42.34) |
| Granite | +17.45 (-3.15, +38.04) | -8.07 (-30.84, +14.69) | -7.99 (-31.28, +15.31) | +6.86 (-15.85, +29.58) |
| Qwen | +22.17 (+9.22, +35.13) | -19.58 (-34.75, -4.42) | -19.05 (-34.90, -3.21) | +25.01 (+6.61, +43.41) |

## Reading the data

The [protocol](../../docs/benchmark.md) describes the arms and transfer condition. See [initial outcomes](outcomes.csv) and [follow-up outcomes](followup/outcomes.csv) for goal, hole and timeout probabilities at each checkpoint. Seed-level files give probabilities on a 0–1 scale. Policy files use zero-based tile indices and the letters L, D, R and U for left, down, right and up. Multiple letters indicate a uniform tie.
