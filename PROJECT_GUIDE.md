# Columbia Seminar: From Quant Models to AI Systems — MATLAB Workshop

## Project Overview

Four self-contained MATLAB scripts, one per hour of the Columbia University workshop
"From Quant Models to AI Systems: How Risk Management Is Learning to Ask Better Questions."

Each script is a comprehensive, documented walkthrough that a new user can run section-by-section.

## File Structure

```
Work_BuildItInADay/
├── CLAUDE.md                    # This file — project conventions
├── Hour1_ClassicalQuant.m       # Era I: Bias-variance, OLS, Ridge, Shrinkage
├── Hour2_MachineLearning.m      # Era II: Trees, Boosting, MLP, RNN, Grand Comparison
├── Hour3_FactorInvesting.m      # Era III: Factor Crowding, RMT, HRP, Denoising
└── Hour4_AIGovernance.m         # Governance: DSR, PBO, Feature Importance, FracDiff, Meta-Label
```

## Conventions

### MATLAB Version
- Target: MATLAB R2025b
- Required Toolboxes: Statistics and Machine Learning, Deep Learning, Financial, Optimization
- All scripts must run without Simulink

### Coding Standards
- Each script uses `%% Section` headers so it runs cell-by-cell in the MATLAB Editor
- Every section opens with a comment block explaining *what* it demonstrates and *why*
- All random seeds set via `rng(42)` (or per-section seeds) for reproducibility
- Figures use `figure('Name', ...)` with descriptive titles, axis labels, and legends
- No external data files — all data is synthetically generated inside each script
- No references to external tools, chatbots, or code-generation utilities

### Narrative Arc
The scripts follow the seminar's three-era thesis:
1. **Hour 1** — Classical Quant: "What is the risk?" — models we trusted
2. **Hour 2** — Machine Learning: "What patterns predict risk we're missing?" — expanding scope
3. **Hour 3** — Factor Investing: where classical meets modern — crowding, RMT, HRP
4. **Hour 4** — Governance: "What questions should we be asking?" — DSR, PBO, meta-labeling

### Key Formulas (reference for implementation)
- Prediction Risk: Risk = Bias² + Variance + σ²_ε
- Ridge: β̂ = (X'X + λI)⁻¹X'y
- Marchenko-Pastur bounds: λ± = σ²(1 ± 1/√q)²
- Condition number: κ(Σ) = λ_max / λ_min
- False Discovery: P(≥1 FP) = 1 − (1−α)^N
- Expected max SR under null: E[max SR] ≈ σ_SR √(2 ln N)
- DSR = Φ((SR̂ − SR₀) / SE(SR̂))
- Fractional diff weights: ω_k = ω_{k-1} · (−(d−k+1)/k)
- Kelly fraction: f* = p − (1−p)/b

### Section-Naming Convention
Each demo section is named: `%% Demo X: Title — Brief Description`
Sections within a demo use `%` comment blocks (not `%%`) to avoid splitting the cell.

### Error Handling
- Use `try/catch` around deep-learning sections that may fail if GPU is unavailable
- Provide fallback CPU paths where relevant
- Print warnings rather than erroring when optional toolboxes are missing
