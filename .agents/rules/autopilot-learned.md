# Project Autopilot — Learned Rules

> Auto-generated from active durable lessons in `profile/lessons.jsonl`. Edit via `/autopilot-learn` or `autopilot_end_lesson`.

- **[zero-gt-leakage-gate]** (`project_decision`, `project:RL-factory`): Never pass Twin-Lab ground truth into calibration, link completion, PPO rewards, or promotion gates; use walk-forward public holdout splits (train / gate / external_test).
  - *Applies when:* Designing or modifying inference, surrogate, RL-Factory, or evaluation pipelines
- **[explicit-push-only]** (`general_preference`, `general`): Never run git push without explicit user confirmation; keep commits local until requested.
  - *Applies when:* Finishing tasks or milestones with git commits
- **[cpu-torch-wheel]** (`project_decision`, `project:RL-factory`): Always install PyTorch via --index-url https://download.pytorch.org/whl/cpu to avoid downloading multi-GB CUDA wheels.
  - *Applies when:* Installing or upgrading torch in this environment
- **[matpower-low-kv-guard]** (`project_decision`, `project:RL-factory`): For MATPOWER low-voltage buses (vn_kv < 10.0), never mix catalog ohm/km priors directly; use relative lognormal scaling or median same-voltage-class line parameters.
  - *Applies when:* Coarsening, synthesizing, or predicting parameters for buses with vn_kv < 10.0 kV
- **[git-conv-a04745]** (`project_decision`, `project:RL-factory`): Follow Conventional Commits style (feat, chore) for commits in RL-factory.
  - *Applies when:* Creating commits in RL-factory.
