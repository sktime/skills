# sktime agent skills

Agent skills for [sktime](https://github.com/sktime/sktime). The `sktime` skill in
`SKILL.md` teaches a coding agent how to use sktime for forecasting, classification,
regression, clustering, detection and benchmarking. The files in `references/` hold the
details for each task.

## Install in Claude Code

This repository is a Claude Code plugin marketplace. Add it and install the skill:

```bash
claude plugin marketplace add sktime/skills
claude plugin install sktime@sktime
```

## Other agents

Copy `SKILL.md` and the `references/` folder into a folder named `sktime` inside your
agent's skills directory.
