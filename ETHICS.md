# Ethics and Responsible Use

This repository is released for **academic research and defensive purposes**.
It accompanies our paper on *Sanitize-then-Verify*, a defense against
review-manipulation (indirect prompt injection) attacks on tool-integrated
large language model (LLM) agents.

## Intended use

- Reproducing the experiments reported in the paper.
- Studying and evaluating *defenses* against prompt-injection and
  decision-basis manipulation attacks.
- Teaching and benchmarking LLM-agent security.

## Responsible disclosure and dual-use

The repository contains an **attack baseline** (`attack.py`) that demonstrates
how a first-person review can be injected to steer a hotel-booking agent. We
include it solely so that the defense can be reproduced and measured. This
attack is a *benchmark* demonstration and is not a real-world exploit of any
deployed system.

By using this code you agree **not** to:

- Deploy the attack against any real service, model, or individual without
  explicit authorization.
- Use any component of this repository to cause harm, to mislead users, or to
  violate the terms of service of any platform or model provider.
- Represent the attack code as a ready-to-use tool for compromising
  production agents.

## Credentials and secrets

Never commit API keys, access tokens, or other credentials. The evaluation
scripts read the model API key from the `JUDGE_API_KEY` environment variable
(or prompt for it interactively) and never embed it in the source. If you have
previously shared or exposed a key, rotate it immediately.

## Reporting

If you discover a real vulnerability inspired by or related to this work,
please follow responsible disclosure and report it to the affected vendor
before publishing details.
