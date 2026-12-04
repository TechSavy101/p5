#!/usr/bin/env python3
"""(ours) The starter's policy_template.py, filled in, lives in policy.py: the
submission tree asks for policy.py. This file only re-exports its classes, so
every command that names policy_template still works:

    tools/check_setup.py --code Code                           # imports policy_template.FinalRacer
    tools/fly.py ... --policy policy_template:FinalRacer        # same class as policy:FinalRacer
"""
from policy import FinalRacer, HoverHere, RLRacer  # noqa: F401  (re-exported)
