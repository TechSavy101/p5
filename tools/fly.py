#!/usr/bin/env python3
"""ros_node with the P5 run limit: runs end after 3 minutes instead of 2.

    PYTHONPATH=Code:$PYTHONPATH python3 ../p5_starter/tools/fly.py \\
        --topic /vicon/<object>/<object> ... --policy policy_template:FinalRacer

Every flag is ros_node's and means the same (python3 -m splat_hitl.ros_node -h
lists them), plus one:

    --max-duration-s S    end the run after S seconds (default 180)

splat_hitl's ros_node ends each run after 120 s. This does not change
splat_hitl: it starts ros_node with a longer limit and passes every other flag
through untouched. Run it where you would run ros_node: in the lab container.
"""
import argparse
import functools
import sys

import splat_hitl.ros_node as ros_node
from splat_hitl.runtime import RuntimeConfig


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--max-duration-s", type=float, default=180.0)
    a, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    if not 1.0 <= a.max_duration_s <= 600.0:
        sys.exit("--max-duration-s %.0f: pick between 1 and 600 s" % a.max_duration_s)

    # ros_node builds its RuntimeConfig, and then its Runtime, from these names
    # when it starts, so a longer limit given here is the one the run gets.
    ros_node.RuntimeConfig = functools.partial(RuntimeConfig,
                                               max_duration_s=a.max_duration_s)
    runtime = ros_node.Runtime

    def checked_runtime(*args, **kwargs):
        rt = runtime(*args, **kwargs)
        print("fly.py: this run ends after %.0f s" % rt.cfg.max_duration_s)
        return rt

    ros_node.Runtime = checked_runtime
    return ros_node.main(rest)


if __name__ == "__main__":
    sys.exit(main())
