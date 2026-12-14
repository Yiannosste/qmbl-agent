# python st.py JOB [RUN ...]: last training step of each run, then the job status and the node counts.
import json, sys

import azjob


def last(run):
    try:
        x = json.loads(azjob.get(f"runs/{run}/history.json"))[-1]
        return (f"{run}: {x['stage']} it {x['it']} E {x['E']:.6f} +- {x['sigma']:.1e} var {x['var']:.2e} "
                f"acc {x['acc']:.2f} t {x['t']:.0f}s")
    except Exception as err:
        return f"{run}: no history ({type(err).__name__})"


if __name__ == "__main__":
    for r in sys.argv[2:]:
        print(last(r))
    print(sys.argv[1], azjob.status(sys.argv[1]), azjob.nodes()[1])
