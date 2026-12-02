"""Ming-Image's sampling schedule, for both backends (ming/engine.py, ming_mlx/engine.py).

inclusionAI's pipeline drives diffusers' FlowMatchEulerDiscreteScheduler with 12 levels from 1 to
0 and the static time shift of scheduler_config.json (6.0) at every image size.  Its code also
computes a resolution-dependent mu and sets config['use_dynamic_shifting'] = True, but that sets
only the config dict's item while set_timesteps reads the attribute, which stays False (diffusers'
FrozenDict), so mu is never used (found by amarck's MLX port; see ming_mlx/__init__.py).
"""

import numpy as np

STEPS = 12
SHIFT = 6.0


def ming_schedule(steps=STEPS, shift=SHIFT):
    """The noise levels, 1 -> 0.  The last is 0, so steps - 1 transformer calls make an image
    (upstream makes one more, from 0 to 0, which changes nothing)."""
    return [float(shift * t / (1.0 + (shift - 1.0) * t)) for t in np.linspace(1.0, 0.0, steps)]


def set_schedules(request):
    """Replace base.py's (Klein) schedules of a request with Ming's, keeping each stage's start level
    (an upscale's init_t, a staged request's via_t): those start there and run the levels below."""
    full = ming_schedule()
    schedules = []
    for old in request.schedules:
        t0 = old[0] if old[0] < 1.0 else None
        schedules.append(full if t0 is None else [t0] + [t for t in full if t < t0])
    request.schedules = schedules
    request.schedule = schedules[request.stage]
    request.steps = len(request.schedule) - 1
    request.ming = True
