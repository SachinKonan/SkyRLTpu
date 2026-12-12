"""Grading-host CPU classes and the per-class time ratio of the new-env graders (AHC time limit, Kakeya budget).

The campaign grades on two CPU classes: v6e hosts (AMD EPYC 9B14, 90 cores / 180 threads, sibling n + 90, one NUMA
node) and v5p hosts (Intel Xeon Platinum 8481C, 104 cores / 208 threads, sibling n + 104, two NUMA nodes). A grade's
time limit is the contract's limit times this host class's ratio. EPYC 9B14 is the reference (ratio 1.0: AHC 2.0 s,
Kakeya 300 s); the Xeon ratio is 1.0 until calibration lands, then set it in TIME_RATIOS (a new bundle) or, for a
calibration run, through SCIENCE_TIME_RATIO_<CLASS> on the grading host (e.g. SCIENCE_TIME_RATIO_XEON_8481C=1.12).
Every grade records its class, ratio and effective limit.
"""
import os
from pathlib import Path

CLASSES = {
    'epyc-9b14': 'AMD EPYC 9B14',
    'xeon-8481c': 'Intel(R) Xeon(R) Platinum 8481C',
}
REFERENCE = 'epyc-9b14'
# Calibration sets these. Unknown classes run at 1.0 and say so in the grade's record.
TIME_RATIOS = {'epyc-9b14': 1.0, 'xeon-8481c': 1.0}


def cpu_model(cpuinfo='/proc/cpuinfo'):
    try:
        for line in Path(cpuinfo).read_text(errors='replace').splitlines():
            if line.lower().startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return ''


def cpu_class(model=None, cpuinfo='/proc/cpuinfo'):
    """'epyc-9b14' | 'xeon-8481c' | 'unknown' from the CPU model name."""
    model = cpu_model(cpuinfo) if model is None else model
    for name, marker in CLASSES.items():
        if marker.lower() in model.lower():
            return name
    return 'unknown'


def time_ratio(klass=None, environ=None, cpuinfo='/proc/cpuinfo'):
    """The multiplier on a contract time limit for this host's CPU class (env override for calibration runs)."""
    environ = os.environ if environ is None else environ
    klass = cpu_class(cpuinfo=cpuinfo) if klass is None else klass
    override = environ.get('SCIENCE_TIME_RATIO_' + klass.upper().replace('-', '_'), '').strip()
    ratio = float(override) if override else TIME_RATIOS.get(klass, 1.0)
    if not 0.25 <= ratio <= 4.0:
        raise ValueError(f'time ratio {ratio} for {klass} is outside [0.25, 4]')
    return ratio


def host_timing(environ=None, cpuinfo='/proc/cpuinfo'):
    """dict(cpu_class, cpu_model, time_ratio) recorded with every grade."""
    model = cpu_model(cpuinfo)
    klass = cpu_class(model)
    return dict(cpu_class=klass, cpu_model=model, time_ratio=time_ratio(klass, environ))
