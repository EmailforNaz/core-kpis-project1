"""
kpi_normalizer.py

WHAT IS THIS FILE FOR? (explained simply)
------------------------------------------
Our 15 KPIs are measured in totally different units - some are
percentages (like 99.1%), some are milliseconds (like 13ms), some are
Mbps (like 52). You CANNOT fairly compare "99.1%" to "13ms" directly -
that's like comparing apples to kilometers!

This file's job is to convert EVERY KPI's raw value into the SAME
simple scale: 0 to 100, where:
    100 = perfectly healthy (as good as it gets)
    70  = right at the "warning" line - starting to worry
    40  = right at the "critical" line - serious problem
    0   = at or beyond critical, or worse

Once every KPI is on this same 0-100 "goodness scale," we can finally
compare them fairly and combine them into one overall health score
(that's what health_calculator.py will do next).
"""


def normalize_kpi_value(value: float, kpi_settings: dict) -> float:
    """
    Converts ONE KPI's raw value into a 0-100 "goodness score" using
    that KPI's own normal_min/normal_max and warning/critical
    thresholds from kpi_config.yaml.

    HOW THE MATH WORKS (explained simply):
    We treat the score like a number line with 3 important checkpoints:
        - "perfectly healthy" end of normal range -> maps to 100
        - warning_threshold -> maps to 70
        - critical_threshold -> maps to 40
        - anything WORSE than critical -> keeps dropping toward 0

    We do this by "stretching" or "squeezing" the real-world numbers
    onto our friendly 0-100 scale, one segment at a time - similar to
    how a ruler converts inches to centimeters, just with a few
    different conversion segments instead of one straight line.
    """
    direction = kpi_settings["direction"]
    normal_min = kpi_settings["normal_min"]
    normal_max = kpi_settings["normal_max"]
    warning_threshold = kpi_settings["warning_threshold"]
    critical_threshold = kpi_settings["critical_threshold"]

    if direction == "higher_is_better":
        # For "higher is better" KPIs, the BEST possible value is
        # normal_max, and things get WORSE as the value goes DOWN,
        # crossing warning_threshold, then critical_threshold.
        best_value = normal_max

        if value >= best_value:
            # As good as it gets (or even better than we expected) -> 100
            return 100.0
        elif value >= warning_threshold:
            # Between "best" and "warning" -> score smoothly between 100 and 70.
            return _scale_between(value, warning_threshold, best_value, 70, 100)
        elif value >= critical_threshold:
            # Between "warning" and "critical" -> score smoothly between 70 and 40.
            return _scale_between(value, critical_threshold, warning_threshold, 40, 70)
        else:
            # Worse than critical -> score smoothly between 0 and 40,
            # getting closer to 0 the further past critical it goes.
            # We use a "how far past critical, relative to the whole
            # normal range" idea so the score doesn't just instantly
            # hit 0 the moment it crosses critical.
            distance_past_critical = critical_threshold - value
            normal_range_width = max(normal_max - normal_min, 1e-9)  # avoid divide-by-zero
            fraction_past = min(distance_past_critical / normal_range_width, 1.0)
            return max(40 - (fraction_past * 40), 0.0)

    else:  # direction == "lower_is_better"
        # For "lower is better" KPIs (like Drop Rate, Latency), the
        # BEST possible value is normal_min, and things get WORSE as
        # the value goes UP, crossing warning_threshold, then critical_threshold.
        best_value = normal_min

        if value <= best_value:
            return 100.0
        elif value <= warning_threshold:
            return _scale_between(value, best_value, warning_threshold, 100, 70)
        elif value <= critical_threshold:
            return _scale_between(value, warning_threshold, critical_threshold, 70, 40)
        else:
            distance_past_critical = value - critical_threshold
            normal_range_width = max(normal_max - normal_min, 1e-9)
            fraction_past = min(distance_past_critical / normal_range_width, 1.0)
            return max(40 - (fraction_past * 40), 0.0)


def _scale_between(value, low_input, high_input, low_output, high_output):
    """
    A small helper that does "linear interpolation" - a fancy math term
    for: "if value is X% of the way between low_input and high_input,
    give me the number that is X% of the way between low_output and
    high_output."

    Example: if value is exactly halfway between low_input and
    high_input, this returns exactly halfway between low_output and
    high_output. This is the same math your school ruler uses when you
    read a mark "between" two numbered lines.
    """
    if high_input == low_input:
        # Avoid dividing by zero if the two input bounds are the same.
        return (low_output + high_output) / 2

    fraction = (value - low_input) / (high_input - low_input)
    fraction = min(max(fraction, 0.0), 1.0)  # keep it between 0 and 1
    return low_output + fraction * (high_output - low_output)
