import numpy as np

Z95 = 1.96  # z value for a 95% confidence interval

def readings_needed(margin):
    """Readings needed for a 95% interval of half-width margin*sigma."""
    return int(np.ceil((Z95 / margin) ** 2))

print("Readings needed for a 95% confidence interval of the mean")
for label, margin in [("sigma/2", 1 / 2), ("sigma/4", 1 / 4),
                      ("sigma/10", 1 / 10)]:
    n = readings_needed(margin)
    print(f"  margin {label:8s} -> {n:4d} readings")

# A mini gnostic audit of three illustrative problems:
# (decision, readings available, can one reading change it?, stakes)
problems = [
    ("Batch release", 40, True, "high"),
    ("Pump service", 30, True, "medium"),
    ("Checkout page", 2_000_000, False, "medium"),
]
needed = readings_needed(1 / 4)
print(f"\nAudit, target sigma/4 ({needed} readings)")
for decision, n, one_reading, stakes in problems:
    small = n < needed or one_reading
    if not small:
        response = "statistics, gnostic check"
    elif stakes == "high":
        response = "resolve with Machine Gnostics"
    else:
        response = "add the gnostic lens"
    size = "small" if small else "big"
    print(f"  {decision:14s} {n:>8d}  {size:5s}  {response}")
