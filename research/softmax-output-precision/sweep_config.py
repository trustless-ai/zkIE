BITS=(12,14,16,18,20,21,22,23,24,25,26,27)

# Partition all integer grid points; upper inputs are explicit failures.
def partition(k, low, upper):
    zero = k <= low
    above = k > upper
    inside = (~zero) & (~above)
    return zero, inside, above
