"""
    default_tolerance()

The default tolerance below which a number is treated as zero. A Gaussian
state stores only orbitals with occupancy of at least `default_tolerance()`,
and is pure when every stored occupancy is within `default_tolerance()` of 1.
"""
default_tolerance() = 1.0e-12
