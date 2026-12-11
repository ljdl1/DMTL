_base_ = '../dmtl.py'

strategy = dict(
    type='repeated_sequence',  # or round_robin
    sequence=[1, 2, 2, 0, 0, 0]
)