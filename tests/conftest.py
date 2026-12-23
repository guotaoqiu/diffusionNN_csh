"""Settings shared by all tests.

The tests that compare two trainings number by number (a training stopped and continued against one run, a
training from a packed file against one from the single files) need sums that are taken in the same order
every time. With several threads the order can differ from run to run on some machines, so the tests run
with one thread.
"""
import torch


def pytest_configure(config):
    torch.set_num_threads(1)
