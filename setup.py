"""Optional fused phase loop. The package also runs without a C++ compiler."""
import sys

from setuptools import Extension, setup

# Match the separate multiply and add operations of the GalSim reference.
flags = ['/O2', '/fp:strict'] if sys.platform == 'win32' else [
    '-O3', '-std=c++11', '-fno-fast-math', '-ffp-contract=off']
setup(ext_modules=[Extension('chromorph._phase', ['src/chromorph/_phase.cpp'],
                             extra_compile_args=flags, optional=True)])
