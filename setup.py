"""Optional CPU extensions. Ordinary installs also run without a compiler."""
import os
import platform
from pathlib import Path
import runpy
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Match the separate multiply and add operations of the GalSim reference.
flags = ['/O2', '/fp:strict'] if sys.platform == 'win32' else [
    '-O3', '-std=c++11', '-fno-fast-math', '-ffp-contract=off']
extensions = [Extension('chromorph._phase', ['src/chromorph/_phase.cpp'],
                        extra_compile_args=flags, optional=True)]

archives = os.environ.get('CHROMORPH_SERSIC_ARCHIVES')
if archives and (sys.platform, platform.machine(), sys.version_info[:2]) == (
        'darwin', 'arm64', (3, 11)):
    extensions.append(Extension('chromorph._sersic_tables', ['native/sersic.cpp'],
                                depends=['native/prepare.py', 'native/fill_rows.inc'],
                                include_dirs=['native'], extra_compile_args=['-std=c++14', '-O2', '-fvisibility=hidden']))


class BuildExtensions(build_ext):
    def build_extension(self, ext):
        if ext.name == 'chromorph._sersic_tables':
            import galsim
            if galsim.__version__ != '2.8.5':
                raise RuntimeError('Parallel tables require GalSim 2.8.5')
            include = Path(galsim.include_dir)
            prepare = runpy.run_path('native/prepare.py')['prepare']
            ext.include_dirs.extend(prepare(archives, Path(self.build_temp) / 'sersic'))
            ext.include_dirs.extend([str(include), str(include / 'galsim')])
        super().build_extension(ext)


setup(ext_modules=extensions, cmdclass={'build_ext': BuildExtensions},
      package_data={'chromorph': ['SERSIC_LICENSES.txt']})
