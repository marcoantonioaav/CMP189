import os
import subprocess
from setuptools import setup, find_packages, Extension
from setuptools.command.build_ext import build_ext


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        ext_dir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={ext_dir}",
            f"-DPYTHON_EXECUTABLE={os.sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release"
        ]
        build_temp = os.path.abspath(self.build_temp)
        os.makedirs(build_temp, exist_ok=True)
        subprocess.check_call(["cmake", os.path.abspath(".")] + cmake_args, cwd=build_temp)
        subprocess.check_call(["cmake", "--build", ".", "--target", "_vortex"], cwd=build_temp)


setup(
    name="vortex",
    version="1.0.0",
    description="VORTEX: Voronoi Tree Index for Exact and (1+eps)-Approximate Nearest Neighbor Search",
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=[Extension("_vortex", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
    python_requires=">=3.8",
)
