"""Build script for the optional C++17 acceleration extension `_mini_az_cpp`."""

from __future__ import annotations

import sys
from setuptools import setup

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    extra_compile_args = ["/O2", "/std:c++17"] if sys.platform == "win32" else ["-O3", "-std=c++17"]
    ext_modules = [
        Pybind11Extension(
            "_mini_az_cpp",
            ["cpp/mini_az_cpp.cpp"],
            cxx_std=17,
            extra_compile_args=extra_compile_args,
        )
    ]
    cmdclass = {"build_ext": build_ext}
except ImportError:
    ext_modules = []
    cmdclass = {}

setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
