from setuptools import setup, Extension

ext_modules = [
    Extension(
        "majiang_cpp",
        ["check_win.cpp"],
        include_dirs=[],  # pybind11的include路径将在运行时自动添加
        language='c++',
    ),
]

setup(
    name="majiang_cpp",
    version="0.1",
    description="A Majiang winning hand checker",
    ext_modules=ext_modules,
    setup_requires=["pybind11>=2.4.3"],
    install_requires=["pybind11>=2.4.3", "numpy"],
)
