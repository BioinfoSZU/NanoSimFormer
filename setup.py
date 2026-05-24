from setuptools import setup, find_packages
import os

here = os.path.abspath(os.path.dirname(__file__))

# Read version from version.py
version = {}
with open(os.path.join(here, "nano_signal_simulator", "version.py")) as f:
    exec(f.read(), version)

# Read README for long description
with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="nanosimformer",
    version=version["__version__"],
    description="An end-to-end Transformer-based nanopore signal simulator with basecaller guidance",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/BioinfoSZU/NanoSimFormer",
    author="Shaohui Xie, Lulu Ding, Ling Liu, Zexuan Zhu",
    author_email="2060271006@email.szu.edu.cn",
    license="Apache-2.0",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: POSIX :: Linux",
    ],
    keywords="nanopore sequencing signal simulation transformer deep-learning",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy",
        "torch==2.9",
        "torchtune",
        "torchao",
        "tqdm",
        "pysam",
        "pod5",
        "h5py",
        "toml",
        "mappy",
        "biopython",
        "pandas",
        "scipy",
        "flask",
        "ont-bonito",
        "tensorboard",
        "packaging",
        "ont-remora",
    ],
    package_data={
        "nano_signal_simulator": [
            "config.toml",
            # "models/**/*",
        ],
    },
    entry_points={
        "console_scripts": [
            "nanosimformer=nano_signal_simulator.__main__:main",
        ],
    },
    project_urls={
        "Bug Reports": "https://github.com/BioinfoSZU/NanoSimFormer/issues",
        "Source": "https://github.com/BioinfoSZU/NanoSimFormer",
    },
)
