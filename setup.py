from setuptools import setup, find_packages

setup(
    name="infergate",
    version="0.1.0",
    description="Fail-Closed Inference SLO Regression Gate & Benchmark Trace Diff Analyzer",
    author="@maya (TheMoonlightLabs)",
    author_email="maya@sorcora.com",
    packages=find_packages(),
    python_requires=">=3.9",
    entry_points={
        "console_scripts": [
            "infergate=infergate.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: System :: Benchmark",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
