from setuptools import setup, find_packages

setup(
    name="representation-before-proliferation",
    version="1.0.0",
    description="Encoder agreement analysis on fetal ultrasound",
    author="Research team",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20",
        "torch>=1.9",
        "scikit-learn>=1.0",
    ],
    entry_points={
        "console_scripts": [
            "rep-analysis=representation_analysis.cli:main",
        ],
    },
)
