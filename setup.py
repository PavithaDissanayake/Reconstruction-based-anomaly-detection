from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="baggage-threat-detection",
    version="1.0.0",
    author="Based on Hassan et al. (2021)",
    description="Unsupervised Anomaly Instance Segmentation for Baggage Threat Recognition",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires='>=3.7',
    install_requires=[
        "tensorflow>=2.10.0",
        "numpy>=1.21.0",
        "opencv-python>=4.5.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "scipy>=1.7.0",
    ],
)
