from setuptools import find_packages, setup


setup(
    name="fraud-detection-mlops",
    version="0.1.0",
    description="Real-time financial transaction fraud detection MLOps project",
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.11,<3.13",
)
