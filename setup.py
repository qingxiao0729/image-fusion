from setuptools import setup, find_packages

setup(
    name="image-fusion",
    version="1.0.0",
    description="Multimodal Image and Infrared Spectrum Fusion for Remote Sensing",
    author="qingxiao",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12.0",
        "torchvision>=0.13.0",
        "numpy>=1.21.0",
        "opencv-python>=4.5.0",
        "Pillow>=9.0.0",
        "PyWavelets>=1.3.0",
        "timm>=0.6.0",
        "pyyaml>=6.0",
        "tqdm>=4.60.0",
        "matplotlib>=3.5.0",
        "scikit-image>=0.19.0",
        "scipy>=1.7.0",
    ],
)
