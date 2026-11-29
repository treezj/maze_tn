# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 19:00:50 2026

@author: jonat
"""


import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

# Path to the folder containing Cargo.toml
PROJECT_DIR = Path(__file__).parent / "a_star"


def run(command, cwd=None):
    subprocess.run(command, cwd=cwd, check=True)


def check_cargo():
    print("Checking Cargo installation...")

    cargo_path = shutil.which("cargo")

    if cargo_path is None:
        raise EnvironmentError(
            "Cargo was not found! Please install Rust and Cargo "
            "and make sure they are available in your system PATH."
        )

    print(f"Cargo found: {cargo_path}")

    run(["cargo", "--version"])


def main():
    if not (PROJECT_DIR / "Cargo.toml").exists():
        raise FileNotFoundError(
            f"Cargo.toml not found in {PROJECT_DIR}"
        )

    # Check whether cargo exists.
    check_cargo()

    print(f"\nUsing Python: {sys.executable}")

    # Make sure maturin is installed
    print("\nInstalling maturin...")

    run([
        sys.executable, "-m", "pip",
        "install", "--upgrade", "maturin"
    ])
    
    # Build the rust project using maturin build
    # Maturin develop requires a virtual env which spyder doesnt use.
    print("\nBuilding Rust project...")

    with tempfile.TemporaryDirectory() as temp_dir:
        run([
            sys.executable, "-m", "maturin",
            "build",
            "--release",
            "--out", temp_dir
        ], cwd=PROJECT_DIR)

        # 4. Install generated wheel
        wheels = list(Path(temp_dir).glob("*.whl"))

        if not wheels:
            raise FileNotFoundError("No wheel was generated!")

        wheel = wheels[0]

        print(f"\nInstalling: {wheel.name}")

        run([
            sys.executable, "-m", "pip",
            "install", "--force-reinstall",
            str(wheel)
        ])

    print("\nSuccessfully built and installed Rust package!")
    print(f"Installed into: {sys.executable}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"\nCommand failed with exit code {e.returncode}")
    except Exception as e:
        print(f"\nError: {e}")