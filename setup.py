# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pathlib import Path

from setuptools import find_namespace_packages, setup

version_folder = os.path.dirname(os.path.join(os.path.abspath(__file__)))

with open(os.path.join(version_folder, "verl/version/version")) as f:
    __version__ = f.read().strip()

install_requires = [
    "accelerate",
    "codetiming",
    "colorlog",
    "datasets",
    "dill",
    "math-verify[antlr4-9-3]==0.9.0",
    "gymnasium",
    "hydra-core",
    "multiprocess==0.70.16",
    "numpy",
    "pandas",
    "peft==0.15.2",
    "psutil",
    "pyarrow>=19.0.0",
    "pybind11",
    "pylatexenc",
    "ray[default]",
    "torchdata",
    "tensordict",
    "transformers",
    "wandb",
    "packaging>=20.0",
]

extras_require = {"test": ["pytest"], "vllm": ["vllm==0.18.0"]}

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="verl",
    version=__version__,
    package_dir={"": "."},
    packages=find_namespace_packages(include=["verl", "verl.*", "agent_system", "agent_system.*", "tools", "tools.*"]),
    url="https://github.com/tmlr-group/TACA",
    license="Apache 2.0",
    author="Bytedance - Seed - MLSys",
    author_email="zhangchi.usc1992@bytedance.com, gmsheng@connect.hku.hk",
    description="Transition-Aware Credit Assignment for tool-augmented math reasoning",
    install_requires=install_requires,
    extras_require=extras_require,
    package_data={
        "": ["version/*"],
        "verl": ["trainer/config/**/*.yaml", "trainer/config/*.yaml", "**/*.yaml"],
    },
    include_package_data=True,
    long_description=long_description,
    long_description_content_type="text/markdown",
)
