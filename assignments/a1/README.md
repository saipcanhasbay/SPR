# Statistical Pattern Recognition W25 / Assignment 1

Folder for the first [Statistical Pattern Recognition](https://www.geo.tuwien.ac.at/tm/statme_eng.html) exercise at TU Wien W25.

## Information

- Name: Saip-Can Hasbay
- Student Number: 01428723
- Group: 9

## Folder Content

- See the report in [hasbay_group9_SPRW25_report.pdf](hasbay_group9_SPRW25_report.pdf).
- See the tasks in [ex1_eng.pdf](ex1_eng.pdf).
- The [examples](examples/) folder contains the provided example source file.
- The provided data can be found in the [data](data/) folder.
- The source files can be found in the [src][src/] folder.
- The output files from the scripts can be found in the [output][output] folder.

## Installation

We use [Conda](https://docs.conda.io/projects/conda/en/latest/index.html). Conda provides package, dependency, and environment management for any language.

We provide an [environment file (venv.yml)](venv.yml) to create the conda virtual environment. Alternatively `pip` can be used to install the packages.

### Create Environment
```
conda env create -f venv.yml
```

### Activate Environment
```
conda activate ./venv
```

### Using Pip

```
pip install matplotlib
pip install numpy
pip install tqdm 
```

## How to Run?

### Task 1

Either run `python -m src.task1` from the root folder where the `README.md` file resides. Alternatively, if you use Visual Studio Code, we provide [`launch.json`](.vscode/launch.json) to run Task 1.

### Task 2

Either run `python -m src.task2` from the root folder where the `README.md` file resides. Alternatively, if you use Visual Studio Code, we provide [`launch.json`](.vscode/launch.json) to run Task 2.

### Task 5

Either run `python -m src.task5` from the root folder where the `README.md` file resides. Alternatively, if you use Visual Studio Code, we provide [`launch.json`](.vscode/launch.json) to run Task 5.

## General (Copied From the Website)

There are three exercise blocks, which should be solved in groups of three students each. Each block contains both programming and theoretical exercises. I recommend Python/Numpy, but it also possible to use MATLAB or R. Please deliver proper source code (no notebooks!).

Unless stated otherwise, all required functions should be implemented by the group.

Your solution should contain both a technical report in PDF-format, and the source code. Please send them to my e-mail addresss.

I recommend you use PDF-Latex for the report. The report should contain a description of your implemented solution and a discussion of the results.
