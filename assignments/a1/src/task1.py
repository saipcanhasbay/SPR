"""
Implements the bullet points from 1 UE-I.1, ex1_eng.pdf.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import src.utils as utils
import logging


def main():
    # logging related
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logging.info("Setup logger.")

    # configuration
    base_seed = 2025
    n_repeats = 20
    training_set_ratio = 2 / 3
    ks = list(range(1, 51))
    n_folds = 5
    x_path = "data/perceptrondata.txt"
    y_path = "data/perceptrontarget2.txt"

    try:
        X, y = utils.load_perceptron_data(x_path, y_path)
        logging.info("Successfully read the features and labels.")
    except FileNotFoundError as e:
        print(str(e))
        return

    # TODO


if __name__ == "__main__":
    main()
