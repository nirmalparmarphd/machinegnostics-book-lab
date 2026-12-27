# Machine Gnostics: Small Data, Big Impact — example code

Runnable code for the book *Machine Gnostics: Small Data, Big Impact* by Dr. Nirmal Parmar, PhD.
One folder per chapter. Each folder holds the script printed in the book (`lab.py`) and the output it printed when the book was checked (`output.txt`). Where a chapter has a plot, `plot.py` draws it in colour and greyscale (`*_bw.png`), using the shared style in `mgplot.py`.

## Set up
Python 3.11 or newer:

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install machinegnostics==0.0.8 matplotlib

## Run
    cd ch01_when_averages_lie
    python lab.py

The scripts fix their random seeds, so with library version 0.0.8 your output should match `output.txt`.

| Folder | Chapter |
|---|---|
| `ch01_when_averages_lie` | 1. When averages lie |
| `ch02_two_lenses_on_the_same_data` | 2. Two lenses on the same data |
| `ch03_small_data_big_decisions` | 3. Small data, big decisions |
| `ch04_your_workbench` | 4. Your workbench (the first run: check the installation, one mistyped reading) |
| `ch05_the_measurement_model` | 5. The measurement model |
| `ch06_physics_for_the_data_and_history` | 6. Physics for the data and history |
| `ch07_gnostic_characteristics` | 7. Gnostic characteristics (lab1: numpy, lab2: library) |
| `ch08_the_ideal_gnostic_cycle` | 8. The ideal gnostic cycle |
| `ch09_gnostic_distribution_functions` | 9. Gnostic distribution functions |
| `ch10_gnostic_data_tests` | 10. Gnostic data tests |
| `ch11_advanced_data_analysis` | 11. Advanced data analysis |
| `ch12_the_work_process_from_data_to_deployment` | 12. The work process, from data to deployment |
| `ch13_machine_learning_with_two_lenses` | 13. Machine learning with two lenses (`plot.py` draws the figure) |
| `ch14_regression` | 14. Regression (lab1: line and curve, lab2: Anscombe's quartet) |
| `ch15_classification` | 15. Classification |
| `ch16_trees_boosting_and_forests` | 16. Trees, boosting and forests |
| `ch17_clustering_and_forecasting` | 17. Clustering and forecasting (lab1: clustering; lab2: forecasting) |
| `ch18_metrics_and_cross_validation` | 18. Metrics and cross-validation |
| `ch19_validation_mlflow_and_deployment` | 19. Validation, MLflow and deployment (needs `mlflow`; writes `mlflow.db`) |
| `ch20_deep_learning_in_standard_terms` | 20. Deep learning in standard terms (lab1: PyTorch and MAGNET, lab2: tensors, `configure` and autograd) |
| `ch21_the_long_road_to_the_concept_cell` | 21. The long road to the concept cell |
| `ch22_the_mathematics_the_neuron_needs` | 22. The mathematics the neuron needs |
| `ch23_the_ai_gnostic_neuron` | 23. The AI gnostic neuron (logic gates) |
| `ch24_a_stable_scale` | 24. A stable scale |
| `ch25_gnostic_losses_and_backpropagation` | 25. Gnostic losses and backpropagation (about a minute) |
| `ch26_building_magnet_networks` | 26. Building MAGNET networks (lab_moons, lab_wave, lab_encoder; each prints to `output_*.txt`) |
| `ch27_measurement_the_density_of_the_earth` | 27. Measurement: the density of the Earth (notebook `ch27_cavendish.ipynb`; downloads the data) |
| `ch28_uncertainty_in_a_pulsating_heat_pipe` | 28. Uncertainty in a pulsating heat pipe (notebook `ch28_heatpipe.ipynb`; downloads the data; under a minute) |
| `ch29_dissolution_is_the_new_batch_like_the_reference` | 29. Dissolution: is the new batch like the reference? (notebook `ch29_dissolution.ipynb`; downloads the data; needs `pyreadr`) |
| `ch30_regression_sixteen_years_of_employment` | 30. Regression: sixteen years of employment (notebook `ch30_longley.ipynb`; downloads the data) |
| `ch31_classification_three_species_of_iris` | 31. Classification: three species of iris (notebook `ch31_iris.ipynb`; downloads the data) |
| `ch32_clustering_three_species_of_penguin` | 32. Clustering: three species of penguin (notebook `ch32_penguins.ipynb`; downloads the data; about 2 minutes) |
| `ch33_forecasting_three_years_of_shampoo_sales` | 33. Forecasting: three years of shampoo sales (notebook `ch33_shampoo.ipynb`; downloads the data; needs `statsmodels`) |
| `ch34_neural_network_thyroid_function_from_five_blood_tests` | 34. Neural network: thyroid function from five blood tests (notebook `ch34_thyroid.ipynb`; downloads the data; about 6 minutes) |

Part IV (Chapters 20 to 26) uses the deep learning module `machinegnostics.magnet`, which is built on PyTorch; PyTorch is installed with the library. In the book these chapters show the outcome of each script as a plot, drawn by `plot.py`; the printed output is in the output files here. The scripts call `configure(device='cpu', ...)`, the setting the book was run with; the results were checked on CPU, and other devices may differ in the last digits.
