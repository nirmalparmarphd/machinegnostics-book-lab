# Machine Gnostics: Laws of Nature, Encoded — example code

Runnable code for the book *Machine Gnostics: Laws of Nature, Encoded* by Dr. Nirmal Parmar, PhD.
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
| `ch04_the_measurement_model` | 4. The measurement model |
| `ch05_physics_for_the_data_and_history` | 5. Physics for the data and history |
| `ch06_gnostic_characteristics` | 6. Gnostic characteristics (lab1: numpy, lab2: library) |
| `ch07_the_ideal_gnostic_cycle` | 7. The ideal gnostic cycle |
| `ch08_gnostic_distribution_functions` | 8. Gnostic distribution functions |
| `ch09_gnostic_data_tests` | 9. Gnostic data tests |
| `ch10_advanced_data_analysis` | 10. Advanced data analysis |
| `ch11_the_work_process_from_data_to_deployment` | 11. The work process, from data to deployment |
| `ch12_machine_learning_with_two_lenses` | 12. Machine learning with two lenses (`plot.py` draws the figure) |
| `ch13_regression` | 13. Regression (lab1: line and curve, lab2: Anscombe's quartet) |
| `ch14_classification` | 14. Classification |
| `ch15_trees_boosting_and_forests` | 15. Trees, boosting and forests |
| `ch16_clustering_and_forecasting` | 16. Clustering and forecasting (lab1: clustering; lab2: forecasting) |
| `ch17_metrics_and_cross_validation` | 17. Metrics and cross-validation |
| `ch18_validation_mlflow_and_deployment` | 18. Validation, MLflow and deployment (needs `mlflow`; writes `mlflow.db`) |
| `ch19_deep_learning_in_standard_terms` | 19. Deep learning in standard terms (lab1: PyTorch and MAGNET, lab2: tensors, `configure` and autograd) |
| `ch20_the_long_road_to_the_concept_cell` | 20. The long road to the concept cell |
| `ch21_the_mathematics_the_neuron_needs` | 21. The mathematics the neuron needs |
| `ch22_the_ai_gnostic_neuron` | 22. The AI gnostic neuron (logic gates) |
| `ch23_a_stable_scale` | 23. A stable scale |
| `ch24_gnostic_losses_and_backpropagation` | 24. Gnostic losses and backpropagation (about a minute) |
| `ch25_building_magnet_networks` | 25. Building MAGNET networks (lab_moons, lab_wave, lab_encoder; each prints to `output_*.txt`) |
| `ch26_measurement_the_density_of_the_earth` | 26. Measurement: the density of the Earth (notebook `ch26_cavendish.ipynb`; downloads the data) |
| `ch27_uncertainty_in_a_pulsating_heat_pipe` | 27. Uncertainty in a pulsating heat pipe (notebook `ch27_heatpipe.ipynb`; downloads the data; under a minute) |
| `ch28_dissolution_is_the_new_batch_like_the_reference` | 28. Dissolution: is the new batch like the reference? (notebook `ch28_dissolution.ipynb`; downloads the data; needs `pyreadr`) |
| `ch29_regression_sixteen_years_of_employment` | 29. Regression: sixteen years of employment (notebook `ch29_longley.ipynb`; downloads the data) |
| `ch30_classification_three_species_of_iris` | 30. Classification: three species of iris (notebook `ch30_iris.ipynb`; downloads the data) |
| `ch31_clustering_three_species_of_penguin` | 31. Clustering: three species of penguin (notebook `ch31_penguins.ipynb`; downloads the data; about 2 minutes) |
| `ch32_forecasting_three_years_of_shampoo_sales` | 32. Forecasting: three years of shampoo sales (notebook `ch32_shampoo.ipynb`; downloads the data; needs `statsmodels`) |
| `ch33_neural_network_thyroid_function_from_five_blood_tests` | 33. Neural network: thyroid function from five blood tests (notebook `ch33_thyroid.ipynb`; downloads the data; about 6 minutes) |

Part IV (Chapters 19 to 25) uses the deep learning module `machinegnostics.magnet`, which is built on PyTorch; PyTorch is installed with the library. In the book these chapters show the outcome of each script as a plot, drawn by `plot.py`; the printed output is in the output files here. The scripts call `configure(device='cpu', ...)`, the setting the book was run with; the results were checked on CPU, and other devices may differ in the last digits.
