# Build an ML Pipeline for Short-Term Rental Prices in NYC
You are working for a property management company renting rooms and properties for short periods of 
time on various rental platforms. You need to estimate the typical price for a given property based 
on the price of similar properties. Your company receives new data in bulk every week. The model needs 
to be retrained with the same cadence, necessitating an end-to-end pipeline that can be reused.

In this project you will build such a pipeline.

## Project Submission

### Required Project Links

- [GitHub Repository](https://github.com/bv6sr5kkpm-prog/Project-Build-an-ML-Pipeline-Starter)
- [Weights & Biases Project](https://wandb.ai/otobar-western-governors-university/nyc_airbnb)

### Project Overview

This project implements an end-to-end machine learning pipeline for predicting short-term rental prices in NYC using a Random Forest regression model.

The pipeline includes:
- Data acquisition and exploratory data analysis
- Data cleaning and preprocessing
- Automated data validation
- Stratified training, validation, and test data splitting
- Random Forest model training
- Hyperparameter optimization using Hydra
- Model selection and test set evaluation
- Model versioning and experiment tracking using MLflow and W&B
- Pipeline releases and retraining on new data

### Selected Production Model

The best-performing model on the original dataset was selected based on the lowest validation Mean Absolute Error (MAE).

| Hyperparameter | Selected Value |
|---|---:|
| Number of estimators | 100 |
| Maximum depth | 15 |
| Minimum samples split | 4 |
| Minimum samples leaf | 3 |
| Maximum features | 0.5 |
| Random seed | 42 |

The selected model is available in W&B as `random_forest_export:v3` with the `prod` alias.

### Model Performance

| Metric | Validation Set | Test Set |
|---|---:|---:|
| R² | 0.55192 | 0.56405 |
| MAE | $34.13 | $33.85 |

The validation and test results are comparable, indicating no obvious evidence of overfitting based on this comparison.

### Pipeline Releases

#### Version 1.0.0

- Completed the initial machine learning pipeline.
- Successfully trained and tested the production model using sample1.csv.
- Detected invalid geographic coordinates when processing sample2.csv.

[View Release 1.0.0](https://github.com/bv6sr5kkpm-prog/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.0)

#### Version 1.0.1

- Added geographic boundary filtering to the data cleaning component.
- Resolved the geographic validation failure encountered with sample2.csv.
- Successfully passed all six data validation tests.
- Successfully retrained and exported a new Random Forest model.

[View Release 1.0.1](https://github.com/bv6sr5kkpm-prog/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.1)

### Updated Model Performance

The updated pipeline was successfully executed using sample2.csv.

| Validation Metric | Result |
|---|---:|
| R² | 0.57986 |
| MAE | $32.42 |

These results were obtained using a new data sample and are reported separately from the original production model.

### Development Environment

- Python 3.13
- MLflow 3.3.2
- Weights & Biases 0.24.1
- Scikit-learn 1.7.2
- Hydra 1.3.2
- Conda
- macOS

The W&B SDK was upgraded from version 0.24.0 to 0.24.1 across all pipeline environments to address a known data upload issue.

## Table of contents

- [Preliminary steps](#preliminary-steps)
  * [Fork the Starter Kit](#fork-the-starter-kit)
  * [Create environment](#create-environment)
  * [Get API key for Weights and Biases](#get-api-key-for-weights-and-biases)
  * [The configuration](#the-configuration)
  * [Running the entire pipeline or just a selection of steps](#Running-the-entire-pipeline-or-just-a-selection-of-steps)
  * [Pre-existing components](#pre-existing-components)

## Preliminary steps

### Supported Operating Systems

This project is compatible with the following operating systems:

- **Ubuntu 22.04** (Jammy Jellyfish) - both Ubuntu installation and WSL (Windows Subsystem for Linux)
- **Ubuntu 24.04** - both Ubuntu installation and WSL (Windows Subsystem for Linux)
- **macOS** - compatible with recent macOS versions

Please ensure you are using one of the supported OS versions to avoid compatibility issues.

### Python Requirement

This project requires **Python 3.13**. Please ensure that you have Python 3.13 installed and set as the default version in your environment to avoid any runtime issues.

### Fork the Starter kit
Go to [https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter](https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter)
and click on `Fork` in the upper right corner. This will create a fork in your Github account, i.e., a copy of the
repository that is under your control. Now clone the repository locally so you can start working on it:

```
git clone https://github.com/[your github username]/Project-Build-an-ML-Pipeline-Starter.git
```

and go into the repository:

```
cd Project-Build-an-ML-Pipeline-Starter
```
Commit and push to the repository often while you make progress towards the solution. Remember 
to add meaningful commit messages.

### Create environment
Make sure to have conda installed and ready, then create a new environment using the ``environment.yaml``
file provided in the root of the repository and activate it:

```bash
> conda env create -f environment.yml
> conda activate nyc_airbnb_dev
```

### Get API key for Weights and Biases
Let's make sure we are logged in to Weights & Biases. Get your API key from W&B by going to 
[https://wandb.ai/authorize](https://wandb.ai/authorize) and click on the + icon (copy to clipboard), 
then paste your key into this command:

```bash
> wandb login [your API key]
```

You should see a message similar to:
```
wandb: Appending key for api.wandb.ai to your netrc file: /home/[your username]/.netrc
```


### The configuration
As usual, the parameters controlling the pipeline are defined in the ``config.yaml`` file defined in
the root of the starter kit. We will use Hydra to manage this configuration file. 
Open this file and get familiar with its content. Remember: this file is only read by the ``main.py`` script 
(i.e., the pipeline) and its content is
available with the ``go`` function in ``main.py`` as the ``config`` dictionary. For example,
the name of the project is contained in the ``project_name`` key under the ``main`` section in
the configuration file. It can be accessed from the ``go`` function as 
``config["main"]["project_name"]``.

NOTE: do NOT hardcode any parameter when writing the pipeline. All the parameters should be 
accessed from the configuration file.

### Running the entire pipeline or just a selection of steps
In order to run the pipeline when you are developing, you need to be in the root of the starter kit, 
then you can execute as usual:

```bash
>  mlflow run .
```
This will run the entire pipeline.

When developing it is useful to be able to run one step at the time. Say you want to run only
the ``download`` step. The `main.py` is written so that the steps are defined at the top of the file, in the 
``_steps`` list, and can be selected by using the `steps` parameter on the command line:

```bash
> mlflow run . -P steps=download
```
If you want to run the ``download`` and the ``basic_cleaning`` steps, you can similarly do:
```bash
> mlflow run . -P steps=download,basic_cleaning
```
You can override any other parameter in the configuration file using the Hydra syntax, by
providing it as a ``hydra_options`` parameter. For example, say that we want to set the parameter
modeling -> random_forest -> n_estimators to 10 and etl->min_price to 50:

```bash
> mlflow run . \
  -P steps=download,basic_cleaning \
  -P hydra_options="modeling.random_forest.n_estimators=10 etl.min_price=50"
```

### Pre-existing components
In order to simulate a real-world situation, we are providing you with some pre-implemented
re-usable components. While you have a copy in your fork, you will be using them from the original
repository by accessing them through their GitHub link, like:

```python
_ = mlflow.run(
                f"{config['main']['components_repository']}/get_data",
                "main",
                version='main',
                env_manager="conda",
                parameters={
                    "sample": config["etl"]["sample"],
                    "artifact_name": "sample.csv",
                    "artifact_type": "raw_data",
                    "artifact_description": "Raw file as downloaded"
                },
            )
```
where `config['main']['components_repository']` is set to 
[https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter/tree/main/components](https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter/tree/main/components).
You can see the parameters that they require by looking into their `MLproject` file:

- `get_data`: downloads the data. [MLproject](https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter/blob/main/components/get_data/MLproject)
- `train_val_test_split`: segrgate the data (splits the data) [MLproject](https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter/blob/main/components/train_val_test_split/MLproject)

## In case of errors

### Environments
When you make an error writing your `conda.yml` file, you might end up with an environment for the pipeline or one
of the components that is corrupted. Most of the time `mlflow` realizes that and creates a new one every time you try
to fix the problem. However, sometimes this does not happen, especially if the problem was in the `pip` dependencies.
In that case, you might want to clean up all conda environments created by `mlflow` and try again. In order to do so,
you can get a list of the environments you are about to remove by executing:

```
> conda info --envs | grep mlflow | cut -f1 -d" "
```

If you are ok with that list, execute this command to clean them up:

**_NOTE_**: this will remove *ALL* the environments with a name starting with `mlflow`. Use at your own risk

```
> for e in $(conda info --envs | grep mlflow | cut -f1 -d" "); do conda uninstall --name $e --all -y;done
```

This will iterate over all the environments created by `mlflow` and remove them.

### MLflow & Wandb

If you see the any error while running the command:

```
> mlflow run .
```

Please, make sure all steps are using **the same** python version and that you have **conda installed**. Additionally, *mlflow* and *wandb* packages are crucial and should have the same version.


## License

[License](LICENSE.txt)


## Reviewer Feedback and Resubmission Evidence

The initial project submission passed 19 of 22 rubric requirements. The remaining three requirements were addressed by providing additional evidence from my project and reproducing the expected initial pipeline failure.

### Q6 - Reference Dataset Alias

The `reference` alias is assigned to `clean_sample.csv:v0`, which was originally generated using `sample1.csv`.

The `reference` alias is assigned to `clean_sample.csv:v0`, which was originally generated using `sample1.csv`.

The original reference dataset is intentionally preserved for statistical distribution testing. The `latest` alias now points to v2 following successful processing of the second data sample.

![Q6 - Reference Dataset Alias](images/wandb-tag-data-test.png)

### Q17 - Pipeline Lineage Visualization

The following screenshot shows the artifact lineage from my project, `nyc_airbnb`, including data acquisition, cleaning data splitting, Random Forest training, model export, and production model testing.

![Q17 - Pipeline Lineage](images/wandb-pipeline-graph.png)

### Q19 - Expected Initial Pipeline Failure

The initial failure was reproduced using GitHub release `1.0.0` and `sample2.csv` in the project to preserve the original project's artifact and production model.

The data validation results were:

| Metric | Result |
| --- | --- |
| Pipeline version | 1.0.0 |
| Dataset | sample2.csv |
| Records evaluated | 46,428 |
| Tests passed | 5 |
| Tests failed | 1 |
| Failed test | test_proper_boundaries |
| Invalid geographic records | 1 |
| Expected error | AssertionError |

![Q19 - Expected Pipeline Failure](images/sample2-initial-failure.png)

The geographic validation failure demonstrates that the
automated data quality checks correctly detect properties
outside the permitted NYC geographic boundaries.

This issue was resolved in release `1.0.1` by adding
longitude and latitude filtering to the basic cleaning step.
The corrected release successfully passed all six data
validation tests and trained a new Random Forest model.

### Project Links

- [GitHub Repository](https://github.com/bv6sr5kkpm-prog/Project-Build-an-ML-Pipeline-Starter)
- [Original W&B Project](https://wandb.ai/otobar-western-governors-university/nyc_airbnb)
- [Release 1.0.0](https://github.com/bv6sr5kkpm-prog/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.0)
- [Release 1.0.1](https://github.com/bv6sr5kkpm-prog/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.1)