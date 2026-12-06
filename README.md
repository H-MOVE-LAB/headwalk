
# HeadWalk

**A Python toolbox for gait analysis using head-worn inertial sensors**

HeadWalk is a research-oriented Python toolbox for gait assessment
using inertial measurement units (IMUs) worn on the head, with a
particular focus on mobility assessment in healthy individuals and
people with Parkinson's disease (PwPD).

The toolbox provides a unified implementation of state-of-the-art
gait event detection algorithms, facilitating their application,
optimisation, validation, and comparison on different datasets.

## Features

- Implementation of 11 gait event detection algorithms.
- Signal processing, signal decomposition, and deep learning approaches (pre-trained CNN, TCN, and Transformer models).
- Initial contact (IC) and final contact (FC) detection.
- Left–right recognition of gait events, where supported.
- Algorithm-specific preprocessing and post-processing.
- Scripts for algorithm optimisation and external validation.
- Example datasets and scripts demonstrating algorithm usage.
- Modular architecture facilitating the integration and evaluation
  of new algorithms.

## Implemented algorithms

| Algorithm | Approach |
|-----------|----------|
| Tomc | Signal processing |
| Fang | Signal processing |
| Jiang | Signal processing |
| Hwang | Signal processing |
| Diao | Signal decomposition |
| Jarchi | Signal decomposition |
| Seifer | Signal decomposition |
| Fawden | Signal decomposition |
| CNN | Deep learning |
| TCN | Deep learning |
| Transformer | Deep learning |

Depending on the algorithm, the returned outputs include:

- Initial contacts (ICs).
- Final contacts (FCs).
- Laterality of detected ICs (left/right).
- Laterality of detected FCs (left/right).

All algorithms follow a common interface to facilitate their
application and comparison.

## Installation

Clone the repository:

```bash
git clone https://github.com/H-MOVE-LAB/headwalk.git
cd headwalk
```

The toolbox was developed using Python 3.12.

The main dependencies include:

- NumPy
- Pandas
- SciPy
- Matplotlib
- PyWavelets
- scikit-learn
- TensorFlow / Keras
- keras-tcn
- PyTorch
- Optuna

It is recommended to use a dedicated Python virtual environment.

## Input data

Algorithms accept a pandas DataFrame containing triaxial acceleration
and, where required, triaxial angular velocity signals.

The following column names are used, following the Mobilise-D
body-frame convention:

| Column | Description | Unit |
|--------|-------------|------|
| acc_is | Inferior-superior acceleration | m/s² |
| acc_ml | Mediolateral acceleration | m/s² |
| acc_ap | Anteroposterior acceleration | m/s² |
| gyr_is | Inferior-superior angular velocity | deg/s |
| gyr_ml | Mediolateral angular velocity | deg/s |
| gyr_ap | Anteroposterior angular velocity | deg/s |

Input requirements depend on the selected algorithm.
The sampling frequency must be specified when calling the detector.

Users should ensure that sensor signals are expressed in the
appropriate coordinate system and units before applying the algorithms.

## Quick start

The following example demonstrates the application of the gait
event detection algorithm proposed by Fang et al.

```python
from src.headwalk.gait_events_detection import GedFang

# df_imu: pandas DataFrame containing head-worn IMU signals
# fs: sampling frequency in Hz

detector = GedFang()

detector.detect(
    df_imu,
    sampling_rate_hz=fs,
    plot_debug=False
)

# Initial contacts (sample indices)
initial_contacts = detector.ic_list_

# Final contacts (sample indices)
final_contacts = detector.fc_list_

# Convert event indices to seconds
ic_times = initial_contacts["ic"].to_numpy() / fs
fc_times = final_contacts["fc"].to_numpy() / fs
```

Additional examples are available in the
`examples/gait_events_detection/` directory.

## Pre-trained deep learning models

HeadWalk includes the pre-trained weights and architecture
configurations of the Convolutional Neural Network (CNN), Temporal Convolutional Network (TCN), and Transformer models used
in the associated benchmarking study.

All three models were trained from scratch using the construction
subset of the WearGait-PD dataset. No pre-trained weights from
previous studies were used.

### Training and validation data

| Dataset | Purpose |
|---------|---------|
| WearGait-PD construction set (65%) | Network training and hyperparameter optimisation |
| WearGait-PD hold-out validation set (35%) | Decision threshold calibration and final model selection |
| ICICLE-GAIT | Independent external validation |

The WearGait-PD construction and hold-out validation sets were
partitioned at the participant level.

The ICICLE-GAIT dataset was not used for network training,
hyperparameter optimisation, decision threshold calibration,
or model selection.

### Model specifications

| Specification | Description |
|---------------|-------------|
| Training dataset | WearGait-PD construction set |
| Training population | Healthy controls and PwPD |
| Training sensor placement | Forehead |
| Training sampling frequency | 100 Hz |
| Input channels | Triaxial acceleration and angular velocity |
| Input window duration | 2 s |
| Input dimensions | 200 × 6 |
| Output dimensions | 200 × 4 |
| Output channels | L-IC, L-FC, R-IC, R-FC |

The models return sample-wise gait event scores for left and
right initial and final contacts.

The models were externally validated on ICICLE-GAIT, which
includes head-worn IMU recordings from healthy controls and PwPD
acquired at 128 Hz.

The model inference pipelines include resampling to the training
frequency of 100 Hz when required.

### Released model weights

The trained models are available in:

`src/headwalk/gait_events_detection/models/`

| Model | Released weights |
|-------|------------------|
| CNN | `CNN_bestModel6.weights.h5` |
| TCN | `TCN_bestModel1.weights.h5` |
| Transformer | `portable_artifacts/transformer_icd_fold_6/model.pt` |

The corresponding architecture configurations are provided alongside
the model weights.

For the Transformer, additional metadata and preprocessing
configurations are available in the model directory.

### Using a pre-trained model

```python
from src.headwalk.gait_events_detection import GedTcn

detector = GedTcn()

detector.detect(
    df_imu,
    sampling_rate_hz=fs,
    plot_debug=False
)

initial_contacts = detector.ic_list_
final_contacts = detector.fc_list_
```

The TCN, CNN and Transformer models can be accessed through the `GedTcn`, 
`GedCnn` and `GedTransformer` classes, respectively.

The released models can be used for inference without additional
training.

However, their performance on sensor placements, populations,
walking conditions, and acquisition settings substantially
different from those considered in the benchmarking study
should be independently assessed.

## Algorithm optimisation

The `optimization/` directory contains scripts used for algorithm
parameter optimisation and deep learning model development.

The optimisation procedures include:

- Parameter search for conventional algorithms.
- Deep learning model training.
- Architectural and training hyperparameter optimisation.
- Decision threshold calibration.
- Final model selection.

Optimisation was performed using the WearGait-PD dataset.

## External validation

The `validation/` directory contains scripts for evaluating
algorithm performance against reference gait events.

The validation framework includes:

- Temporal matching of estimated and reference events.
- Precision, recall, and F1-score.
- Temporal error assessment.
- Left–right recognition accuracy.
- Performance Index (PI) calculation.
- Algorithm comparison and ranking.
- Analysis of the influence of walking speed and clinical factors.

External validation in the associated benchmarking study was
performed using the independent ICICLE-GAIT dataset.

## Repository structure

```text
headwalk/
├── src/
│   └── headwalk/
│       └── gait_events_detection/
│           └── models/
├── examples/
│   └── gait_events_detection/
├── example_data/
├── data/
├── optimization/
├── validation/
│   └── gait_events_detection/
├── scripts/
└── README.md
```

## Examples

The following example scripts are provided:

| Script | Description |
|--------|-------------|
| `01_apply_icd_single_trial.py` | Apply a gait event detector to a single walking trial |
| `02_compare_icd_single_trial.py` | Compare multiple gait event detection algorithms |
| `03_combine_acc_gyr_data.py` | Combine accelerometer and gyroscope recordings |
| `04_load_and_evaluate_single_trial.py` | Evaluate algorithm performance on a single trial |

## Extending HeadWalk

HeadWalk is designed to facilitate the integration of new gait
event detection algorithms.

New algorithms should follow the common detector interface,
accepting inertial signals and a sampling frequency and returning
estimated gait events in sample indices.

The existing optimisation and validation scripts can be adapted
to benchmark newly implemented algorithms against the methods
already included in the toolbox.

## Data availability

WearGait-PD and ICICLE-GAIT are third-party research datasets.

Access to the original datasets is subject to the respective
data providers' access policies and terms of use.

The availability of algorithm implementations and pre-trained
model weights does not imply unrestricted access to the original
training or validation data.

## Limitations

HeadWalk is intended for research purposes.

The algorithms have been benchmarked on laboratory-based walking
recordings from healthy individuals and PwPD.

Further validation is required to establish their performance
under free-living conditions, across additional clinical
populations, and with different head-worn devices.

The toolbox is not a certified medical device and is not intended
for standalone clinical decision-making.

## Associated publication and citation

HeadWalk was developed in the context of the following study,
currently undergoing revision for the IEEE Journal of Biomedical
and Health Informatics (JBHI):

P. Tasca, M. Caruso, L. Alcock, R. A. Lawson, A. Yarnall,
L. Rochester, S. Del Din, and A. Cereatti,
"Validation of Gait Event Detection Algorithms Based on a Single
Head-Worn Inertial Device in People with Parkinson's Disease
and Controls," 2026, manuscript under revision.

If you use HeadWalk, its pre-trained models, or its optimisation
and validation framework in your research, please cite this work.

Please also cite the original publications describing the
individual algorithms and datasets used in your research.

The full bibliographic reference and DOI will be provided
upon publication.

## Contributing

Contributions, bug reports, and suggestions for new algorithms
are welcome through GitHub Issues and Pull Requests.

## Acknowledgements

HeadWalk was developed at Politecnico di Torino (Italy), in
collaboration with researchers at Newcastle University (UK).

The authors acknowledge the researchers and participants involved
in the WearGait-PD and ICICLE-GAIT studies.

## Contact

Paolo Tasca (paolo.tasca@polito.it)

Politecnico di Torino, Italy

GitHub: https://github.com/H-MOVE-LAB/headwalk
