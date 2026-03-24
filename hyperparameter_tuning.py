import os
from datetime import datetime

import torch
from torch.nn import functional as F
from torchvision import transforms

from modular import engine
from modular.engine import accuracy_fn
from hierclassifier.extra_functions import set_seed
from hierclassifier.samples_setup import ImageDataset, merge_classes
from hierclassifier.model_setup import Model


# ############################################################################ #
#                           ENVIRONMENT SET-UP                                 #      
# ############################################################################ #

# Specify GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

print(torch.cuda.get_device_name(0))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Specify paths
data_directory = '/data/MNR-Phytoplankton/'
DataPath_80 = data_directory + '80/Processed Data/'
DataPath_300 = data_directory + '300/Processed Data/'
results_directory = '/home/ruizsuar/Phytoplankton-model/Results/'
#repository_root = os.path.dirname(os.path.abspath(__file__))

# Specify other environment variables
SEED = 666
set_seed(SEED)
RESOLUTION = 64

# ############################################################################ #
#                              CREATE DATASET                                  # 
# ############################################################################ #

CLASSES_80 = [
    'Phytoplankton',
    'Not_Phytoplankton',
    'Zooplankton'
] 

## Create dataset
dataset = ImageDataset(
    data_directory = DataPath_80,
    data_subdirectories = DataPath_300,
    class_names = CLASSES_80,
    max_class_size = 15000,
    image_resolution = RESOLUTION,
    image_transforms = None,
    seed = SEED
)

classes_to_merge_list = [
    ['Not_Phytoplankton','Zooplankton'],
    ['Phytoplankton']
]

new_names_list = ['No_Phytoplankton','Phytoplankton']
dataset =  merge_classes(
        dataset = dataset,
        classes_to_merge_list=classes_to_merge_list,
        new_names_list = new_names_list
        )

dataset.print_dataset_details()
NUM_CLASSES = len(dataset.class_ids)

##################### Add Image Transformations to Pipeline ####################

train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180),
    transforms.Pad(padding = 5, fill = 0),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


dataset.append_image_transforms(
    image_transforms = train_transforms, verbose = False, replace = True
)

dataset.print_image_transforms()

################## Split data into train, test and validation ##################
 
TRAIN_PROP = 0.7
VAL_PROP = 0.1
TEST_PROP = 0.2
BATCH_SIZE = 64

train_split, val_split, test_split = dataset.split_train_test_val(
    train_prop = TRAIN_PROP, val_prop = VAL_PROP, test_prop = TEST_PROP, 
    verbose = False
)

############################ Create data loaders ###############################

train_loader, val_loader, test_loader = dataset.create_dataloaders(
    batch_size = BATCH_SIZE,
    train_indices = train_split,
    val_indices = val_split,
    test_indices = test_split,
    image_transforms = None,
    train_sample_weights = None
)

############################ Hyperparameter tuning #############################

# Define model 
MODEL_NAME = 'resnet50' # densenet121 resnet50
weights_directory = '/data/zooplankton_data'

HYPERPARAMETER_SEARCH_GRID = {
    'loss_fn': [
        {'type': 'CrossEntropyLoss', 'weights': None},
    ],  
    'optimizer': ['Adam'],
    'lr': [1e-4,5e-4,5e-5],
    'epochs': [60],
    'scheduler': [
        {'type': 'StepLR', 'step_size': 10, 'gamma': 0.1},
        {'type': 'CosineAnnealingLR', 'T_max': 50},
    ],
    'early_stopping': [
        {'patience': 15, 'delta': 0.0005},
    ],
}

model = Model(
    weights_directory = weights_directory,
    device = device,
    num_classes = NUM_CLASSES,
    model_name = MODEL_NAME
)

HYPERPARAMETERS, _ = model.gridsearch(
    parameter_grid = HYPERPARAMETER_SEARCH_GRID,
    train_loader = train_loader,
    val_loader = val_loader,
    scoring_fn = accuracy_fn,
)

HYPERPARAMETERS['batch_size'] = BATCH_SIZE

# ############################################################################ #
#                           TRAIN MODEL & PREDICT                              #
# ############################################################################ #

model.train(
    hyperparameters = HYPERPARAMETERS,
    train_loader = train_loader,
    val_loader = val_loader
)

labels, probs, preds, logits = model.predict(test_loader = test_loader)


# ##############################################################################
#                    SAVE WEIGHTS, RESULTS & PREDICTIONS                       #
# ##############################################################################

MODEL_ID = model.model_id
SUFFIX = '' # UPDATE FOR CUSTOM SUFFIX
run_name = f'{MODEL_ID}_{MODEL_NAME}{SUFFIX}'

metadata = {
    'model_id': MODEL_ID,
    'model_name': MODEL_NAME,
    'run_name': run_name,
    'dataset': dataset,
    'classes': dataset.class_names,
    'class_map': {name: idx for name, idx in zip(dataset.class_names, dataset.class_ids)},
    'train_metrics': model.train_results,
    'test_loader': test_loader,
    'hyperparameters': HYPERPARAMETERS,
    'image_transforms': dataset.image_transforms
}

SAVE = True

if SAVE:
    print(f'Saving weights, predictions, and metadata. Model: {MODEL_NAME} (ID: {MODEL_ID})')
    print(f'Run Name: {run_name}')

    # Save learned weights, predictions and results
    torch.save(model.model.state_dict(), os.path.join(results_directory, 'weights', run_name + '.pth'))
    torch.save((labels, probs, preds, logits), os.path.join(results_directory, 'predictions', run_name + '.pth'))
    torch.save(metadata, os.path.join(results_directory, 'environment', run_name + '.pth'))

# Delete model objects
del model


