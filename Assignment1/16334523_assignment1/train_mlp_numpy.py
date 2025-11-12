################################################################################
# MIT License
#
# Copyright (c) 2025 University of Amsterdam
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to conditions.
#
# Author: Deep Learning Course (UvA) | Fall 2025
# Date Created: 2025-10-28
################################################################################
"""
This module implements training and evaluation of a multi-layer perceptron in NumPy.
You should fill in code into indicated sections.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import numpy as np
import os
from tqdm.auto import tqdm
from copy import deepcopy
from mlp_numpy import MLP
from modules import CrossEntropyModule
from modules import LinearModule
import cifar10_utils
import matplotlib.pyplot as plt

import torch


def accuracy(predictions, targets):
    """
    Computes the prediction accuracy, i.e. the average of correct predictions
    of the network.

    Args:
      predictions: 2D float array of size [batch_size, n_classes], predictions of the model (logits)
      labels: 1D int array of size [batch_size]. Ground truth labels for
              each sample in the batch
    Returns:
      accuracy: scalar float, the accuracy of predictions between 0 and 1,
                i.e. the average correct predictions over the whole batch

    TODO:
    Implement accuracy computation.
    """

    #######################
    # PUT YOUR CODE HERE  #
    #######################

    pred_classes = np.argmax(predictions, axis=1)
    correct_preds = (pred_classes == targets).sum()
    accuracy = correct_preds / targets.shape[0]

    #######################
    # END OF YOUR CODE    #
    #######################

    return accuracy


def evaluate_model(model, data_loader):
    """
    Performs the evaluation of the MLP model on a given dataset.

    Args:
      model: An instance of 'MLP', the model to evaluate.
      data_loader: The data loader of the dataset to evaluate.
    Returns:
      avg_accuracy: scalar float, the average accuracy of the model on the dataset.

    TODO:
    Implement evaluation of the MLP model on a given dataset.

    Hint: make sure to return the average accuracy of the whole dataset, 
          independent of batch sizes (not all batches might be the same size).
    """

    #######################
    # PUT YOUR CODE HERE  #
    #######################

    out_list = []
    target_list = []
    loss_list = []

    loss_module = CrossEntropyModule()

    for inputs, targets in data_loader:
        _, c, h, w = inputs.shape
        in_inputs = int(h * w * c)

        outputs = model.forward(inputs.reshape(-1, in_inputs))
        loss = loss_module.forward(outputs, targets)
        
        loss_list.append(loss)
        out_list.append(outputs)
        target_list.append(targets)

    outs = np.concatenate(out_list)
    targs = np.concatenate(target_list)

    avg_accuracy = accuracy(outs, targs)
    avg_loss = np.mean(loss_list)

    #######################
    # END OF YOUR CODE    #
    #######################

    return avg_accuracy, avg_loss


def train(hidden_dims, lr, batch_size, epochs, seed, data_dir):
    """
    Performs a full training cycle of MLP model.

    Args:
      hidden_dims: A list of ints, specificying the hidden dimensionalities to use in the MLP.
      lr: Learning rate of the SGD to apply.
      batch_size: Minibatch size for the data loaders.
      epochs: Number of training epochs to perform.
      seed: Seed to use for reproducible results.
      data_dir: Directory where to store/find the CIFAR10 dataset.
    Returns:
      model: An instance of 'MLP', the trained model that performed best on the validation set.
      val_accuracies: A list of scalar floats, containing the accuracies of the model on the
                      validation set per epoch (element 0 - performance after epoch 1)
      test_accuracy: scalar float, average accuracy on the test dataset of the model that 
                     performed best on the validation. Between 0.0 and 1.0
      logging_dict: An arbitrary object containing logging information. This is for you to 
                    decide what to put in here.

    TODO:
    - Implement the training of the MLP model. 
    - Evaluate your model on the whole validation set each epoch.
    - After finishing training, evaluate your model that performed best on the validation set, 
      on the whole test dataset.
    - Integrate _all_ input arguments of this function in your training. You are allowed to add
      additional input argument if you assign it a default value that represents the plain training
      (e.g. '..., new_param=False')

    Hint: you can save your best model by deepcopy-ing it.
    """

    # Set the random seeds for reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)

    ## Loading the dataset
    cifar10 = cifar10_utils.get_cifar10(data_dir)
    cifar10_loader = cifar10_utils.get_dataloader(cifar10, batch_size=batch_size,
                                                  return_numpy=True)

    #######################
    # PUT YOUR CODE HERE  #
    #######################

    # TODO: Initialize model and loss module
    _, c, h, w = cifar10['train'].dataset.data.shape
    input_size = int(h * w * c)
    model = MLP(n_inputs=input_size, n_hidden=hidden_dims, n_classes=10)

    loss_module = CrossEntropyModule()

    # TODO: Training loop including validation
    epoch_train_losses = []
    epoch_train_accuracies = []
    epoch_val_accuracies = []
    epoch_val_losses = []
    epoch_checkpoints = []

    for epoch in range(epochs):
        
        # Training
        for inputs, targets in cifar10_loader['train']:
            
            model.clear_cache()
            preds = model.forward(inputs.reshape(-1, input_size))
            _ = loss_module.forward(preds, targets)
            dout = loss_module.backward(preds, targets)
            model.backward(dout)

            for layer in model.layers:
                if hasattr(layer, 'params'):
                    layer.params['weight'] -= lr * layer.grads['weight']
                    layer.params['bias'] -= lr * layer.grads['bias']
        
        train_accuracy, train_loss = evaluate_model(model, cifar10_loader['train'])
        epoch_train_accuracies.append(train_accuracy)
        epoch_train_losses.append(train_loss)

        val_accuracy, val_loss = evaluate_model(model, cifar10_loader['validation'])
        epoch_val_accuracies.append(val_accuracy)
        epoch_val_losses.append(val_loss)

        epoch_checkpoints.append(deepcopy(model))

    best_model_idx = np.argmax(np.array(epoch_val_accuracies))
    best_model = epoch_checkpoints[best_model_idx]

    # TODO: Test best model
    test_accuracy, _ = evaluate_model(best_model, cifar10_loader['test'])

    # TODO: Add any information you might want to save for plotting
    logging_dict = {
        'train_accuracies': epoch_train_accuracies,
        'train_losses': epoch_train_losses,
        'val_accuracies': epoch_val_accuracies,
        'val_losses': epoch_val_losses,
        'test_accuracy': test_accuracy,
        'best_model': best_model,
        'epoch_checkpoints': epoch_checkpoints
    }

    #######################
    # END OF YOUR CODE    #
    #######################

    return best_model, epoch_val_accuracies, test_accuracy, logging_dict


if __name__ == '__main__':
    # Command line arguments
    parser = argparse.ArgumentParser()
    
    # Model hyperparameters
    parser.add_argument('--hidden_dims', default=[128], type=int, nargs='+',
                        help='Hidden dimensionalities to use inside the network. To specify multiple, use " " to separate them. Example: "256 128"')
    
    # Optimizer hyperparameters
    parser.add_argument('--lr', default=0.1, type=float,
                        help='Learning rate to use')
    parser.add_argument('--batch_size', default=128, type=int,
                        help='Minibatch size')

    # Other hyperparameters
    parser.add_argument('--epochs', default=10, type=int,
                        help='Max number of epochs')
    parser.add_argument('--seed', default=42, type=int,
                        help='Seed to use for reproducing results')
    parser.add_argument('--data_dir', default='data/', type=str,
                        help='Data directory where to store/find the CIFAR10 dataset.')

    args = parser.parse_args()
    kwargs = vars(args)

    model, val_accuracies, test_accuracy, logging_dict = train(**kwargs)

    print('Test accuracy of best model: ', test_accuracy)

    # Feel free to add any additional functions, such as plotting of the loss curve here
  
    def plot_train_val_test(logging_dict, save_path=None, show=True, dpi=150):
        """
        Single-figure summary:
        - left: loss curves (train & val)
        - right: accuracy curves (train & val) with test accuracy as dashed horizontal line

        logging_dict keys used:
        'train_losses', 'val_losses', 'train_accuracies', 'val_accuracies', 'test_accuracy'
        """
        train_losses = logging_dict.get('train_losses', [])
        val_losses = logging_dict.get('val_losses', [])
        train_acc = logging_dict.get('train_accuracies', [])
        val_acc = logging_dict.get('val_accuracies', [])
        test_acc = logging_dict.get('test_accuracy', None)

        max_epochs = max(len(train_losses), len(val_losses), len(train_acc), len(val_acc), 1)
        epochs = list(range(1, max_epochs + 1))

        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

        # Loss subplot
        if train_losses:
            ax_loss.plot(range(1, len(train_losses) + 1), train_losses, label='train loss', marker='o')
        if val_losses:
            ax_loss.plot(range(1, len(val_losses) + 1), val_losses, label='val loss', marker='o')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss')
        ax_loss.set_title('Loss')
        ax_loss.legend()
        ax_loss.grid(True)

        # Accuracy subplot (percent)
        if train_acc:
            ax_acc.plot(range(1, len(train_acc) + 1), [a * 100 for a in train_acc], label='train acc', marker='o')
        if val_acc:
            ax_acc.plot(range(1, len(val_acc) + 1), [a * 100 for a in val_acc], label='val acc', marker='o')
        if test_acc is not None:
            ax_acc.axhline(test_acc * 100, color='k', linestyle='--', label=f'test acc ({test_acc*100:.2f}%)')
        ax_acc.set_xlabel('Epoch')
        ax_acc.set_ylabel('Accuracy (%)')
        ax_acc.set_title('Accuracy')
        ax_acc.legend()
        ax_acc.grid(True)

        fig.tight_layout()

        if save_path is not None:
            save_dir = os.path.dirname(save_path) or '.'
            os.makedirs(save_dir, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig

    fig = plot_train_val_test(logging_dict, save_path='plots', show=True)
      