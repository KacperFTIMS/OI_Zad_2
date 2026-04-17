from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd
import numpy as np


def load_data(dataset_name, train_size=0.8, scale=True):
    if dataset_name == 'iris':
        dataset = load_iris()
        X = dataset.data
        y = dataset.target
        print('Iris')
    elif dataset_name == 'wine':
        dataset = load_wine()
        X = dataset.data
        y = dataset.target
        print('Wine')
    elif dataset_name in ['2_1', '2_2', '2_3']:
        dataset = pd.read_csv(f"{dataset_name}.csv", sep=";", header=None)
        X = dataset.iloc[:, :-1].values
        y = dataset.iloc[:, -1].values
    else:
        dataset = None
        print('Error')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, random_state=42
    )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def eval_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    print('Train Accuracy: ', train_acc)
    print('Test Accuracy: ', test_acc)
    return train_acc, test_acc

#To do stron 2-7
def eval_params(ModelClass, param_name, param_values, X_train, X_test, y_train, y_test):
    train_accuracy_list = []
    test_accuracy_list = []

    best_test_acc = -1
    models = {
        'low': None,
        'high': None,
        'best': None
    }

    for i, val in enumerate(param_values):
        model = ModelClass(**{param_name: val})

        train_acc, test_acc = eval_model(model, X_train, y_train, X_test, y_test)

        train_accuracy_list.append(train_acc)
        test_accuracy_list.append(test_acc)

        if i == 0:
            models['low'] = model

        if i == len(param_values) - 1:
            models['high'] = model

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            models['best'] = model
    return train_accuracy_list, test_accuracy_list, models

def plt_decision_boundary(model, X_train, X_test, y_train, y_test, title, ax):
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    h = .02

    X_combined = np.vstack((X_train, X_test))
    x_min, x_max = X_combined[:, 0].min() - 1, X_combined[:, 0].max() + 1
    y_min, y_max = X_combined[:, 1].min() - 1, X_combined[:, 1].max() + 1

    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.8)

    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=cmap_bold,
               edgecolor='k', s=40, label='Train')
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=cmap_bold,
               edgecolor='k', marker='x', s=60, label='Test')

    ax.set_title(title)

def get_best_train_model(ModelClass, base_params, param_name, param_values, X_train, X_test, y_train, y_test):
    best_acc = -1
    best_model = None
    best_param_val = None

    for val in param_values:
        current_params = base_params.copy()
        current_params.update({param_name: val})

        model = ModelClass(**current_params)

        train_acc, test_acc = eval_model(model, X_train, y_train, X_test, y_test)

        if train_acc > best_acc:
            best_acc = train_acc
            best_model = model
            best_param_val = val

    return best_acc, best_model, best_param_val

def page_1():
    datasets = ['2_1', '2_2', '2_3']
    c_val = [0.01, 0.1, 1, 10, 100]
    neuron_val = [(5,), (10,), (50,), (100,)]

    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(20, 15))

    for i, ds in enumerate(datasets):
        X_train, X_test, y_train, y_test = load_data(ds, train_size=0.8, scale=True)

        #SVM z kernelem linear
        svm_lin = {'kernel': 'linear'}
        acc_lin, model_lin, val = get_best_train_model(SVC, svm_lin, "C", c_val, X_train, X_test, y_train, y_test)
        title = f"SVM linear, acc: {acc_lin:.2f}, c val: {val}"
        plt_decision_boundary(model_lin, X_train, X_test, y_train, y_test, title, axes[i, 0])

        # SVM z kernelem rbf
        svm_rbf = {'kernel': 'rbf'}
        acc_rbf, model_rbf, val = get_best_train_model(SVC, svm_rbf, "C", c_val, X_train, X_test, y_train, y_test)
        title = f"SVM rbf, Train acc: {acc_rbf:.2f}, c val: {val}"
        plt_decision_boundary(model_rbf, X_train, X_test, y_train, y_test, title, axes[i, 1])

        # MLP z aktywacja identity
        mlp_identity = {
            'activation': 'identity',
            'max_iter': 100000,
            'tol': 0,
            'n_iter_no_change': 100000,
            'solver': 'sgd',
            'random_state': 42
        }
        acc_identity, model_identity, val = get_best_train_model(MLPClassifier, mlp_identity, "hidden_layer_sizes"
                                                            , neuron_val, X_train, X_test, y_train, y_test)
        title = f"MLP identity, Train acc: {acc_identity:.2f}, neurons: {val[0]}"
        plt_decision_boundary(model_identity, X_train, X_test, y_train, y_test, title, axes[i, 2])

        # MLP z aktywacja relu
        mlp_relu = {
            'activation': 'relu',
            'max_iter': 100000,
            'tol': 0,
            'n_iter_no_change': 100000,
            'solver': 'sgd',
            'random_state': 42
        }
        acc_relu, model_relu, val = get_best_train_model(MLPClassifier, mlp_relu, "hidden_layer_sizes"
                                                    , neuron_val, X_train, X_test, y_train, y_test)
        title = f"MLP relu, Train acc: {acc_relu:.2f}, neurons: {val[0]}"
        plt_decision_boundary(model_relu, X_train, X_test, y_train, y_test, title, axes[i, 3])

    plt.tight_layout()
    plt.show()

def page_2_7():
    print("Bruh")
    #dla stron 2 do 7 zrobic z eval_params wyniki

page_1()